"""Lockstep engine for the portable integer model: B lanes advance one token per step with a KV cache.

Same wave API as ``llm_compressor.v2.engine.LockstepLM`` (encode_wave / decode_wave), so the codec can
drive either. Each step is pure integer arithmetic (``IntLM.layer``), and the frequency tables are the
ones ``IntLM.forward_logits`` gives for the same prefix (checked by tests). So an archive encoded on
one device decodes on any other: GPU or CPU, any vendor or library version.
"""
import zlib

import numpy as np
import torch

from ..v2 import rans
from ..v2.container import IntegrityError
from .model import IntLM


class KVRangeError(ValueError):
    """A K/V value exceeded the hzint spec's cache range (shift > KV_SHIFT_MAX). Deterministic on every
    device, so the encoder can route the block to the fallback codec."""


class IntLockstep:
    def __init__(self, model_id, batch=64, device="cuda", wbits=16, max_seg_len=1024, prec=rans.DEFAULT_PREC,
                 check=False):
        from transformers import AutoTokenizer
        self.device = torch.device(device)
        self.model_id, self.batch, self.wbits, self.prec = model_id, batch, wbits, prec
        self.cap = max_seg_len
        self.lm = IntLM(model_id, wbits=wbits, device=device, max_pos=max_seg_len, check=check)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        tok = self.tokenizer
        self.start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        self.family = self.lm.spec
        # codec-facing attributes (same names as LockstepLM's)
        self.mode, self.cdf, self.attn_bucket = "portable", "int", 0
        self.revision = self.lm.revision
        from . import intops as I
        self.spec_string = f"{model_id}|{self.revision}|{self.lm.spec}|{I.spec_hash()}|{self.lm.rope_hash}|{prec}"
        self.fingerprint = zlib.crc32(self.spec_string.encode()) & 0xFFFFFFFF
        self._cache = None
        self._graph = None
        # check mode asserts on device values, which a graph cannot do; the graph needs the fused kernels
        # (the torch decode path takes the attention length from a host int)
        self.use_graph = not check and self.lm.use_triton

    @property
    def max_seg_len(self):
        return self.cap

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)  # exactly as LockstepLM

    def detokenize(self, ids):
        return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    # ------------------------------------------------------------------ cache and step
    def _lanes(self, n):
        """Lanes to run for a wave of n segments. Every integer op is per lane, so unused lanes never
        change a real lane's tables. The CPU runs only the n real lanes; CUDA keeps the full batch (one
        captured graph serves every wave, and torch._int_mm wants M > 16)."""
        return n if self.device.type == "cpu" else self.batch

    def _new_cache(self, S, B):
        lm = self.lm
        shp = (B, lm.KVH, S, lm.d)
        mk = lambda: {"kq": torch.zeros(shp, dtype=torch.int16, device=self.device),  # noqa: E731
                      "rk": torch.zeros(shp[:-1] + (1,), dtype=torch.int8, device=self.device),
                      "vq": torch.zeros(shp, dtype=torch.int16, device=self.device),
                      "rv": torch.zeros(shp[:-1] + (1,), dtype=torch.int8, device=self.device)}
        return [mk() for _ in lm.layers]

    def _ensure_cache(self, seg_len, B=None):
        B = self.batch if B is None else B
        if seg_len > self.cap:
            raise ValueError(f"seg_len {seg_len} > max_seg_len {self.cap}")
        c = self._cache
        if c is None or c[0]["kq"].shape[2] < seg_len or c[0]["kq"].shape[0] != B:
            self._cache = None
            self._cache = self._new_cache(seg_len, B)
        # stale entries beyond t are never read (attention reads [:t+1]), so no reset is needed

    def _step_eager(self, inp, pos, t=None):
        lm, B = self.lm, inp.shape[0]
        h = lm.emb[inp].long()
        for ly, cache in zip(lm.layers, self._cache):
            h = lm.layer(h, ly, B, 1, pos, cache=cache, t0=t)
        logits = lm.head_logits(h, B, 1)[:, 0]
        if self.device.type == "cuda" and lm.use_triton and not lm.check:
            from .kernels import freqs_cdf
            from .model import F_H
            return freqs_cdf(logits, lm.l2e, 32 << F_H, self.prec)
        f = lm.freqs(logits, self.prec)
        return torch.nn.functional.pad(f.cumsum(-1), (1, 0))

    def step_cdf(self, inp, t):
        """inp: (B,) int64 tokens at position t. Returns the (B, V+1) int64 CDF for position t+1.
        On CUDA the whole step is one captured CUDA graph (one capture serves every t); the returned
        tensor is a static buffer that the next step overwrites."""
        if self.device.type != "cuda" or not self.use_graph:
            return self._step_eager(inp, torch.tensor([t], device=self.device), t)
        if self._graph is None or self._graph_cache is not self._cache:
            self._capture()
        self._g_inp.copy_(inp)
        self._g_pos.fill_(t)
        self._graph.replay()
        return self._g_out

    def _capture(self):
        self._g_inp = torch.full((self.batch,), self.start_id, dtype=torch.int64, device=self.device)
        self._g_pos = torch.zeros(1, dtype=torch.int64, device=self.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up: compiles the Triton kernels, allocates pools
            for _ in range(2):
                self._step_eager(self._g_inp, self._g_pos)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._g_out = self._step_eager(self._g_inp, self._g_pos)
        self._graph, self._graph_cache = g, self._cache

    def _check_kv_range(self):
        if int(self.lm.kv_flag):
            raise KVRangeError("K/V value outside the hzint cache range (shift > KV_SHIFT_MAX)")

    # ------------------------------------------------------------------ waves (as LockstepLM)
    def _prefix_tensor(self, prefix, n, B):
        """(B, C) int64 device tensor of uncoded context tokens (C may be 0); lanes >= n get start ids."""
        C = len(prefix[0]) if prefix else 0
        assert not prefix or (len(prefix) == n and all(len(p) == C for p in prefix))
        pre = torch.full((B, C), self.start_id, dtype=torch.int64)
        for j, p in enumerate(prefix or []):
            pre[j] = torch.tensor(p, dtype=torch.int64)
        return pre.to(self.device), C

    @torch.inference_mode()
    def encode_wave(self, segs, seg_len, prefix=None):
        """Code n segments in lockstep. prefix: optional n lists of C context tokens each, run through the
        model (positions 0..C-1) but not coded; the segments then sit at positions C.."""
        n = len(segs)
        assert 0 < n <= self.batch and all(0 < len(s) <= seg_len for s in segs)
        B = self._lanes(n)
        T = max(len(s) for s in segs)
        pre, C = self._prefix_tensor(prefix, n, B)
        self._ensure_cache(C + seg_len, B)
        toks = torch.full((B, T), self.start_id, dtype=torch.int64)
        for j, s in enumerate(segs):
            toks[j, :len(s)] = torch.tensor(s, dtype=torch.int64)
        toks = toks.to(self.device)
        S = torch.empty((T, B), dtype=torch.int64, device=self.device)
        F = torch.empty((T, B), dtype=torch.int64, device=self.device)
        inp = torch.full((B,), self.start_id, dtype=torch.int64, device=self.device)
        self.lm.kv_flag.zero_()
        for t in range(C):
            self.step_cdf(inp, t)
            inp = pre[:, t]
        for t in range(T):
            tgt = toks[:, t]
            cdf = self.step_cdf(inp, C + t)
            s = cdf.gather(1, tgt[:, None])[:, 0]
            S[t] = s
            F[t] = cdf.gather(1, tgt[:, None] + 1)[:, 0] - s
            inp = tgt
        self._check_kv_range()
        lengths = np.array([len(s) for s in segs])
        S, F = S[:, :n].cpu().numpy(), F[:, :n].cpu().numpy()
        active = np.arange(T)[:, None] < lengths[None, :]
        info_bits = float(-np.log2(F[active] / float(1 << self.prec)).sum())
        return rans.encode(S, F, lengths, self.prec), info_bits

    @torch.inference_mode()
    def decode_wave(self, words, lengths, seg_len, prefix=None):
        n = len(lengths)
        assert 0 < n <= self.batch
        B = self._lanes(n)
        T = max(lengths)
        pre, C = self._prefix_tensor(prefix, n, B)
        self._ensure_cache(C + seg_len, B)
        lens = torch.zeros(B, dtype=torch.int64, device=self.device)
        lens[:n] = torch.tensor(lengths, dtype=torch.int64)
        active = torch.arange(T, device=self.device)[:, None] < lens[None, :]
        dec = rans.TorchDecoder(words, n, B, self.device, self.prec)
        out = torch.empty((T, B), dtype=torch.int64, device=self.device)
        inp = torch.full((B,), self.start_id, dtype=torch.int64, device=self.device)
        start = torch.tensor(self.start_id, dtype=torch.int64, device=self.device)
        self.lm.kv_flag.zero_()
        for t in range(C):
            self.step_cdf(inp, t)
            inp = pre[:, t]
        for t in range(T):
            sym = dec.step(self.step_cdf(inp, C + t), active[t])
            out[t] = sym
            inp = torch.where(active[t], sym, start)
        self._check_kv_range()
        bad = [j for j in dec.finish() if j < n]
        if bad:
            raise IntegrityError(bad)
        out = out.cpu().numpy()
        return [out[:L, j].tolist() for j, L in enumerate(lengths)]
