"""Lockstep batched LM runner: B independent segments advance one token per step, in a wave.

Encode and decode run *the same* forward computation: same batch shape, same cache size, same inputs at
every step (padding lanes are fed `start_id` on both sides). On one machine and software stack the
logits are therefore bit-identical, and no logit rounding is needed. This is the v2 replacement for the
v1 "grid snap".
"""
import inspect
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS workspaces
# No kernels downloaded from the hub at runtime: plain PyTorch ops only, so archives stay decodable.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache  # noqa: E402
from transformers.cache_utils import StaticLayer, StaticSlidingWindowLayer  # noqa: E402

from . import rans  # noqa: E402
from .container import IntegrityError, crc32  # noqa: E402


def stack_description(device="cuda"):
    """The software and hardware the logits depend on. Archives store its CRC; a mismatch on decode
    means the bytes may not decode (same-machine determinism is the only guarantee)."""
    import transformers
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = "none"
    dev = torch.device(device)
    name = torch.cuda.get_device_name(dev)
    cc = "%d.%d" % torch.cuda.get_device_capability(dev)
    return (f"torch={torch.__version__}|cuda={torch.version.cuda}|cudnn={torch.backends.cudnn.version()}"
            f"|transformers={transformers.__version__}|triton={tv}|gpu={name}|cc={cc}")


# Process-global switches that select different kernels, and hence different logits. A host application
# may set them however it likes; the engine pins them to PyTorch's defaults while it runs (measured:
# flipping allow_bf16_reduced_precision_reduction changes the archive).
_PINNED_FLAGS = (
    (torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True),
    (torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True),
    (torch.backends.cuda.matmul, "allow_tf32", False),
    (torch.backends.cudnn, "allow_tf32", True),
)
_PINNED_SDP = (("flash_sdp_enabled", "enable_flash_sdp"), ("mem_efficient_sdp_enabled", "enable_mem_efficient_sdp"),
               ("math_sdp_enabled", "enable_math_sdp"), ("cudnn_sdp_enabled", "enable_cudnn_sdp"))


class pinned_numerics:
    """Context manager: pin kernel-selecting global flags (and deterministic-algorithms mode off)."""

    def __enter__(self):
        self.saved = [(obj, name, getattr(obj, name)) for obj, name, _ in _PINNED_FLAGS]
        for obj, name, val in _PINNED_FLAGS:
            setattr(obj, name, val)
        cb = torch.backends.cuda
        self.saved_sdp = [(setter, getattr(cb, getter)()) for getter, setter in _PINNED_SDP]
        for _, setter in _PINNED_SDP:
            getattr(cb, setter)(True)
        self.saved_det = (torch.are_deterministic_algorithms_enabled(),
                          torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(False)
        return self

    def __exit__(self, *exc):
        for obj, name, val in self.saved:
            setattr(obj, name, val)
        for setter, val in self.saved_sdp:
            getattr(torch.backends.cuda, setter)(val)
        torch.use_deterministic_algorithms(self.saved_det[0], warn_only=self.saved_det[1])
        return False


class BucketedStaticLayer(StaticLayer):
    """A StaticLayer whose attention sees only the first `kv_len` slots (a bucket covering every
    position written so far), not all max_cache_len. `kv_len` is a Python int set by the engine
    before each step; both encode and decode follow the same schedule."""
    kv_len = None

    def update(self, key_states, value_states, *args, **kwargs):
        k, v = super().update(key_states, value_states, *args, **kwargs)
        n = self.kv_len or self.max_cache_len
        return k[:, :, :n], v[:, :, :n]

    def get_mask_sizes(self, query_length):
        return (self.kv_len or self.max_cache_len), 0


class LockstepLM:
    def __init__(self, model_id, batch=64, device="cuda", dtype=torch.bfloat16,
                 prec=rans.DEFAULT_PREC, mode="eager", attn_bucket=0, cdf="torch"):
        """mode: "eager"; "graph" (the whole step captured once as a CUDA graph and replayed); or
        "inductor" (torch.compile reduce-overhead). Never use max-autotune: it picks kernels by timing,
        which can differ between the compress and decompress processes and break determinism."""
        assert mode in ("eager", "graph", "inductor")
        assert not (attn_bucket and mode == "inductor"), "attn_bucket is for eager/graph modes"
        self.attn_bucket = int(attn_bucket)
        assert cdf in ("torch", "triton")
        self.cdf = cdf
        self.model_id = model_id
        self.batch = batch
        self.device = device
        self.dtype = dtype
        self.prec = prec
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map=device, attn_implementation="sdpa").eval()
        # transformers renamed `past_key_values` to `cache` (old name removed in 5.40). Same tensor,
        # same computation: only the keyword differs, so archives are unaffected.
        params = inspect.signature(self.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        tok = self.tokenizer
        self.start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        revision = getattr(self.model.config, "_commit_hash", None) or "?"
        self.revision = revision
        self.mode = mode
        # Execution modes that can produce different logits get different fingerprints. "graph" replays
        # the exact eager kernels (verified: byte-identical archives), so it shares eager's family.
        family = "eager" if mode in ("eager", "graph") else mode
        if self.attn_bucket:
            family += f"-bucket{self.attn_bucket}"  # attention shapes change, so the logits can too
        if cdf == "triton":
            import triton
            # Fused kernel: different (but self-consistent) frequency tables, tied to the compiler.
            family += f"-tcdf-triton{triton.__version__}"
        self.family = family
        self.fingerprint = crc32(f"{model_id}|{revision}|{dtype}|{prec}|{family}".encode())
        self.stack = stack_description(device)
        self.stack_hash = crc32(self.stack.encode())
        self.cache = None
        self.cache_len = None
        self._graphs = {}
        self._pool = None
        self._fwd = self._forward_eager
        if cdf == "triton":
            from .fused import FusedLookup
            self._fused = FusedLookup(batch, device, prec)
        if mode == "inductor":
            self._fwd = torch.compile(self._forward_eager, mode="reduce-overhead", fullgraph=False)

    # ------------------------------------------------------------ tokenization
    def tokenize(self, text: str):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def detokenize(self, ids) -> str:
        return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    # ------------------------------------------------------------ model step
    @property
    def max_seg_len(self):
        """Longest segment this engine supports: the smallest sliding window, if the model has
        sliding-window layers (see `_ensure_cache`), else unlimited."""
        cfg = self.model.config.get_text_config()
        types = getattr(cfg, "layer_types", None) or []
        sw = getattr(cfg, "sliding_window", None)
        return sw if sw and any("sliding" in t for t in types) else None

    def _ensure_cache(self, seg_len):
        if self.cache is None or self.cache_len != seg_len:
            if self.max_seg_len is not None and seg_len > self.max_seg_len:
                raise ValueError(f"seg_len {seg_len} exceeds the sliding window {self.max_seg_len}")
            self.cache = StaticCache(config=self.model.config, max_cache_len=seg_len)
            # Allocate eagerly: lazily-created buffers would live in the CUDA-graph pool when compiled.
            cfg = self.model.config.get_text_config()
            head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
            self.cache.early_initialization(
                batch_size=self.batch, num_heads=cfg.num_key_value_heads, head_dim=head_dim,
                dtype=self.dtype, device=torch.device(self.device))
            for layer in self.cache.layers:
                # A sliding-window layer tracks its position in a Python int, which a CUDA graph
                # would freeze at capture time. With seg_len <= window the window never truncates,
                # so it is exactly a full static layer. Swap in every mode so eager == graph.
                if isinstance(layer, StaticSlidingWindowLayer):
                    layer.__class__ = StaticLayer
            if self.attn_bucket:
                for layer in self.cache.layers:
                    # Only plain full-attention layers; sliding-window layers keep their own logic.
                    if type(layer) is StaticLayer:
                        layer.__class__ = BucketedStaticLayer
            self.cache_len = seg_len
            self._positions = torch.arange(seg_len, device=self.device)
            self._initialized = False
            self._graphs = {}  # captured against the old cache's buffers, keyed by kv_len
        elif self._initialized:
            self.cache.reset()

    def _forward_eager(self, inp, pos):
        out = self.model(input_ids=inp, cache_position=pos, use_cache=True, **{self._cache_kw: self.cache})
        return out.logits[:, -1, :]

    def _step_fn(self, inp, pos, tgt, slot):
        """One model step. torch CDF: returns (cdf,), the (B, V+1) table. triton CDF: returns
        (t_start, t_freq, sym, s_start, s_freq, total): the target lookup for `tgt` and the slot
        search for `slot`, computed by one kernel for both encode and decode."""
        logits = self._fwd(inp, pos)
        if self.cdf == "torch":
            return (rans.logits_to_cdf(logits, self.prec),)
        return self._fused(logits, tgt, slot)

    def _kv_len(self, t):
        if not self.attn_bucket:
            return None
        b = self.attn_bucket
        return min(self.cache_len, b * ((t + b) // b))  # smallest multiple of b covering positions 0..t

    def _set_kv_len(self, n):
        if self.attn_bucket:
            for layer in self.cache.layers:
                layer.kv_len = n

    def _capture_all(self):
        """Capture one CUDA graph per attention bucket (just one if bucketing is off).

        Runs at the start of a wave (t == 0), while the cache holds nothing that still matters.
        Warm-up and capture write into the cache, so it is reset afterwards; no copy is needed.
        """
        B = self.batch
        self._g_inp = torch.full((B, 1), self.start_id, dtype=torch.int64, device=self.device)
        self._g_pos = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._g_tgt = torch.zeros(B, dtype=torch.int64, device=self.device)
        self._g_slot = torch.zeros(B, dtype=torch.int64, device=self.device)
        kv_lens = sorted({self._kv_len(t) for t in range(self.cache_len)}, key=lambda x: x or 0)
        for kv_len in kv_lens:
            self._set_kv_len(kv_len)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):  # warm-up allocations outside the graph
                for _ in range(2):
                    self._step_fn(self._g_inp, self._g_pos, self._g_tgt, self._g_slot)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = self._step_fn(self._g_inp, self._g_pos, self._g_tgt, self._g_slot)
            self._pool = g.pool()
            self._graphs[kv_len] = (g, out)
            self.cache.reset()

    def _step(self, inp, t, tgt, slot):
        """Outputs of `_step_fn` for position t. They may be static buffers that the next step
        overwrites, so callers must consume or copy them before stepping again."""
        self._initialized = True
        kv_len = self._kv_len(t)
        if self.mode == "graph":
            if not self._graphs:
                assert t == 0, "graphs are captured at the start of a wave"
                self._capture_all()
            g, out = self._graphs[kv_len]
            self._g_inp.copy_(inp)
            self._g_pos.copy_(self._positions[t:t + 1])
            self._g_tgt.copy_(tgt)
            self._g_slot.copy_(slot)
            g.replay()
            return out
        self._set_kv_len(kv_len)
        if self.mode == "inductor":
            torch.compiler.cudagraph_mark_step_begin()
        return self._step_fn(inp, self._positions[t:t + 1], tgt, slot)

    # ------------------------------------------------------------ waves
    def encode_wave(self, segs, seg_len):
        with pinned_numerics():
            return self._encode_wave(segs, seg_len)

    def decode_wave(self, words, lengths, seg_len):
        with pinned_numerics():
            return self._decode_wave(words, lengths, seg_len)

    @torch.inference_mode()
    def _encode_wave(self, segs, seg_len):
        """segs: up to `batch` token lists, each of length 1..seg_len. Returns (uint32 words, info bits)."""
        B, n = self.batch, len(segs)
        assert 0 < n <= B and all(0 < len(s) <= seg_len for s in segs)
        T = max(len(s) for s in segs)
        self._ensure_cache(seg_len)
        toks = torch.full((B, T), self.start_id, dtype=torch.int64)
        for j, s in enumerate(segs):
            toks[j, :len(s)] = torch.tensor(s, dtype=torch.int64)
        toks = toks.to(self.device)
        S = torch.empty((T, B), dtype=torch.int64, device=self.device)
        F = torch.empty((T, B), dtype=torch.int64, device=self.device)
        inp = torch.full((B, 1), self.start_id, dtype=torch.int64, device=self.device)
        zeros = torch.zeros(B, dtype=torch.int64, device=self.device)
        bad = torch.zeros((), dtype=torch.bool, device=self.device)
        for t in range(T):
            tgt = toks[:, t]
            out = self._step(inp, t, tgt, zeros)
            if self.cdf == "torch":
                cdf = out[0]
                s = cdf.gather(1, tgt.unsqueeze(1))[:, 0]
                S[t] = s
                F[t] = cdf.gather(1, tgt.unsqueeze(1) + 1)[:, 0] - s
            else:
                S[t] = out[0]
                F[t] = out[1]
                bad |= (out[5] != (1 << self.prec)).any()
            inp = tgt.unsqueeze(1)  # same values the decoder will feed back
        if bad.item():
            raise RuntimeError("fused CDF total != 2^prec (non-reproducible frequency table)")
        lengths = np.array([len(s) for s in segs])
        S, F = S[:, :n].cpu().numpy(), F[:, :n].cpu().numpy()
        active = np.arange(T)[:, None] < lengths[None, :]
        info_bits = float(-np.log2(F[active] / float(1 << self.prec)).sum())
        return rans.encode(S, F, lengths, self.prec), info_bits

    @torch.inference_mode()
    def _decode_wave(self, words, lengths, seg_len):
        B, n = self.batch, len(lengths)
        T = max(lengths)
        self._ensure_cache(seg_len)
        lens = torch.zeros(B, dtype=torch.int64, device=self.device)
        lens[:n] = torch.tensor(lengths, dtype=torch.int64)
        active = torch.arange(T, device=self.device)[:, None] < lens[None, :]
        dec = rans.TorchDecoder(words, n, B, self.device, self.prec)
        out = torch.empty((T, B), dtype=torch.int64, device=self.device)
        inp = torch.full((B, 1), self.start_id, dtype=torch.int64, device=self.device)
        start = torch.tensor(self.start_id, dtype=torch.int64, device=self.device)
        zeros = torch.zeros(B, dtype=torch.int64, device=self.device)
        bad = torch.zeros((), dtype=torch.bool, device=self.device)
        for t in range(T):
            if self.cdf == "torch":
                sym = dec.step(self._step(inp, t, zeros, zeros)[0], active[t])
            else:
                slot = dec.slots()
                _, _, sym, s, f, total = self._step(inp, t, zeros, slot)
                dec.advance(slot, s, f, active[t])
                bad |= (total != (1 << self.prec)).any()
            out[t] = sym
            inp = torch.where(active[t], sym, start).unsqueeze(1)
        if bad.item():
            raise RuntimeError("fused CDF total != 2^prec (non-reproducible frequency table)")
        bad_lanes = [j for j in dec.finish() if j < n]
        if bad_lanes:
            raise IntegrityError(bad_lanes)
        out = out.cpu().numpy()
        return [out[:L, j].tolist() for j, L in enumerate(lengths)]
