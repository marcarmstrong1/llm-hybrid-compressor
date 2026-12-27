"""hzip command line.

    hzip compress   FILE [-o OUT] [-p PRESET] [--verify] [-f]    (FILE "-" = stdin; hzip presets)
    hzip decompress FILE.hz [-o OUT] [-f] [--allow-stack-mismatch]
    hzip info       FILE.hz [--check-stack]
    hzip bench      FILE [-p PRESET]
    hzip presets

Exit codes: 0 ok, 1 error (including integrity or stack mismatch), 2 no idle GPU.
"""
import argparse
import os
import sys
import time

from . import presets as P
from . import stream

EXIT_ERR, EXIT_NO_GPU = 1, 2


def _log(quiet, *a):
    if not quiet:
        print(*a, file=sys.stderr, flush=True)


def _open_in(path):
    return sys.stdin.buffer if path == "-" else open(path, "rb")


def _open_out(path, force):
    if path == "-":
        return sys.stdout.buffer
    if os.path.exists(path) and not force:
        raise FileExistsError(f"{path} exists (use -f to overwrite)")
    return open(path, "wb")


class _Output:
    """Open the output; on any error, delete the partial file (never leave truncated or unverified data)."""

    def __init__(self, path, force):
        self.path, self.force = path, force

    def __enter__(self):
        self.f = _open_out(self.path, self.force)
        return self.f

    def __exit__(self, exc_type, *exc):
        if self.path == "-":
            self.f.flush()
            return False
        self.f.close()
        if exc_type is not None and os.path.exists(self.path):
            os.remove(self.path)
        return False


def _default_out(src, compressing):
    if src == "-":
        return "-"
    if compressing:
        return src + ".hz"
    return src[:-3] if src.endswith(".hz") else src + ".out"


def _progress(quiet, t0, verb):
    def cb(i, n_in, n_out):
        dt = time.perf_counter() - t0
        _log(quiet, f"  frame {i}: {n_in:,} -> {n_out:,} bytes  ({verb}, {dt:.1f}s elapsed)")
    return cb


def cmd_compress(a):
    import hzip
    out = a.output or _default_out(a.file, True)
    t0 = time.perf_counter()
    _log(a.quiet, f"hzip: loading preset '{a.preset}' ({P.DESCRIPTIONS[a.preset]})")
    codec = hzip.get_codec(a.preset)
    t1 = time.perf_counter()
    _log(a.quiet, f"hzip: model ready in {t1 - t0:.1f}s; compressing")
    with _open_in(a.file) as fin, _Output(out, a.force) as fout:
        n_in, n_out = hzip.compress_stream(fin, fout, preset=a.preset, verify=a.verify,
                                           frame_bytes=a.frame_mb << 20,
                                           on_frame=_progress(a.quiet, t1, "compressed"))
    dt = time.perf_counter() - t1
    bpc = 8 * n_out / n_in if n_in else 0.0
    _log(a.quiet, f"hzip: {n_in:,} -> {n_out:,} bytes ({bpc:.3f} bits/byte, "
                  f"{n_in / max(n_out, 1):.2f}x) in {dt:.1f}s ({n_in / dt / 1e3:.1f} KB/s) -> {out}")
    del codec
    return 0


def cmd_decompress(a):
    import hzip
    out = a.output or _default_out(a.file, False)
    t0 = time.perf_counter()
    with _open_in(a.file) as fin, _Output(out, a.force) as fout:
        n = hzip.decompress_stream(fin, fout, allow_stack_mismatch=a.allow_stack_mismatch,
                                   on_frame=_progress(a.quiet, t0, "decompressed"))
    dt = time.perf_counter() - t0
    _log(a.quiet, f"hzip: {n:,} bytes in {dt:.1f}s (incl. model load) -> {out}")
    return 0


def _describe_blob(blob, check_stack):
    from llm_compressor.v2.codec import FLAG_VERIFIED, read_header
    h, rd = read_header(blob)
    parts = [f"container v{h['version']}", f"model {h['model']}", f"batch {h['batch']}",
             f"seg_len {h['seg_len']}", f"prec {h['prec']}"]
    if h.get("portable"):
        parts += [f"portable integer engine, fingerprint {h['fingerprint']:08x}",
                  "verified" if h["flags"] & FLAG_VERIFIED else "not verified"]
    elif h.get("bf16"):
        parts += [f"engine {h['family']}/{h['cdf']}/bucket{h['attn_bucket']}",
                  "verified" if h["flags"] & FLAG_VERIFIED else "not verified",
                  f"stack {h['stack_hash']:08x}" + (f" ({h['stack']})" if h.get("stack") else "")]
        if check_stack:
            from .gpu import claim_idle_gpu
            claim_idle_gpu()
            from llm_compressor.v2.container import crc32
            from llm_compressor.v2.engine import stack_description
            here = crc32(stack_description().encode())
            parts.append("stack MATCHES this machine" if here == h["stack_hash"]
                         else f"stack DIFFERS from this machine ({here:08x})")
    return ", ".join(parts)


def cmd_info(a):
    with _open_in(a.file) as f:
        head = f.read(4)
        if stream.is_stream(head):
            from . import _Prepend
            total = 0
            n_frames = 0
            for rec in stream.iter_stream(_Prepend(head, f)):
                if rec[0] == "frame":
                    _, n, blob = rec
                    print(f"frame {n_frames}: {n:,} -> {len(blob):,} bytes; "
                          f"{_describe_blob(blob, a.check_stack and n_frames == 0)}")
                    total += len(blob)
                    n_frames += 1
                else:
                    print(f"total: {rec[1]:,} bytes in {n_frames} frame(s), crc32 {rec[2]:08x}")
        else:
            blob = head + f.read()
            print(f"bare container: {len(blob):,} bytes; {_describe_blob(blob, a.check_stack)}")
    return 0


def cmd_bench(a):
    import hzip
    with open(a.file, "rb") as f:
        data = f.read()
    t0 = time.perf_counter()
    hzip.get_codec(a.preset)
    hzip.compress(data[:20_000], preset=a.preset)  # warm-up (graph capture)
    t1 = time.perf_counter()
    blob = hzip.compress(data, preset=a.preset)
    t2 = time.perf_counter()
    back = hzip.decompress(blob)
    t3 = time.perf_counter()
    ok = back == data
    n = len(data)
    print(f"preset {a.preset}: {n:,} -> {len(blob):,} bytes, {8 * len(blob) / max(n, 1):.4f} bits/byte; "
          f"compress {n / (t2 - t1) / 1e3:.1f} KB/s, decompress {n / (t3 - t2) / 1e3:.1f} KB/s; "
          f"load+warm-up {t1 - t0:.1f}s; round-trip {'OK' if ok else 'FAILED'}")
    return 0 if ok else EXIT_ERR


def cmd_presets(a):
    for name, desc in P.DESCRIPTIONS.items():
        print(f"{name:13s} {desc}{'  (default)' if name == P.DEFAULT else ''}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hzip", description="Lossless compression with a language model.")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compress", help="compress a file (or - for stdin)")
    c.add_argument("file")
    c.add_argument("-o", "--output")
    c.add_argument("-p", "--preset", default=P.DEFAULT, choices=list(P.PRESETS))
    c.add_argument("--verify", action="store_true", help="decode while encoding (2x slower, safest)")
    c.add_argument("--frame-mb", type=int, default=stream.DEFAULT_FRAME_BYTES >> 20)
    c.add_argument("-f", "--force", action="store_true")
    c.set_defaults(fn=cmd_compress)

    d = sub.add_parser("decompress", help="decompress an .hz file (or - for stdin)")
    d.add_argument("file")
    d.add_argument("-o", "--output")
    d.add_argument("-f", "--force", action="store_true")
    d.add_argument("--allow-stack-mismatch", action="store_true",
                   help="try even if the archive was made on a different software/hardware stack")
    d.set_defaults(fn=cmd_decompress)

    i = sub.add_parser("info", help="describe an .hz file")
    i.add_argument("file")
    i.add_argument("--check-stack", action="store_true", help="compare with this machine (uses the GPU)")
    i.set_defaults(fn=cmd_info)

    b = sub.add_parser("bench", help="compress + decompress in memory and report")
    b.add_argument("file")
    b.add_argument("-p", "--preset", default=P.DEFAULT, choices=list(P.PRESETS))
    b.set_defaults(fn=cmd_bench)

    sub.add_parser("presets", help="list presets").set_defaults(fn=cmd_presets)

    a = ap.parse_args(argv)
    from .gpu import NoIdleGPU
    try:
        return a.fn(a)
    except NoIdleGPU as e:
        print(f"hzip: {e}", file=sys.stderr)
        return EXIT_NO_GPU
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError) as e:
        print(f"hzip: error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ERR


if __name__ == "__main__":
    sys.exit(main())
