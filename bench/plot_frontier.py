"""Render docs/frontier-{light,dark}.svg: compression vs throughput on unseen arXiv text.

    python bench/plot_frontier.py

Plain SVG (no plotting dependency). Points are measured results on one RTX 6000 Ada (bench/SOTA.md,
bench/BASELINE.md); throughput is min(compress, decompress) on the full 1.38 MB file unless noted. Taco and TurboNacrith:
bench/portable_h2h (their CLIs, wall time including start-up).
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs"

# (label, kind, KB/s, bits per byte, label placement dx, dy, anchor)
POINTS = [
    ("hzip max (Llama-3.1-8B)", "hzip", 6.8, 0.800, 0, -14, "middle"),
    ("hzip balanced (Llama-3.2-1B)", "hzip", 81, 0.930, 0, -14, "middle"),
    ("hzip fast (Qwen2.5-0.5B)", "hzip", 139, 0.994, 12, 4, "start"),
    ("hzip portable (Llama-3.2-1B, any CPU/GPU)", "hzip", 51, 0.930, -12, 4, "end"),
    ("hzip portable-fast (Qwen2.5-0.5B, any CPU/GPU)", "hzip", 100, 0.994, 8, 24, "start"),
    ("ts_zip (RWKV-169M)", "llm", 604, 1.185, 12, 4, "start"),
    ("Taco (GPT-2, any CPU/GPU)", "llm", 169, 1.344, 12, 4, "start"),
    ("TurboNacrith (SmolLM2-135M, any CPU/GPU)", "llm", 16.3, 1.096, 0, 24, "middle"),
    ("paper v1 (32 KB slice)", "llm", 0.187, 0.967, -6, 26, "start"),
    ("brotli -11", "classic", 630, 2.340, -12, 4, "end"),
    ("xz -9e", "classic", 3400, 2.386, -12, -10, "end"),
    ("zstd -19", "classic", 3900, 2.415, 12, 16, "start"),
]
KINDS = [("hzip", "hzip (this repo)"), ("llm", "other LLM compressors"), ("classic", "classical codecs")]

THEMES = {  # validated default palette slots 1-3; GitHub surfaces
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  hzip="#257de0", llm="#f47230", classic="#00b894"),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#30363d", axis="#474747",
                 hzip="#338ced", llm="#e76624", classic="#00a888"),
}

W, H = 860, 480
L, R, T, B = 78, 24, 64, 64          # plot margins
X0, X1 = math.log10(0.1), math.log10(10000)
Y0, Y1 = 0.6, 2.6                    # bits per byte (lower is better)


def sx(kbps):
    return L + (math.log10(kbps) - X0) / (X1 - X0) * (W - L - R)


def sy(bpb):
    return T + (bpb - Y0) / (Y1 - Y0) * (H - T - B)  # inverted: 0.6 (best) at the top


def render(theme):
    c = THEMES[theme]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
         f'<title>Compression (bits per byte, lower is better) vs throughput on unseen 2026 arXiv text</title>',
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         f'<text x="{L}" y="26" font-size="16" font-weight="600" fill="{c["ink"]}">'
         f'Compression vs speed on unseen text</text>',
         f'<text x="{L}" y="46" font-size="12" fill="{c["ink2"]}">arXiv abstracts from Dec 2026 '
         f'(1.38 MB, after every model\'s training data) · one RTX 6000 Ada · up and to the right '
         f'is better</text>']
    # grid + ticks
    for kb, lab in [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (1000, "1,000"), (10000, "10,000")]:
        x = sx(kb)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{H - B + 18}" font-size="11" fill="{c["ink2"]}" '
                 f'text-anchor="middle">{lab}</text>')
    for v in [0.6, 1.0, 1.4, 1.8, 2.2, 2.6]:
        y = sy(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{L - 8}" y="{y + 4:.1f}" font-size="11" fill="{c["ink2"]}" '
                 f'text-anchor="end">{v:.1f}</text>')
    o.append(f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" stroke="{c["axis"]}" stroke-width="1"/>')
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 18}" font-size="12" fill="{c["ink2"]}" '
             f'text-anchor="middle">throughput, KB/s (log scale; slower of compress and decompress)</text>')
    o.append(f'<text transform="translate(20,{(T + H - B) / 2:.0f}) rotate(-90)" font-size="12" '
             f'fill="{c["ink2"]}" text-anchor="middle">bits per byte (lower is better ↑)</text>')
    # hzip frontier line (connect presets)
    hz = sorted([p for p in POINTS if p[1] == "hzip" and "portable" not in p[0]], key=lambda p: p[2])
    path = " ".join(f'{"M" if i == 0 else "L"}{sx(p[2]):.1f},{sy(p[3]):.1f}' for i, p in enumerate(hz))
    o.append(f'<path d="{path}" fill="none" stroke="{c["hzip"]}" stroke-width="2" stroke-opacity="0.5"/>')
    # points: 2px surface ring, >= 8px marker
    for label, kind, kb, bpb, dx, dy, anchor in POINTS:
        x, y = sx(kb), sy(bpb)
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{c[kind]}" stroke="{c["bg"]}" '
                 f'stroke-width="2"><title>{label}: {bpb:.3f} bits/byte, {kb:g} KB/s</title></circle>')
        o.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="12" fill="{c["ink"]}" '
                 f'text-anchor="{anchor}">{label}</text>')
    # legend (top right, inside plot, empty region)
    lx, ly = sx(0.15), sy(1.9)
    for i, (kind, name) in enumerate(KINDS):
        y = ly + i * 20
        o.append(f'<circle cx="{lx}" cy="{y - 4}" r="5" fill="{c[kind]}"/>')
        o.append(f'<text x="{lx + 12}" y="{y}" font-size="12" fill="{c["ink2"]}">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    OUT.mkdir(exist_ok=True)
    for theme in THEMES:
        (OUT / f"frontier-{theme}.svg").write_text(render(theme))
        print("wrote", OUT / f"frontier-{theme}.svg")


if __name__ == "__main__":
    main()
