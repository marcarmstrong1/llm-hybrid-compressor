"""Speed vs BPC table for a sweep tag, with the Pareto frontier marked.

    python bench/pareto.py [--tag sweep-p3] [--file unseen/arxiv_2026_12.txt]

One row per (model, batch, seg cap): BPC on each file, plus compress/decompress KB/s on --file.
A configuration is on the frontier (*) if no other one is both faster and lower-BPC on --file.
"""
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results" / "results.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["sweep-p3"])
    ap.add_argument("--file", default="unseen/arxiv_2026_12.txt", help="file for speed and frontier")
    args = ap.parse_args()

    rows = {}
    files = []
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if r.get("tag") not in args.tag or not r.get("roundtrip") or r.get("truncated"):
            continue
        p = r["params"]
        key = (p["model"], p["batch"], p.get("max_seg_len"))
        rows.setdefault(key, {})[r["file"]] = r  # later runs of the same config win
        if r["file"] not in files:
            files.append(r["file"])

    table = []
    for (model, batch, cap), by_file in rows.items():
        main_r = by_file.get(args.file)
        if main_r is None:
            continue
        table.append(dict(model=model.split("/")[-1], batch=batch, cap=cap,
                          bpc={f: by_file[f]["bpc"] for f in by_file},
                          c=main_r["compress_MBps"] * 1e3, d=main_r["decompress_MBps"] * 1e3,
                          vram=main_r.get("peak_vram_gib"), key_bpc=main_r["bpc"]))

    for t in table:
        t["pareto"] = not any(o["key_bpc"] <= t["key_bpc"] and min(o["c"], o["d"]) >= min(t["c"], t["d"])
                              and o is not t and (o["key_bpc"], -min(o["c"], o["d"]))
                              != (t["key_bpc"], -min(t["c"], t["d"])) for o in table)
    table.sort(key=lambda t: -min(t["c"], t["d"]))

    short = [f.split("/")[-1].split(".")[0] for f in files]
    print("| | model | B | " + " | ".join(f"BPC {s}" for s in short) + " | comp KB/s | decomp KB/s | VRAM GiB |")
    print("|---|---|---|" + "---|" * len(files) + "---|---|---|")
    for t in table:
        name = t["model"] + (f" (seg≤{t['cap']})" if t["cap"] else "")
        bpcs = " | ".join(f"{t['bpc'][f]:.3f}" if f in t["bpc"] else "–" for f in files)
        print(f"| {'*' if t['pareto'] else ''} | {name} | {t['batch']} | {bpcs} | {t['c']:.1f} | {t['d']:.1f} "
              f"| {t['vram'] or 0:.1f} |")
    print(f"\n`*` = Pareto frontier on {args.file} (speed = min of compress and decompress).")


if __name__ == "__main__":
    main()
