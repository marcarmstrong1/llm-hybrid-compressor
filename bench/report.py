"""Summarize bench/results/results.jsonl as a Markdown table (latest run per codec/params/file/tag).

    python bench/report.py [--tag TAG]
"""
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results" / "results.jsonl"


def fmt_speed(mbps):
    if mbps is None:
        return "-"
    return f"{mbps:.2f} MB/s" if mbps >= 0.1 else f"{mbps * 1e6 / 1e3:.2f} KB/s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    latest = {}
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if args.tag and r.get("tag") != args.tag:
            continue
        key = (r["codec"], json.dumps(r.get("params"), sort_keys=True), r["file"], r.get("tag"),
               r["bytes_in"])
        latest[key] = r
    rows = sorted(latest.values(), key=lambda r: (r["file"], r.get("bpc") or 99))
    print("| file | bytes | codec | params | BPC | ratio | compress | decompress | VRAM | OK |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|---|")
    for r in rows:
        params = ",".join(f"{k}={v}" for k, v in (r.get("params") or {}).items())
        ok = "error: " + r["error"][:40] if "error" in r else ("yes" if r.get("roundtrip") else
                                                            f"NO @ {r.get('first_mismatch')}")
        print(f"| {r['file']} | {r['bytes_in']:,} | {r['codec']} | {params} | {r.get('bpc', '-')} | "
              f"{r.get('ratio', '-')} | {fmt_speed(r.get('compress_MBps'))} | "
              f"{fmt_speed(r.get('decompress_MBps'))} | {r.get('peak_vram_gib', '-')} | {ok} |")


if __name__ == "__main__":
    main()
