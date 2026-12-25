"""Download benchmark corpora into bench/data/ and write a SHA-256 manifest.

Corpora:
  canterbury/  Canterbury corpus (alice29.txt etc.); sizes are checked against the paper's Table 2.
  enwik/       enwik8 (Hutter prize), plus enwik8_1M (the first 1,000,000 bytes) for the slow codecs.
  unseen/      arxiv_2026_12.txt: arXiv abstracts submitted in December 2026, after the training
               cutoff of every candidate model. news_2025.txt is copied from the repo root.

The data is not committed (bench/data is gitignored). Rerunning the script is idempotent.
"""
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UA = {"User-Agent": "llm-hybrid-compressor-bench/0.1"}

CANTERBURY_URLS = [
    "https://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz",
    "http://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz",
]
CANTERBURY_SIZES = {  # bytes, from the paper's Table 2 (plus the files it did not list)
    "alice29.txt": 152089, "asyoulik.txt": 125179, "lcet10.txt": 426754,
    "plrabn12.txt": 481861, "xargs.1": 4227, "kennedy.xls": 1029744,
    "ptt5": 513216, "sum": 38240,
}
ENWIK8_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def get(url, retries=5, delay=10.0):
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  {url}: {e} (attempt {i + 1}/{retries})", file=sys.stderr)
            time.sleep(delay * (i + 1))
    return None


def fetch_canterbury():
    out = DATA / "canterbury"
    if all((out / f).exists() for f in CANTERBURY_SIZES):
        return True
    for url in CANTERBURY_URLS:
        blob = get(url, retries=3)
        if blob:
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
                t.extractall(out, filter="data")
            break
    else:
        print("!! Canterbury corpus unavailable; rerun later.", file=sys.stderr)
        return False
    for name, size in CANTERBURY_SIZES.items():
        actual = (out / name).stat().st_size
        if actual != size:
            print(f"!! {name}: size {actual} != expected {size}", file=sys.stderr)
    return True


def fetch_enwik8():
    out = DATA / "enwik"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "enwik8"
    if not f.exists():
        blob = get("http://mattmahoney.net/dc/enwik8.zip")
        if blob is None:
            print("!! enwik8 unavailable", file=sys.stderr)
            return
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            f.write_bytes(z.read("enwik8"))
    if hashlib.sha256(f.read_bytes()).hexdigest() != ENWIK8_SHA256:
        print("!! enwik8 checksum mismatch", file=sys.stderr)
    (out / "enwik8_1M").write_bytes(f.read_bytes()[:1_000_000])


def fetch_arxiv(month="202612", target_bytes=1_200_000, page=500):
    """Abstracts submitted in `month`, oldest first, across a broad category mix."""
    out = DATA / "unseen" / f"arxiv_{month[:4]}_{month[4:]}.txt"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    query = (f"(cat:cs.* OR cat:physics.* OR cat:math.* OR cat:q-bio.* OR cat:econ.*) "
             f"AND submittedDate:[{month}010000 TO {month}312359]")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    parts, total, start = [], 0, 0
    while total < target_bytes:
        url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({
            "search_query": query, "start": start, "max_results": page,
            "sortBy": "submittedDate", "sortOrder": "ascending"})
        blob = get(url)
        if blob is None:
            break
        entries = ET.fromstring(blob).findall("a:entry", ns)
        if not entries:
            break
        for e in entries:
            title = " ".join(e.findtext("a:title", "", ns).split())
            abstract = " ".join(e.findtext("a:summary", "", ns).split())
            if title and abstract:
                text = f"{title}\n\n{abstract}\n\n"
                parts.append(text)
                total += len(text.encode("utf-8"))
        start += page
        time.sleep(3.5)  # arXiv API etiquette
    out.write_text("".join(parts), encoding="utf-8")
    print(f"  arXiv {month}: {len(parts)} abstracts, {total:,} bytes")


def copy_news():
    dst = DATA / "unseen" / "news_2025.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT.parent / "news_2025.txt", dst)


def write_manifest():
    manifest = {}
    for p in sorted(DATA.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            manifest[str(p.relative_to(DATA))] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    for k, v in manifest.items():
        print(f"{v['bytes']:>12,}  {k}")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    copy_news()
    fetch_enwik8()
    fetch_arxiv()
    fetch_canterbury()
    write_manifest()
