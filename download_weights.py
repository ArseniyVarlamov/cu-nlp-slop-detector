"""
Download and extract pretrained model checkpoints into `./weights/`.

Usage:
    python download_weights.py [--weights-dir weights]

Supports direct HTTP(S) release archives (no API keys or login required).
"""
from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "weights_manifest.json"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[download] Cached: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] Fetching {url} -> {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cu-nlp-slop-detector/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    print(f"[download] Done: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def extract_archive(archive: Path, out_dir: Path) -> None:
    print(f"[extract] Extracting {archive.name} -> {out_dir} ...", flush=True)
    with tarfile.open(archive, "r:*") as tf:
        members = [
            m for m in tf.getmembers()
            if not Path(m.name).name.startswith("._") and m.name != ".DS_Store"
        ]
        try:
            tf.extractall(path=out_dir, members=members, filter="data")
        except TypeError:
            tf.extractall(path=out_dir, members=members)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download pretrained weights for predict.py.")
    ap.add_argument("--weights-dir", default=str(ROOT / "weights"))
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    mpath = Path(args.manifest)
    if not mpath.exists():
        raise FileNotFoundError(f"Weights manifest not found: {mpath}")
    manifest: Dict = json.loads(mpath.read_text(encoding="utf-8"))
    wdir = Path(args.weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    for item in manifest.get("assets", []):
        fname = item["filename"]
        url = item["url"]
        check_rel = item.get("check_path")
        if check_rel and (wdir / check_rel).exists():
            print(f"[download] Already extracted: {check_rel}", flush=True)
            continue
        dest = wdir / fname
        download_file(url, dest)
        if fname.endswith((".tar", ".tar.gz", ".tgz")):
            extract_archive(dest, wdir)
            if not args.keep_archives:
                dest.unlink(missing_ok=True)

    print(f"[download] All weights ready in {wdir}", flush=True)


if __name__ == "__main__":
    main()
