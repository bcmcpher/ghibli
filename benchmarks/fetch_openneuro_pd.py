"""Fetch the OpenNeuro Parkinson's Disease Mini-Consortium (ds001907, ds004392, ds000245) via public S3.

Downloads raw BIDS files only (skips large `derivatives/` folders like ds001907's 235 GB derivatives),
totaling ~9.66 GB across all three cohorts into `/media/data/qc-studio/data/external_cohorts/pd_openneuro/`.
Resumable and idempotent (skips files whose local size matches S3 ContentLength).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
OUT_ROOT = Path("/media/data/qc-studio/data/external_cohorts/pd_openneuro")
DATASETS = ("ds001907", "ds004392", "ds000245")


def list_raw_keys(ds: str) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        url = f"https://s3.amazonaws.com/openneuro.org?list-type=2&prefix={ds}/"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall("s3:Contents", NS):
            k_el = item.find("s3:Key", NS)
            s_el = item.find("s3:Size", NS)
            if k_el is None or s_el is None or k_el.text is None or s_el.text is None:
                continue
            k = k_el.text
            sz = int(s_el.text)
            if k.endswith("/") or "/derivatives/" in k or k.startswith(f"{ds}/derivatives/"):
                continue
            keys.append((k, sz))
        trunc = root.find("s3:IsTruncated", NS)
        if trunc is not None and trunc.text == "true":
            nxt = root.find("s3:NextContinuationToken", NS)
            token = nxt.text if nxt is not None else None
        else:
            break
    return keys


def _download_one(task: tuple[str, int, Path]) -> tuple[str, int, bool]:
    key, expected_sz, dest = task
    if dest.exists() and dest.stat().st_size == expected_sz:
        return key, expected_sz, False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"https://s3.amazonaws.com/openneuro.org/{urllib.parse.quote(key, safe='/')}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            return key, expected_sz, True
        except Exception:
            if attempt == 2:
                raise
    return key, expected_sz, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    for ds in DATASETS:
        items = list_raw_keys(ds)
        gb = sum(sz for _, sz in items) / (1024**3)
        t1 = sum(1 for k, _ in items if k.endswith(("_T1w.nii.gz", "_T1w.nii")))
        bold = sum(1 for k, _ in items if k.endswith(("_bold.nii.gz", "_bold.nii")))
        dwi = sum(1 for k, _ in items if k.endswith(("_dwi.nii.gz", "_dwi.nii")))
        print(f"[{ds}] raw files={len(items)} ({gb:.2f} GB) | T1w={t1}, BOLD={bold}, DWI={dwi}", flush=True)
        tasks = [(k, sz, args.out_root / k) for k, sz in items]
        done_dl = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for _, _, was_dl in ex.map(_download_one, tasks):
                if was_dl:
                    done_dl += 1
        print(f"[{ds}] complete ({done_dl} downloaded, {len(items) - done_dl} already present)", flush=True)


if __name__ == "__main__":
    main()
