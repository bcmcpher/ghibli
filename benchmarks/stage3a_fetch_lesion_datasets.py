#!/usr/bin/env python3
"""Reproducible, resumable read-only staging script for Stage 3A real lesion cohorts.

Stages curated, non-redundant multi-pathology MRI subsets under
`/media/data/qc-studio/data/lesions/` (total ~16–20 GB, <1% of free disk):
  1. ds001226_btc_preop     (OpenNeuro CC0): 36 intact pre-op glioma/meningioma/controls + masks + MRIQC
  2. ds002080_btc_postop    (OpenNeuro CC0): 29 paired post-op resection/controls + MRIQC
  3. ds007045_gbm           (OpenNeuro): 30 stratified multi-vendor GBM (T1/T1ce/T2/FLAIR + BraTS masks)
  4. episurg                (UCL Figshare 9996158): intact pre/post-op epilepsy resection + manual cavity masks
  5. wmh_2017               (DataverseNL 10.34894/AECRSD): 60 multi-vendor WMH training subjects (T1+FLAIR+masks)
  6. mslesseg               (Figshare 27919209): raw + preprocessed MNI152 MS (T1/T2/FLAIR + masks + .mat)
  7. ds004884_arc_stroke    (OpenNeuro): 40 multi-contrast chronic stroke subjects (T1w+T2w+FLAIR+masks only)
  8. ds004199_bonn_fcd      (OpenNeuro): 80 subjects (40 FCD Type II + 40 matched 3T Siemens controls)
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3_BASE = "https://s3.amazonaws.com/openneuro.org"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
UA = {"User-Agent": "ghibli-stage3a-stager/1.0"}


def list_s3_prefix(prefix: str) -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        url = f"{S3_BASE}?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", S3_NS):
            key = c.find("s3:Key", S3_NS).text
            size = int(c.find("s3:Size", S3_NS).text)
            if key and not key.endswith("/"):
                items.append((key, size))
        is_trunc = root.find("s3:IsTruncated", S3_NS)
        if is_trunc is not None and is_trunc.text == "true":
            token = root.find("s3:NextContinuationToken", S3_NS).text
        else:
            break
    return items


def download_file(url: str, dest: Path, expected_size: int | None = None, retries: int = 3) -> tuple[Path, int, bool]:
    """Download URL to dest atomically; skip if already present with matching size."""
    if dest.exists() and (expected_size is None or expected_size == 0 or dest.stat().st_size == expected_size):
        return dest, dest.stat().st_size, False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            part.replace(dest)
            return dest, dest.stat().st_size, True
        except Exception:
            if part.exists():
                part.unlink()
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def download_batch(jobs: list[tuple[str, Path, int | None]], workers: int = 8, label: str = "") -> dict:
    t0 = time.time()
    n_new = 0
    n_skip = 0
    total_bytes = 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, url, dest, sz): (url, dest) for url, dest, sz in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            url, dest = futs[fut]
            try:
                _, sz, was_new = fut.result()
                total_bytes += sz
                if was_new:
                    n_new += 1
                else:
                    n_skip += 1
            except Exception as e:
                errors.append(f"{dest.name}: {e}")
            if i % 100 == 0 or i == len(jobs):
                print(
                    f"  [{label}] {i}/{len(jobs)} files ({total_bytes / 1e9:.2f} GB, "
                    f"new={n_new}, skip={n_skip}, err={len(errors)}, {time.time() - t0:.0f}s)",
                    flush=True,
                )
    return {
        "files_total": len(jobs),
        "files_new": n_new,
        "files_skipped": n_skip,
        "bytes": total_bytes,
        "errors": errors,
        "elapsed_s": round(time.time() - t0, 1),
    }


def fetch_btc(ds_id: str, out_dir: Path, include_func_dwi: bool, workers: int) -> dict:
    print(f"\n=== Staging {ds_id} -> {out_dir} ===", flush=True)
    items = list_s3_prefix(f"{ds_id}/")
    jobs: list[tuple[str, Path, int | None]] = []
    for key, sz in items:
        rel = key[len(ds_id) + 1 :]
        parts = rel.split("/")
        keep = False
        if len(parts) == 1 and not rel.startswith("."):
            keep = True
        elif parts[0].startswith("sub-"):
            if "/anat/" in rel or parts[-1].endswith(("T1w.nii.gz", "T1w.json")):
                keep = True
            elif include_func_dwi and ("/func/" in rel or "/dwi/" in rel):
                keep = True
        elif parts[0] == "derivatives" and len(parts) > 1:
            if parts[1] == "tumor_masks":
                keep = True
            elif parts[1] == "mriqc" and not rel.endswith(".html"):
                keep = True
        if keep:
            url = f"{S3_BASE}/{urllib.parse.quote(key)}"
            jobs.append((url, out_dir / rel, sz))
    return download_batch(jobs, workers=workers, label=ds_id)


def fetch_ds007045_gbm(out_dir: Path, n_subjects: int, workers: int) -> dict:
    print(f"\n=== Staging ds007045 (stratified n={n_subjects} multi-vendor GBM) -> {out_dir} ===", flush=True)
    # Read participants.tsv to pick stratified subjects across vendors & 1.5T/3T
    ptsv_url = f"{S3_BASE}/ds007045/participants.tsv"
    with urllib.request.urlopen(urllib.request.Request(ptsv_url, headers=UA), timeout=20) as r:
        lines = r.read().decode("utf-8", errors="replace").splitlines()
    rows = [line.split("\t") for line in lines[1:] if line.strip()]

    # Verify which subjects exist in derivatives/segmentation
    seg_items = list_s3_prefix("ds007045/derivatives/segmentation/")
    seg_subjs = {k.split("/")[3] for k, _ in seg_items if k.endswith(".nii.gz") and len(k.split("/")) > 3}

    buckets: dict[str, list[str]] = collections.defaultdict(list)
    for cols in rows:
        sid = cols[0]
        if sid not in seg_subjs:
            continue
        field = cols[4] if len(cols) > 4 else "unk"
        scanner = cols[5] if len(cols) > 5 else "unk"
        vendor = "GE" if "GE" in scanner.upper() else ("Philips" if "PHILIPS" in scanner.upper() else "Siemens")
        buckets[f"{vendor}_{field}T"].append(sid)

    selected: list[str] = []
    bucket_keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < n_subjects:
        progressed = False
        for bk in bucket_keys:
            if idx < len(buckets[bk]) and len(selected) < n_subjects:
                selected.append(buckets[bk][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    sel_set = set(selected)
    print(f"  Selected {len(selected)} subjects across strata: { {k: min(len(v), idx) for k, v in buckets.items()} }", flush=True)

    jobs: list[tuple[str, Path, int | None]] = []
    for root_file in ["dataset_description.json", "participants.tsv", "participants.json", "README.txt"]:
        jobs.append((f"{S3_BASE}/ds007045/{root_file}", out_dir / root_file, None))

    for sid in sorted(sel_set):
        for prefix in [
            f"ds007045/{sid}/",
            f"ds007045/derivatives/processing/{sid}/",
            f"ds007045/derivatives/segmentation/{sid}/",
        ]:
            for key, sz in list_s3_prefix(prefix):
                rel = key[len("ds007045/") :]
                jobs.append((f"{S3_BASE}/{urllib.parse.quote(key)}", out_dir / rel, sz))

    res = download_batch(jobs, workers=workers, label="ds007045")
    res["selected_subjects"] = sorted(sel_set)
    return res


def fetch_ds004884_arc(out_dir: Path, n_subjects: int, workers: int) -> dict:
    print(f"\n=== Staging ds004884 ARC stroke (n={n_subjects} T1w+T2w+FLAIR+masks) -> {out_dir} ===", flush=True)
    # List lesion masks and structural files only
    mask_items = list_s3_prefix("ds004884/derivatives/lesion_masks/")
    mask_by_subj: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for k, sz in mask_items:
        parts = k.split("/")
        if len(parts) > 3 and parts[3].startswith("sub-"):
            mask_by_subj[parts[3]].append((k, sz))

    # Scan all keys once to find subjects having T1w + T2w + FLAIR + mask
    all_items = list_s3_prefix("ds004884/")
    anat_by_subj: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    mods_by_subj: dict[str, set[str]] = collections.defaultdict(set)
    for k, sz in all_items:
        rel = k[len("ds004884/") :]
        parts = rel.split("/")
        if parts[0].startswith("sub-") and "/anat/" in rel:
            anat_by_subj[parts[0]].append((k, sz))
            if rel.endswith("_T1w.nii.gz"):
                mods_by_subj[parts[0]].add("T1w")
            elif rel.endswith("_T2w.nii.gz"):
                mods_by_subj[parts[0]].add("T2w")
            elif rel.endswith("_FLAIR.nii.gz"):
                mods_by_subj[parts[0]].add("FLAIR")

    # Prefer subjects with all 3 structural contrasts + lesion mask
    complete = sorted(s for s in mask_by_subj if {"T1w", "T2w", "FLAIR"}.issubset(mods_by_subj[s]))
    # Sample evenly across sorted IDs for size/demographics diversity
    if len(complete) > n_subjects:
        step = len(complete) / n_subjects
        selected = [complete[int(i * step)] for i in range(n_subjects)]
    else:
        selected = complete
    print(f"  Found {len(complete)} complete T1w+T2w+FLAIR+mask stroke subjects; staging {len(selected)}", flush=True)

    jobs: list[tuple[str, Path, int | None]] = []
    for root_file in ["dataset_description.json", "participants.tsv", "participants.json", "README.txt"]:
        jobs.append((f"{S3_BASE}/ds004884/{root_file}", out_dir / root_file, None))
    for sid in selected:
        for k, sz in anat_by_subj[sid] + mask_by_subj[sid]:
            rel = k[len("ds004884/") :]
            jobs.append((f"{S3_BASE}/{urllib.parse.quote(k)}", out_dir / rel, sz))

    res = download_batch(jobs, workers=workers, label="ds004884")
    res["selected_subjects"] = selected
    return res


def fetch_ds004199_fcd(out_dir: Path, n_per_group: int, workers: int) -> dict:
    print(f"\n=== Staging ds004199 Bonn FCD ({n_per_group} FCD + {n_per_group} controls) -> {out_dir} ===", flush=True)
    with urllib.request.urlopen(urllib.request.Request(f"{S3_BASE}/ds004199/participants.tsv", headers=UA), timeout=20) as r:
        lines = r.read().decode("utf-8-sig", errors="replace").splitlines()
    fcds: list[str] = []
    ctrls: list[str] = []
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) >= 2:
            if cols[1].strip().lower() == "fcd":
                fcds.append(cols[0].strip())
            else:
                ctrls.append(cols[0].strip())
    selected = sorted(fcds[:n_per_group] + ctrls[:n_per_group])
    sel_set = set(selected)
    print(f"  Selected {min(len(fcds), n_per_group)} FCD + {min(len(ctrls), n_per_group)} controls = {len(selected)}", flush=True)

    all_items = list_s3_prefix("ds004199/")
    jobs: list[tuple[str, Path, int | None]] = []
    for k, sz in all_items:
        rel = k[len("ds004199/") :]
        parts = rel.split("/")
        if (len(parts) == 1 and not rel.startswith(".")) or parts[0] in sel_set:
            jobs.append((f"{S3_BASE}/{urllib.parse.quote(k)}", out_dir / rel, sz))

    res = download_batch(jobs, workers=workers, label="ds004199")
    res["selected_subjects"] = selected
    return res


def fetch_wmh_2017(out_dir: Path, workers: int, include_test: bool = False) -> dict:
    split_lbl = "training + test (170 subjects, 5 scanners)" if include_test else "training (60 subjects, 3 vendors)"
    print(f"\n=== Staging MICCAI 2017 WMH {split_lbl} -> {out_dir} ===", flush=True)
    req = urllib.request.Request(
        "https://dataverse.nl/api/datasets/:persistentId/?persistentId=doi:10.34894/AECRSD",
        headers=UA,
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        dv = json.loads(r.read().decode("utf-8", errors="replace"))
    jobs: list[tuple[str, Path, int | None]] = []
    for f in dv["data"]["latestVersion"]["files"]:
        dlabel = f.get("directoryLabel", "")
        df = f["dataFile"]
        fname = df["filename"]
        fid = df["id"]
        sz = df.get("filesize")
        # Keep root files + training/ + additional_annotations/ (+ optional test/ unseen scanners)
        keep = dlabel == "" or dlabel.startswith("training") or dlabel.startswith("additional_annotations")
        if include_test and dlabel.startswith("test"):
            keep = True
        if keep:
            rel = Path(dlabel) / fname if dlabel else Path(fname)
            url = f"https://dataverse.nl/api/access/datafile/{fid}"
            jobs.append((url, out_dir / rel, sz))
    return download_batch(jobs, workers=workers, label="wmh_2017")


def fetch_figshare_article(article_id: int, out_dir: Path, unpack: bool = True, keep_names: set[str] | None = None, label: str = "") -> dict:
    print(f"\n=== Staging Figshare {article_id} ({label}) -> {out_dir} ===", flush=True)
    req = urllib.request.Request(f"https://api.figshare.com/v2/articles/{article_id}", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        art = json.loads(r.read().decode("utf-8", errors="replace"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total_bytes = 0
    unpacked_files = 0
    for f in art.get("files", []):
        name = f["name"]
        if keep_names and name not in keep_names:
            continue
        sz = int(f["size"])
        url = f["download_url"]
        marker = out_dir / f".unpacked_{name}.ok"
        if unpack and name.endswith(".zip") and marker.exists():
            print(f"  [{label}] Already unpacked {name}, skipping.", flush=True)
            total_bytes += sz
            continue
        dest = out_dir / name
        print(f"  [{label}] Downloading {name} ({sz / 1e9:.2f} GB)...", flush=True)
        _, got_sz, _ = download_file(url, dest, expected_size=sz)
        total_bytes += got_sz
        if unpack and name.endswith(".zip"):
            print(f"  [{label}] Unpacking {name}...", flush=True)
            sub_target = out_dir / name.replace(".zip", "").replace(" ", "_") if label == "mslesseg" else out_dir
            sub_target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(sub_target)
                unpacked_files += len(zf.namelist())
            marker.write_text(f"ok {got_sz}\n")
            dest.unlink()
            print(f"  [{label}] Unpacked & removed archive {name} ({time.time() - t0:.0f}s).", flush=True)
    return {
        "article_id": article_id,
        "download_bytes": total_bytes,
        "unpacked_files": unpacked_files,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage curated Stage 3A real lesion datasets.")
    ap.add_argument("--out-root", type=Path, default=Path("/media/data/qc-studio/data/lesions"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of dataset keys to run")
    ap.add_argument("--include-wmh-test", action="store_true", help="Also pull WMH 2017 test/ (5 scanners, +5.67 GB)")
    args = ap.parse_args()

    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "staging_manifest.json"
    summary: dict[str, dict] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    tasks = [
        ("ds001226_btc_preop", lambda: fetch_btc("ds001226", out_root / "ds001226_btc_preop", True, args.workers)),
        ("ds002080_btc_postop", lambda: fetch_btc("ds002080", out_root / "ds002080_btc_postop", True, args.workers)),
        ("ds007045_gbm", lambda: fetch_ds007045_gbm(out_root / "ds007045_gbm", 30, args.workers)),
        ("ds004884_arc_stroke", lambda: fetch_ds004884_arc(out_root / "ds004884_arc_stroke", 40, args.workers)),
        ("ds004199_bonn_fcd", lambda: fetch_ds004199_fcd(out_root / "ds004199_bonn_fcd", 40, args.workers)),
        ("wmh_2017", lambda: fetch_wmh_2017(out_root / "wmh_2017", args.workers, include_test=args.include_wmh_test)),
        (
            "mslesseg",
            lambda: fetch_figshare_article(
                27919209,
                out_root / "mslesseg",
                unpack=True,
                keep_names={"MSLesSeg Dataset.zip", "MSLesSeg_RAW.zip", "mat_files.zip", "README.md"},
                label="mslesseg",
            ),
        ),
        (
            "episurg",
            lambda: fetch_figshare_article(
                9996158,
                out_root / "episurg",
                unpack=True,
                label="episurg",
            ),
        ),
    ]

    only_set = set(args.only) if args.only else None
    t_all = time.time()
    for name, fn in tasks:
        if only_set and name not in only_set:
            continue
        try:
            summary[name] = fn()
            manifest_path.write_text(json.dumps(summary, indent=2))
        except Exception as e:
            print(f"ERROR staging {name}: {e}", flush=True)
            summary[name] = {"error": str(e)}
            manifest_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Staging complete in {(time.time() - t_all) / 60:.1f} min ===", flush=True)
    print(f"Manifest saved to: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
