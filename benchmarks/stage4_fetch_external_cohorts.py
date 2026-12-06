"""Stage 4 external real-cohort fetcher & manifest builder (IXI, OASIS-2, ABIDE-I).

Downloads and stages three large open-access structural MRI cohorts under
`/media/data/qc-studio/data/external_cohorts/`:
  1. IXI Lifespan (~581 T1w scans, ages 20-86, 3 hospitals: Philips 1.5T, Philips 3T, GE 1.5T)
  2. OASIS-2 Longitudinal (150 subjects, 373 sessions, ages 60-96, CN vs. Demented/Converted)
  3. ABIDE-I (~1,100 T1w scans, 17 sites, Esteban et al. 2017 MRIQC IQMs + 3 expert human raters)

All downloads use documented public HTTPS endpoints, support resumption, and produce
clean standardized TSV manifests + `staging_manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import tarfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_OUT_ROOT = Path("/media/data/qc-studio/data/external_cohorts")

IXI_T1_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
IXI_XLS_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI.xls"

OASIS2_PART1_URL = "https://download.nrg.wustl.edu/data/OAS2_RAW_PART1.tar.gz"
OASIS2_PART2_URL = "https://download.nrg.wustl.edu/data/OAS2_RAW_PART2.tar.gz"
OASIS2_XLSX_URL = (
    "https://sites.wustl.edu/oasisbrains/files/2024/03/"
    "oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx"
)

ABIDE_MRIQC_TSV_URL = (
    "https://raw.githubusercontent.com/nipreps/mriqc-learn/main/mriqc_learn/datasets/abide.tsv"
)
ABIDE_PARAMS_TSV_URL = (
    "https://raw.githubusercontent.com/nipreps/mriqc-learn/main/"
    "mriqc_learn/data/abide_scan_parameters.tsv"
)
ABIDE_PHENO_CSV_URL = (
    "https://fcp-indi.s3.amazonaws.com/data/Projects/ABIDE_Initiative/"
    "Phenotypic_V1_0b_preprocessed1.csv"
)
ABIDE_S3_BASE = "https://fcp-indi.s3.amazonaws.com"
ABIDE_S3_PREFIX = "data/Projects/ABIDE/RawDataBIDS/"


def _curl_download(url: str, dest: Path, resume: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fL", "--retry", "4", "--retry-delay", "3", "-sS"]
    if resume and dest.exists():
        cmd.extend(["-C", "-"])
    cmd.extend(["-o", str(dest), url])
    subprocess.run(cmd, check=True)


def _convert_spreadsheet_to_csv(src: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = out_dir / f"{src.stem}.csv"
    if expected.exists() and expected.stat().st_size > 100:
        return expected
    subprocess.run(
        [
            "libreoffice",
            "--headless",
            "--convert-to",
            "csv",
            "--outdir",
            str(out_dir),
            str(src),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not expected.exists():
        raise FileNotFoundError(f"LibreOffice failed to convert {src} to {expected}")
    return expected


def fetch_ixi(out_root: Path) -> dict[str, Any]:
    ixi_dir = out_root / "ixi"
    raw_dir = ixi_dir / "T1"
    raw_dir.mkdir(parents=True, exist_ok=True)

    tar_path = ixi_dir / "IXI-T1.tar"
    xls_path = ixi_dir / "IXI.xls"
    print(f"[IXI] Downloading metadata -> {xls_path}", flush=True)
    _curl_download(IXI_XLS_URL, xls_path, resume=False)
    csv_path = _convert_spreadsheet_to_csv(xls_path, ixi_dir)

    existing_niis = sorted(raw_dir.glob("*.nii.gz"))
    if len(existing_niis) < 550:
        print(f"[IXI] Downloading IXI-T1.tar (~4.84 GB) -> {tar_path}", flush=True)
        _curl_download(IXI_T1_URL, tar_path, resume=True)
        print(f"[IXI] Extracting {tar_path} -> {raw_dir}", flush=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(raw_dir)
        existing_niis = sorted(raw_dir.glob("*.nii.gz"))

    demo = pd.read_csv(csv_path)
    demo["IXI_ID"] = pd.to_numeric(demo["IXI_ID"], errors="coerce")
    demo = demo.dropna(subset=["IXI_ID"]).drop_duplicates(subset=["IXI_ID"], keep="first")
    demo["IXI_ID"] = demo["IXI_ID"].astype(int)
    demo_idx = demo.set_index("IXI_ID")

    site_map = {
        "Guys": ("Guys_Philips_1.5T", "Philips", "1.5T"),
        "HH": ("HH_Philips_3T", "Philips", "3.0T"),
        "IOP": ("IOP_GE_1.5T", "GE", "1.5T"),
    }

    rows: list[dict[str, Any]] = []
    for p in existing_niis:
        m = re.match(r"^IXI(\d+)-([A-Za-z]+)-(\d+)-T1\.nii\.gz$", p.name)
        if not m:
            continue
        ixi_id = int(m.group(1))
        hosp = m.group(2)
        site_id, vendor, field_strength = site_map.get(hosp, (hosp, "Unknown", "Unknown"))
        age = float("nan")
        sex = "Unknown"
        if ixi_id in demo_idx.index:
            rec = demo_idx.loc[ixi_id]
            age_val = pd.to_numeric(rec.get("AGE"), errors="coerce")
            if pd.notna(age_val):
                age = float(age_val)
            sex_col = next((c for c in demo.columns if c.startswith("SEX_ID")), "SEX_ID")
            sex_id = pd.to_numeric(rec.get(sex_col), errors="coerce")
            if pd.notna(sex_id):
                sex = "M" if int(sex_id) == 1 else "F"
        rows.append(
            {
                "scan_id": p.name.replace(".nii.gz", ""),
                "subject": f"IXI{ixi_id:03d}",
                "ixi_id": ixi_id,
                "site": site_id,
                "hospital": hosp,
                "vendor": vendor,
                "field_strength": field_strength,
                "age": age,
                "sex": sex,
                "nifti_path": str(p),
            }
        )

    manifest_df = pd.DataFrame(rows).sort_values("scan_id").reset_index(drop=True)
    manifest_path = ixi_dir / "ixi_manifest.tsv"
    manifest_df.to_csv(manifest_path, sep="\t", index=False)
    print(
        f"[IXI] Ready: {len(manifest_df)} T1w scans "
        f"(with age: {int(manifest_df['age'].notna().sum())}), "
        f"sites={manifest_df['site'].value_counts().to_dict()}",
        flush=True,
    )
    return {
        "cohort": "ixi",
        "n_scans": int(len(manifest_df)),
        "n_with_age": int(manifest_df["age"].notna().sum()),
        "sites": {str(k): int(v) for k, v in manifest_df["site"].value_counts().items()},
        "manifest_tsv": str(manifest_path),
    }


def fetch_oasis2(out_root: Path) -> dict[str, Any]:
    o2_dir = out_root / "oasis2"
    raw_dir = o2_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = o2_dir / "oasis_longitudinal_demographics.xlsx"
    print(f"[OASIS-2] Downloading demographics -> {xlsx_path}", flush=True)
    _curl_download(OASIS2_XLSX_URL, xlsx_path, resume=False)
    csv_path = _convert_spreadsheet_to_csv(xlsx_path, o2_dir)

    part1_tar = o2_dir / "OAS2_RAW_PART1.tar.gz"
    part2_tar = o2_dir / "OAS2_RAW_PART2.tar.gz"

    session_dirs = sorted(raw_dir.glob("**/OAS2_*_MR*"))
    if len(session_dirs) < 350:
        for label, url, tar_p in (
            ("PART1 (~10.9 GB)", OASIS2_PART1_URL, part1_tar),
            ("PART2 (~8.4 GB)", OASIS2_PART2_URL, part2_tar),
        ):
            print(f"[OASIS-2] Downloading {label} -> {tar_p}", flush=True)
            _curl_download(url, tar_p, resume=True)
            print(f"[OASIS-2] Extracting {tar_p} -> {raw_dir}", flush=True)
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(raw_dir)
        session_dirs = sorted(raw_dir.glob("**/OAS2_*_MR*"))

    # Index session directories by MRI ID (e.g., OAS2_0001_MR1)
    sess_map: dict[str, Path] = {}
    for d in session_dirs:
        if d.is_dir() and re.match(r"^OAS2_\d+_MR\d+$", d.name):
            sess_map[d.name] = d

    demo = pd.read_csv(csv_path)
    demo.columns = [c.strip() for c in demo.columns]
    rows: list[dict[str, Any]] = []
    for _, rec in demo.iterrows():
        mri_id = str(rec["MRI ID"]).strip()
        subj_id = str(rec["Subject ID"]).strip()
        sdir = sess_map.get(mri_id)
        if sdir is None:
            continue
        raw_sub = sdir / "RAW"
        if not raw_sub.exists():
            raw_sub = sdir
        mpr_files = sorted(raw_sub.glob("mpr-*.nifti.hdr"))
        if not mpr_files:
            mpr_files = sorted(raw_sub.glob("mpr-*.nii*"))
        if not mpr_files:
            continue
        mpr1 = mpr_files[0]
        mpr2 = mpr_files[1] if len(mpr_files) > 1 else None
        rows.append(
            {
                "scan_id": mri_id,
                "subject": subj_id,
                "group": str(rec.get("Group", "")).strip(),
                "visit": int(rec.get("Visit", 1)),
                "mr_delay_days": float(rec.get("MR Delay", 0.0)),
                "sex": str(rec.get("M/F", "Unknown")).strip(),
                "age": float(pd.to_numeric(rec.get("Age"), errors="coerce")),
                "mmse": float(pd.to_numeric(rec.get("MMSE"), errors="coerce")),
                "cdr": float(pd.to_numeric(rec.get("CDR"), errors="coerce")),
                "etiv": float(pd.to_numeric(rec.get("eTIV"), errors="coerce")),
                "nwbv": float(pd.to_numeric(rec.get("nWBV"), errors="coerce")),
                "asf": float(pd.to_numeric(rec.get("ASF"), errors="coerce")),
                "n_mpr_runs": int(len(mpr_files)),
                "nifti_path": str(mpr1),
                "retest_path": str(mpr2) if mpr2 is not None else "",
            }
        )

    manifest_df = pd.DataFrame(rows).sort_values(["subject", "visit"]).reset_index(drop=True)
    manifest_path = o2_dir / "oasis2_manifest.tsv"
    manifest_df.to_csv(manifest_path, sep="\t", index=False)
    print(
        f"[OASIS-2] Ready: {len(manifest_df)} sessions across "
        f"{manifest_df['subject'].nunique()} subjects, "
        f"groups={manifest_df['group'].value_counts().to_dict()}",
        flush=True,
    )
    return {
        "cohort": "oasis2",
        "n_sessions": int(len(manifest_df)),
        "n_subjects": int(manifest_df["subject"].nunique()),
        "groups": {str(k): int(v) for k, v in manifest_df["group"].value_counts().items()},
        "manifest_tsv": str(manifest_path),
    }


def _list_abide_s3_t1w_keys() -> dict[int, tuple[str, str]]:
    """List all ABIDE-I RawDataBIDS T1w NIfTI keys on public fcp-indi S3.

    Returns `{subject_int_id: (site_folder, s3_key)}`.
    """
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    found: dict[int, tuple[str, str]] = {}
    token: str | None = None
    while True:
        params = {
            "list-type": "2",
            "prefix": ABIDE_S3_PREFIX,
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token
        url = f"{ABIDE_S3_BASE}/?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for content in root.findall("s3:Contents", ns):
            key_el = content.find("s3:Key", ns)
            if key_el is None or key_el.text is None:
                continue
            key = key_el.text
            if not key.endswith("_T1w.nii.gz"):
                continue
            # Example: data/Projects/ABIDE/RawDataBIDS/NYU/sub-0050954/anat/sub-0050954_T1w.nii.gz
            m = re.search(r"RawDataBIDS/([^/]+)/sub-0*(\d+)/.*_T1w\.nii\.gz$", key)
            if m:
                site_folder = m.group(1)
                sub_int = int(m.group(2))
                # Prefer run-1 / non-run-2 if multiple runs exist
                if sub_int not in found or ("run-1" in key and "run-1" not in found[sub_int][1]):
                    found[sub_int] = (site_folder, key)
        trunc_el = root.find("s3:IsTruncated", ns)
        if trunc_el is not None and trunc_el.text == "true":
            next_el = root.find("s3:NextContinuationToken", ns)
            token = next_el.text if next_el is not None else None
            if not token:
                break
        else:
            break
    return found


def _download_one_s3_file(task: tuple[str, Path]) -> tuple[Path, bool, str]:
    key, dest = task
    if dest.exists() and dest.stat().st_size > 100_000:
        return (dest, True, "cached")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{ABIDE_S3_BASE}/{urllib.parse.quote(key)}"
    try:
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "--retry-delay", "2", "-sS", "-o", str(tmp), url],
            check=True,
        )
        if tmp.stat().st_size < 50_000:
            tmp.unlink(missing_ok=True)
            return (dest, False, "file_too_small")
        tmp.replace(dest)
        return (dest, True, "downloaded")
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return (dest, False, str(exc))


def fetch_abide1(out_root: Path, workers: int = 8) -> dict[str, Any]:
    ab_dir = out_root / "abide1"
    raw_dir = ab_dir / "T1w"
    raw_dir.mkdir(parents=True, exist_ok=True)

    mriqc_tsv = ab_dir / "abide_mriqc_ratings.tsv"
    params_tsv = ab_dir / "abide_scan_parameters.tsv"
    pheno_csv = ab_dir / "abide_phenotypic.csv"

    print("[ABIDE-I] Downloading Esteban et al. 2017 MRIQC IQMs + human ratings + pheno", flush=True)
    _curl_download(ABIDE_MRIQC_TSV_URL, mriqc_tsv, resume=False)
    _curl_download(ABIDE_PARAMS_TSV_URL, params_tsv, resume=False)
    _curl_download(ABIDE_PHENO_CSV_URL, pheno_csv, resume=False)

    ab_df = pd.read_csv(mriqc_tsv, sep="\t")
    ab_df["subject_id"] = pd.to_numeric(ab_df["subject_id"], errors="coerce").astype("Int64")
    ab_df = ab_df.dropna(subset=["subject_id"]).copy()
    ab_df["subject_id"] = ab_df["subject_id"].astype(int)

    pheno_df = pd.read_csv(pheno_csv)
    pheno_df["SUB_ID"] = pd.to_numeric(pheno_df["SUB_ID"], errors="coerce")
    pheno_df = pheno_df.dropna(subset=["SUB_ID"]).drop_duplicates(subset=["SUB_ID"], keep="first")
    pheno_df["SUB_ID"] = pheno_df["SUB_ID"].astype(int)
    pheno_idx = pheno_df.set_index("SUB_ID")

    print("[ABIDE-I] Listing public fcp-indi S3 RawDataBIDS T1w keys...", flush=True)
    s3_keys = _list_abide_s3_t1w_keys()
    print(f"[ABIDE-I] Found {len(s3_keys)} unique subject T1w scans on S3", flush=True)

    # Match subjects present in abide.tsv (with human QC ratings & official MRIQC IQMs)
    tasks: list[tuple[str, Path]] = []
    matched_records: list[tuple[dict[str, Any], Path]] = []
    for _, rec in ab_df.iterrows():
        sid = int(rec["subject_id"])
        if sid not in s3_keys:
            continue
        site_folder, key = s3_keys[sid]
        dest = raw_dir / site_folder / f"sub-{sid:07d}_T1w.nii.gz"
        tasks.append((key, dest))
        matched_records.append((rec.to_dict(), dest))

    print(
        f"[ABIDE-I] Fetching {len(tasks)} rated T1w NIfTIs using {workers} threads...",
        flush=True,
    )
    ok_paths: set[Path] = set()
    n_dl = 0
    n_cached = 0
    n_fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (dest, ok, status) in enumerate(ex.map(_download_one_s3_file, tasks), 1):
            if ok:
                ok_paths.add(dest)
                if status == "downloaded":
                    n_dl += 1
                else:
                    n_cached += 1
            else:
                n_fail += 1
            if i % 100 == 0 or i == len(tasks):
                print(
                    f"[ABIDE-I] Progress {i}/{len(tasks)} "
                    f"(downloaded={n_dl}, cached={n_cached}, failed={n_fail})",
                    flush=True,
                )

    rows: list[dict[str, Any]] = []
    for rec_dict, dest in matched_records:
        if dest not in ok_paths:
            continue
        sid = int(rec_dict["subject_id"])
        r1 = pd.to_numeric(rec_dict.get("rater_1"), errors="coerce")
        r2 = pd.to_numeric(rec_dict.get("rater_2"), errors="coerce")
        r3 = pd.to_numeric(rec_dict.get("rater_3"), errors="coerce")
        ratings = [float(x) for x in (r1, r2, r3) if pd.notna(x)]
        # Esteban et al. 2017 coding: -1 = exclude/fail, 0 = doubtful, 1 = accept/pass
        any_fail = int(any(r < 0 for r in ratings)) if ratings else -1
        any_nonpass = int(any(r <= 0 for r in ratings)) if ratings else -1
        mean_rating = float(sum(ratings) / len(ratings)) if ratings else float("nan")

        age = float("nan")
        sex = "Unknown"
        dx_group = -1
        if sid in pheno_idx.index:
            pr = pheno_idx.loc[sid]
            age_v = pd.to_numeric(pr.get("AGE_AT_SCAN"), errors="coerce")
            if pd.notna(age_v):
                age = float(age_v)
            sex_v = pd.to_numeric(pr.get("SEX"), errors="coerce")
            if pd.notna(sex_v):
                sex = "M" if int(sex_v) == 1 else "F"
            dx_v = pd.to_numeric(pr.get("DX_GROUP"), errors="coerce")
            if pd.notna(dx_v):
                dx_group = int(dx_v)

        rows.append(
            {
                "scan_id": f"sub-{sid:07d}",
                "subject_id": sid,
                "site": str(rec_dict.get("site", "")),
                "site_folder": dest.parent.name,
                "age": age,
                "sex": sex,
                "dx_group": dx_group,
                "rater_1": float(r1) if pd.notna(r1) else float("nan"),
                "rater_2": float(r2) if pd.notna(r2) else float("nan"),
                "rater_3": float(r3) if pd.notna(r3) else float("nan"),
                "n_raters": len(ratings),
                "mean_rating": mean_rating,
                "human_fail": any_fail,
                "human_nonpass": any_nonpass,
                "nifti_path": str(dest),
            }
        )

    manifest_df = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    manifest_path = ab_dir / "abide1_manifest.tsv"
    manifest_df.to_csv(manifest_path, sep="\t", index=False)
    print(
        f"[ABIDE-I] Ready: {len(manifest_df)} T1w scans across "
        f"{manifest_df['site'].nunique()} sites "
        f"(human_fail={int((manifest_df['human_fail'] == 1).sum())}, "
        f"human_nonpass={int((manifest_df['human_nonpass'] == 1).sum())})",
        flush=True,
    )
    return {
        "cohort": "abide1",
        "n_scans": int(len(manifest_df)),
        "n_sites": int(manifest_df["site"].nunique()),
        "n_human_fail": int((manifest_df["human_fail"] == 1).sum()),
        "n_human_nonpass": int((manifest_df["human_nonpass"] == 1).sum()),
        "mriqc_ratings_tsv": str(mriqc_tsv),
        "manifest_tsv": str(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Stage 4 external MRI cohorts.")
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=["ixi", "oasis2", "abide1"],
        choices=["ixi", "oasis2", "abide1"],
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "staging_manifest.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())

    for cohort in args.cohorts:
        if cohort == "ixi":
            summary["ixi"] = fetch_ixi(args.out_root)
        elif cohort == "oasis2":
            summary["oasis2"] = fetch_oasis2(args.out_root)
        elif cohort == "abide1":
            summary["abide1"] = fetch_abide1(args.out_root, workers=args.workers)
        summary_path.write_text(json.dumps(summary, indent=2))

    print(f"[Stage 4 Fetch] Wrote staging manifest -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
