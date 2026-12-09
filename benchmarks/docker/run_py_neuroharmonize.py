#!/usr/bin/env python3
"""CLI wrapper invoking official Python `neuroHarmonize` (Pomponio et al., 2020) in strict OOS mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroHarmonize import harmonizationApply, harmonizationLearn


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python run_py_neuroharmonize.py <spec.json>")
    spec = json.loads(Path(sys.argv[1]).read_text())

    tr = pd.read_csv(spec["train_csv"])
    te = pd.read_csv(spec["test_csv"])
    feat_cols: list[str] = list(spec["feature_cols"])
    site_col: str = str(spec["site_col"])
    covar_cols: list[str] = list(spec.get("covar_cols") or [])
    spline_cols: list[str] = list(spec.get("spline_cols") or [])

    def _prep_cov(df: pd.DataFrame) -> pd.DataFrame:
        c = pd.DataFrame({"SITE": df[site_col].astype(str).to_numpy()})
        for col in covar_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                c[col] = df[col].to_numpy(dtype=np.float64)
            else:
                codes = pd.Categorical(df[col].astype(str)).codes
                c[col] = codes.astype(np.float64)
        return c

    cov_tr = _prep_cov(tr)
    cov_te = _prep_cov(te)

    # Align categorical encodings strictly from train
    for col in covar_cols:
        if not pd.api.types.is_numeric_dtype(tr[col]):
            cats = sorted(tr[col].astype(str).unique().tolist())
            cmap = {k: float(i) for i, k in enumerate(cats)}
            cov_tr[col] = tr[col].astype(str).map(cmap).fillna(0.0).to_numpy(dtype=np.float64)
            cov_te[col] = te[col].astype(str).map(cmap).fillna(0.0).to_numpy(dtype=np.float64)

    x_tr = tr[feat_cols].to_numpy(dtype=np.float64)
    x_te = te[feat_cols].to_numpy(dtype=np.float64)

    smooth = [c for c in spline_cols if c in cov_tr.columns and cov_tr[c].nunique() >= 6]
    # Clamp smooth test covariates to training knot range (statsmodels BSplines throws outside boundary knots)
    for col in smooth:
        lo = float(cov_tr[col].min())
        hi = float(cov_tr[col].max())
        cov_te[col] = np.clip(cov_te[col].to_numpy(dtype=np.float64), lo, hi)
    model, harm_tr = harmonizationLearn(x_tr, cov_tr, smooth_terms=smooth)

    seen_sites = set(cov_tr["SITE"].unique().tolist())
    seen_mask = cov_te["SITE"].isin(seen_sites).to_numpy()
    harm_te = x_te.copy()
    if np.any(seen_mask):
        harm_te[seen_mask] = harmonizationApply(
            x_te[seen_mask],
            cov_te.loc[seen_mask].reset_index(drop=True),
            model,
        )

    out_tr = tr.copy()
    out_te = te.copy()
    out_tr[feat_cols] = harm_tr
    out_te[feat_cols] = harm_te
    out_tr.to_csv(spec["out_train_csv"], index=False)
    out_te.to_csv(spec["out_test_csv"], index=False)


if __name__ == "__main__":
    main()
