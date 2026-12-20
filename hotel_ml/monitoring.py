"""Data-drift monitoring utilities (Population Stability Index).

Alert criteria (industry convention):
    PSI < 0.10        -> stable
    0.10 <= PSI < 0.25 -> warning (moderate shift, investigate)
    PSI >= 0.25        -> ALERT (significant shift, consider retraining)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

PSI_WARN, PSI_ALERT = 0.10, 0.25
EPS = 1e-4


def build_reference(df: pd.DataFrame, numeric_cols, categorical_cols, n_bins: int = 10) -> dict:
    ref = {"numeric": {}, "categorical": {}, "n_rows": int(len(df))}
    for c in numeric_cols:
        v = df[c].dropna().astype(float)
        edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(v, bins=edges)[0]
        ref["numeric"][c] = {"edges": [float(e) for e in edges], "props": (counts / counts.sum()).tolist(),
                             "mean": float(v.mean()), "std": float(v.std())}
    for c in categorical_cols:
        p = df[c].astype("object").fillna("__missing__").value_counts(normalize=True)
        ref["categorical"][c] = p.to_dict()
    return ref


def _psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: dict, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, r in reference["numeric"].items():
        if c not in df:
            continue
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(v) == 0:
            continue
        counts = np.histogram(v, bins=np.array(r["edges"]))[0]
        psi = _psi(r["props"], counts / counts.sum())
        rows.append((c, "numeric", psi, r["mean"], float(v.mean())))
    for c, r in reference["categorical"].items():
        if c not in df:
            continue
        p = df[c].astype("object").fillna("__missing__").value_counts(normalize=True)
        cats = sorted(set(r) | set(p.index))
        psi = _psi([r.get(k, 0) for k in cats], [p.get(k, 0) for k in cats])
        rows.append((c, "categorical", psi, np.nan, np.nan))
    out = pd.DataFrame(rows, columns=["feature", "type", "psi", "ref_mean", "cur_mean"])
    out["status"] = np.select([out.psi >= PSI_ALERT, out.psi >= PSI_WARN], ["ALERT", "warning"], "stable")
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def save_reference(ref: dict, path: str):
    with open(path, "w") as f:
        json.dump(ref, f, indent=1, default=float)


def load_reference(path: str) -> dict:
    with open(path) as f:
        ref = json.load(f)
    for r in ref["numeric"].values():
        r["edges"] = [float(e) for e in r["edges"]]
    return ref
