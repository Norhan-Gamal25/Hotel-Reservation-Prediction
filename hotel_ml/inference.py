"""Deployment-side inference: input validation -> saved pipelines -> user-facing results.

Usage
-----
>>> from hotel_ml.inference import HotelMLSystem
>>> system = HotelMLSystem("hotel_reservation_ml")      # path of the extracted bundle
>>> df_out, report = system.predict(pd.read_csv("samples/sample_batch_messy.csv"))
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import (INPUT_COLUMNS, CAT_COLS, NUM_COLS, KNOWN_CATEGORIES, VALID_RANGES,
                       DataCleaner)

MAX_MISSING_FRACTION = 0.5   # rows missing more than half of the inputs are rejected


class InputValidationError(ValueError):
    pass


class HotelMLSystem:
    def __init__(self, bundle_dir: str | os.PathLike = "."):
        self.root = Path(bundle_dir)
        with open(self.root / "models" / "registry.json") as f:
            self.registry = json.load(f)
        self._cache = {}

    # ------------------------------------------------------------------ models
    def available_models(self, task: str) -> list[str]:
        return list(self.registry[task]["models"].keys())

    def best_model(self, task: str) -> str:
        return self.registry[task]["best_model"]

    def load(self, task: str, name: str | None = None):
        name = name or self.best_model(task)
        key = (task, name)
        if key not in self._cache:
            rel = self.registry[task]["models"][name]["path"]
            self._cache[key] = joblib.load(self.root / rel)
        return self._cache[key]

    def comparison_table(self, task: str) -> pd.DataFrame:
        return pd.read_csv(self.root / self.registry[task]["comparison_csv"])

    # -------------------------------------------------------------- validation
    def validate(self, df: pd.DataFrame):
        """Returns (validated_df, report). Raises InputValidationError for unusable input."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise InputValidationError("Input is empty - provide at least one record.")
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        present = [c for c in INPUT_COLUMNS if c in df.columns]
        if len(present) < len(INPUT_COLUMNS) // 2:
            raise InputValidationError(
                "Too few recognised columns. Expected columns such as: " + ", ".join(INPUT_COLUMNS))
        report = {"missing_columns": [c for c in INPUT_COLUMNS if c not in df.columns],
                  "ignored_columns": [c for c in df.columns if c not in INPUT_COLUMNS],
                  "row_issues": {}}
        issues = {i: [] for i in range(len(df))}
        raw = df.reset_index(drop=True)
        for c in NUM_COLS:
            if c not in raw:
                continue
            num = pd.to_numeric(raw[c], errors="coerce")
            bad_type = raw[c].notna() & num.isna()
            lo, hi = VALID_RANGES[c]
            bad_range = num.notna() & ((num < lo) | (num > hi))
            for i in np.where(bad_type)[0]:
                issues[i].append(f"{c}: '{raw.at[i, c]}' is not numeric -> treated as missing")
            for i in np.where(bad_range)[0]:
                issues[i].append(f"{c}: {num[i]} outside valid range [{lo}, {hi}] -> treated as missing")
        for c in CAT_COLS:
            if c not in raw:
                continue
            v = raw[c].astype("object").map(lambda s: s.strip() if isinstance(s, str) else s)
            unknown = v.notna() & ~v.isin(KNOWN_CATEGORIES[c])
            for i in np.where(unknown)[0]:
                issues[i].append(f"{c}: unknown category '{v[i]}' -> handled as unseen category")
        cleaned = DataCleaner().transform(raw)
        miss_frac = cleaned[INPUT_COLUMNS].isna().mean(axis=1)
        rejected = miss_frac > MAX_MISSING_FRACTION
        for i in np.where(rejected)[0]:
            issues[i].append(f"REJECTED: {miss_frac[i]:.0%} of inputs missing/invalid")
        for i in np.where(~rejected & (miss_frac > 0))[0]:
            issues[i].append(f"{int(cleaned.loc[i, INPUT_COLUMNS].isna().sum())} value(s) imputed")
        report["row_issues"] = {i: v for i, v in issues.items() if v}
        report["n_rejected"] = int(rejected.sum())
        return raw, rejected.values, report

    # -------------------------------------------------------------- prediction
    def predict(self, df: pd.DataFrame, cls_model: str | None = None, reg_model: str | None = None,
                threshold: float | None = None, with_clusters: bool = True):
        raw, rejected, report = self.validate(df)
        out = raw.copy()
        ok = ~rejected
        thr = self.registry["classification"]["threshold"] if threshold is None else float(threshold)
        out["cancel_probability"] = np.nan
        out["predicted_status"] = None
        out["predicted_price"] = np.nan
        if ok.any():
            X = raw.loc[ok]
            clf = self.load("classification", cls_model)
            proba = clf.predict_proba(X)[:, 1]
            out.loc[ok, "cancel_probability"] = proba
            out.loc[ok, "predicted_status"] = np.where(proba >= thr, "Canceled", "Not_Canceled")
            reg = self.load("regression", reg_model)
            Xr = X.drop(columns=["avg_price_per_room"], errors="ignore")
            price = reg.predict(Xr)
            comp = X.get("market_segment_type", pd.Series(index=X.index, dtype=object)).astype("object") \
                .map(lambda s: s.strip() if isinstance(s, str) else s).eq("Complementary").values
            out.loc[ok, "predicted_price"] = np.where(comp, 0.0, np.maximum(price, 0))
            if with_clusters:
                km = self.load("clustering", "KMeans++")
                cl = km.predict(X)
                names = self.registry["clustering"]["cluster_names"]
                out.loc[ok, "cluster"] = cl
                out.loc[ok, "segment"] = [names.get(str(c), f"Segment {c}") for c in cl]
        out["validation_notes"] = ["; ".join(report["row_issues"].get(i, [])) for i in range(len(out))]
        return out, report
