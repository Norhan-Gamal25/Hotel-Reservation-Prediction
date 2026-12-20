"""Reusable, picklable preprocessing components for the Hotel Reservation ML system.

Every learned transformation is fit on training data only (inside sklearn Pipelines);
the stateless cleaners below are safe to apply to any new record at inference time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ----------------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------------
ID_COL = "Booking_ID"
CLS_TARGET = "booking_status"          # classification target (Canceled = 1)
REG_TARGET = "avg_price_per_room"      # regression target (EUR per night)
POSITIVE_LABEL = "Canceled"

NUM_COLS = [
    "no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
    "required_car_parking_space", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "repeated_guest", "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled", "avg_price_per_room", "no_of_special_requests",
]
CAT_COLS = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]
RAW_FEATURES = NUM_COLS[:12] + ["avg_price_per_room", "no_of_special_requests"] + CAT_COLS
# Canonical input order (what the app/CSV should provide; order does not matter at inference)
INPUT_COLUMNS = [
    "no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
    "type_of_meal_plan", "required_car_parking_space", "room_type_reserved", "lead_time",
    "arrival_year", "arrival_month", "arrival_date", "market_segment_type", "repeated_guest",
    "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
    "avg_price_per_room", "no_of_special_requests",
]

KNOWN_CATEGORIES = {
    "type_of_meal_plan": ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"],
    "room_type_reserved": [f"Room_Type {i}" for i in range(1, 8)],
    "market_segment_type": ["Online", "Offline", "Corporate", "Complementary", "Aviation"],
}

# Optional context columns used by the combined INN + Hotel-Booking-Demand model (missing at inference -> INN defaults)
EXTRA_CAT_COLS = ["hotel_source", "deposit_type", "customer_type"]

# Plausible ranges -> values outside become NaN (invalid record parts) and are imputed.
VALID_RANGES = {
    "no_of_adults": (0, 10), "no_of_children": (0, 5),      # 9-10 children in one room = data error
    "no_of_weekend_nights": (0, 14), "no_of_week_nights": (0, 35),
    "required_car_parking_space": (0, 1), "lead_time": (0, 800),
    "arrival_year": (2015, 2035), "arrival_month": (1, 12), "arrival_date": (1, 31),
    "repeated_guest": (0, 1), "no_of_previous_cancellations": (0, 100),
    "no_of_previous_bookings_not_canceled": (0, 200),
    "avg_price_per_room": (0, 1000), "no_of_special_requests": (0, 10),
}


def _normalise_category(s: pd.Series) -> pd.Series:
    s = s.astype("object").where(s.notna(), None)
    s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    return s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})


class DataCleaner(BaseEstimator, TransformerMixin):
    """Stateless cleaning: column alignment, type coercion and invalid-value handling.

    * accepts columns in any order and ignores extra columns (e.g. Booking_ID, targets)
    * missing columns are created as NaN (imputed downstream)
    * non-numeric strings in numeric columns -> NaN
    * values outside VALID_RANGES -> NaN
    * impossible calendar dates (e.g. 29-Feb-2018) are clipped to the last valid day
    * a zero room price is only valid for Complementary bookings, otherwise -> NaN
    * keep_extra=True also keeps EXTRA_CAT_COLS (hotel_source defaults to 'INN')
    """

    def __init__(self, keep_extra: bool = False):
        self.keep_extra = keep_extra

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=X.index)
        for c in NUM_COLS:
            col = X[c] if c in X.columns else pd.Series(np.nan, index=X.index)
            out[c] = pd.to_numeric(col, errors="coerce").astype(float)
            lo, hi = VALID_RANGES[c]
            out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
        for c in CAT_COLS:
            col = X[c] if c in X.columns else pd.Series(np.nan, index=X.index)
            out[c] = _normalise_category(col)
        # integer-valued counts: round fractional inputs
        int_cols = [c for c in NUM_COLS if c != "avg_price_per_room"]
        out[int_cols] = out[int_cols].round()
        # calendar validity (clip day to month length, handles 29-Feb on non-leap years)
        y, m, d = out["arrival_year"], out["arrival_month"], out["arrival_date"]
        ok = y.notna() & m.notna() & d.notna()
        if ok.any():
            dim = pd.to_datetime(
                pd.DataFrame({"year": y[ok].astype(int), "month": m[ok].astype(int), "day": 1})
            ) + pd.offsets.MonthEnd(0)
            out.loc[ok, "arrival_date"] = np.minimum(d[ok].values, dim.dt.day.values)
        # zero price only legitimate for complimentary stays
        zero_paid = (out["avg_price_per_room"] == 0) & (out["market_segment_type"] != "Complementary")
        out.loc[zero_paid, "avg_price_per_room"] = np.nan
        if self.keep_extra:
            for c in EXTRA_CAT_COLS:
                col = X[c] if c in X.columns else pd.Series(np.nan, index=X.index)
                out[c] = _normalise_category(col)
            out["hotel_source"] = out["hotel_source"].fillna("INN")
            return out[RAW_FEATURES + EXTRA_CAT_COLS]
        return out[RAW_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(RAW_FEATURES + (EXTRA_CAT_COLS if self.keep_extra else []), dtype=object)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Builds model features from cleaned raw columns.

    mode:
      'engineered' - original features + domain features (default)
      'original'   - original features only
    include_price: False for the regression task (price is the target -> no leakage).
    """

    def __init__(self, mode: str = "engineered", include_price: bool = True):
        self.mode = mode
        self.include_price = include_price

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if not self.include_price:
            X = X.drop(columns=["avg_price_per_room"], errors="ignore")
        if self.mode == "original":
            return X
        nights = X["no_of_weekend_nights"] + X["no_of_week_nights"]
        guests = X["no_of_adults"] + X["no_of_children"]
        X["total_nights"] = nights
        X["total_guests"] = guests
        X["weekend_ratio"] = np.where(nights > 0, X["no_of_weekend_nights"] / nights.replace(0, np.nan), 0.0)
        X["is_family"] = (X["no_of_children"] > 0).astype(float).where(X["no_of_children"].notna())
        X["log_lead_time"] = np.log1p(X["lead_time"])
        X["has_special_request"] = (X["no_of_special_requests"] > 0).astype(float).where(
            X["no_of_special_requests"].notna())
        prev_total = X["no_of_previous_cancellations"] + X["no_of_previous_bookings_not_canceled"]
        X["prev_cancel_ratio"] = np.where(prev_total > 0, X["no_of_previous_cancellations"] / prev_total.replace(0, np.nan), 0.0)
        X.loc[prev_total.isna(), "prev_cancel_ratio"] = np.nan
        # calendar features derived from the arrival date
        ok = X[["arrival_year", "arrival_month", "arrival_date"]].notna().all(axis=1)
        dt = pd.Series(pd.NaT, index=X.index, dtype="datetime64[ns]")
        if ok.any():
            dt[ok] = pd.to_datetime(pd.DataFrame({
                "year": X.loc[ok, "arrival_year"].astype(int),
                "month": X.loc[ok, "arrival_month"].astype(int),
                "day": X.loc[ok, "arrival_date"].astype(int)}), errors="coerce")
        X["arrival_weekday"] = dt.dt.weekday.astype(float)
        X["arrival_weekofyear"] = dt.dt.isocalendar().week.astype(float)
        booking_dt = dt - pd.to_timedelta(X["lead_time"], unit="D")
        X["booking_month"] = booking_dt.dt.month.astype(float)
        X["month_sin"] = np.sin(2 * np.pi * X["arrival_month"] / 12)
        X["month_cos"] = np.cos(2 * np.pi * X["arrival_month"] / 12)
        if self.include_price:
            X["price_per_guest"] = X["avg_price_per_room"] / guests.where(guests > 0)
            X["total_stay_cost"] = X["avg_price_per_room"] * nights
        return X

    def set_output(self, *, transform=None):
        return self


# Continuous, right-skewed variables eligible for capping. Sparse count features (previous bookings, ratios) and
# calendar fields are deliberately excluded: their "outliers" are informative or the fences would collapse them to 0.
CAP_COLUMNS = ["lead_time", "avg_price_per_room", "no_of_week_nights", "no_of_weekend_nights", "total_nights",
               "price_per_guest", "total_stay_cost"]


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorises continuous columns using bounds learned on the training fold only.

    method: 'iqr' (Q3 + k*IQR, default k=1.5), 'zscore' (mean + k*std, default k=3) or 'none'.
    tails : 'upper' (default) caps only the long right tail - all capped variables are bounded below by 0 and
            low values (e.g. zero-price complimentary stays, same-day bookings) are valid; 'both' caps both tails.
    Capping keeps valid extreme observations (rows are never dropped).
    """

    def __init__(self, method: str = "iqr", k: float | None = None, tails: str = "upper", columns=None):
        self.method = method
        self.k = k
        self.tails = tails
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        cols = self.columns if self.columns is not None else CAP_COLUMNS
        self.columns_ = [c for c in cols if c in X.columns]
        self.bounds_ = {}
        for c in self.columns_:
            v = X[c].dropna()
            if self.method == "iqr":
                k = 1.5 if self.k is None else self.k
                q1, q3 = v.quantile([0.25, 0.75])
                lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            elif self.method == "zscore":
                k = 3.0 if self.k is None else self.k
                lo, hi = v.mean() - k * v.std(), v.mean() + k * v.std()
            else:
                continue
            self.bounds_[c] = (lo if self.tails == "both" else -np.inf, hi)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.method == "none":
            return X
        for c, (lo, hi) in self.bounds_.items():
            if c in X.columns:
                X[c] = X[c].clip(lo, hi)
        return X

    def set_output(self, *, transform=None):
        return self


CLUSTER_FEATURES = [
    "log_lead_time", "total_nights", "total_guests", "no_of_special_requests", "is_online",
]


class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Behavioural feature view used for guest segmentation.

    Both targets (booking_status and avg_price_per_room) are excluded from the inputs;
    they are only used afterwards to profile the clusters.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = FeatureEngineer(mode="engineered", include_price=False).transform(X)
        X["is_online"] = (X["market_segment_type"] == "Online").astype(float).where(X["market_segment_type"].notna())
        return X[CLUSTER_FEATURES].astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(CLUSTER_FEATURES, dtype=object)

    def set_output(self, *, transform=None):
        return self
