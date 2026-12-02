import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ECB_HIST_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
ECB_CSV_NAME = "eurofxref-hist.csv"
MISSING_MARKERS = {"", "N/A", "NA", "nan"}


def download_ecb_zip(destination, url=ECB_HIST_URL, overwrite=False):
    destination = Path(destination)
    if destination.exists() and not overwrite:
        return destination

    with urlopen(url, timeout=60) as response:
        content = response.read()

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if ECB_CSV_NAME not in archive.namelist():
            raise ValueError(f"{ECB_CSV_NAME} not found in the downloaded archive")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return destination


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_ecb_rates(zip_path, currency="USD"):
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(ECB_CSV_NAME) as csv_file:
            raw = pd.read_csv(csv_file, dtype=str, keep_default_na=False)

    raw.columns = raw.columns.str.strip()
    for column in ["Date", currency]:
        if column not in raw.columns:
            raise KeyError(f"Column '{column}' missing from {ECB_CSV_NAME}")

    return raw[["Date", currency]].rename(columns={"Date": "date", currency: "rate_text"})


def clean_rates(raw, end_date=None):
    data = raw.copy()
    data["rate_text"] = data["rate_text"].astype(str).str.strip()
    data["date"] = pd.to_datetime(data["date"].astype(str).str.strip(), format="%Y-%m-%d", errors="coerce")
    data["eur_usd"] = pd.to_numeric(data["rate_text"], errors="coerce")

    is_missing = data["rate_text"].isin(MISSING_MARKERS)
    data["drop_reason"] = None
    data.loc[data["date"].isna(), "drop_reason"] = "invalid date"
    data.loc[data["drop_reason"].isna() & is_missing, "drop_reason"] = "missing rate"
    data.loc[data["drop_reason"].isna() & data["eur_usd"].isna(), "drop_reason"] = "non-numeric rate"
    data.loc[data["drop_reason"].isna() & (data["eur_usd"] <= 0), "drop_reason"] = "non-positive rate"
    if end_date is not None:
        after_cutoff = data["date"] > pd.Timestamp(end_date)
        data.loc[data["drop_reason"].isna() & after_cutoff, "drop_reason"] = "after end date"

    valid = data[data["drop_reason"].isna()]
    repeated = valid[valid["date"].duplicated(keep=False)]
    if not repeated.empty:
        conflicting = repeated.groupby("date")["eur_usd"].nunique()
        conflicting = conflicting[conflicting > 1]
        if not conflicting.empty:
            dates = ", ".join(conflicting.index.strftime("%Y-%m-%d"))
            raise ValueError(f"Same date published with different rates: {dates}")
        exact_copies = valid.index[valid["date"].duplicated(keep="first")]
        data.loc[exact_copies, "drop_reason"] = "duplicate date"

    dropped = data[data["drop_reason"].notna()][["date", "rate_text", "drop_reason"]]
    clean = (
        data[data["drop_reason"].isna()][["date", "eur_usd"]]
        .sort_values("date")
        .reset_index(drop=True)
    )
    clean["eur_usd"] = clean["eur_usd"].astype("float64")
    return clean, dropped.reset_index(drop=True)


def check_clean_rates(rates):
    problems = []
    if list(rates.columns) != ["date", "eur_usd"]:
        problems.append(f"unexpected columns {list(rates.columns)}")
    if rates.empty:
        problems.append("no observations")
    if rates["date"].isna().any():
        problems.append("missing dates")
    if not rates["date"].is_monotonic_increasing or rates["date"].duplicated().any():
        problems.append("dates not strictly increasing")
    if not pd.api.types.is_float_dtype(rates["eur_usd"]):
        problems.append("rate column is not float")
    elif not (rates["eur_usd"].notna().all() and (rates["eur_usd"] > 0).all()):
        problems.append("missing or non-positive rates")
    if problems:
        raise ValueError("Clean rate checks failed: " + "; ".join(problems))
    return True


def summarize_rates(rates):
    gaps = rates["date"].diff().dt.days.dropna()
    lowest = rates.loc[rates["eur_usd"].idxmin()]
    highest = rates.loc[rates["eur_usd"].idxmax()]
    return pd.Series({
        "observations": len(rates),
        "first date": rates["date"].iloc[0].date(),
        "last date": rates["date"].iloc[-1].date(),
        "first rate": rates["eur_usd"].iloc[0],
        "last rate": rates["eur_usd"].iloc[-1],
        "lowest rate": f"{lowest['eur_usd']} on {lowest['date'].date()}",
        "highest rate": f"{highest['eur_usd']} on {highest['date'].date()}",
        "weekend dates": int((rates["date"].dt.dayofweek >= 5).sum()),
        "gaps of 1 day": int((gaps == 1).sum()),
        "gaps of 2-3 days": int(gaps.between(2, 3).sum()),
        "gaps of 4+ days": int((gaps >= 4).sum()),
        "longest gap (days)": int(gaps.max()),
    })


def observations_per_year(rates):
    return rates.groupby(rates["date"].dt.year).size().rename("observations")


def save_rates(rates, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rates.to_csv(path, index=False, date_format="%Y-%m-%d")
    return path


def load_rates(path):
    rates = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
    check_clean_rates(rates)
    return rates


DEFAULT_SPLITS = {
    "train": ("1999-01-01", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-12-31"),
}


def add_log_returns(rates):
    check_clean_rates(rates)
    returns = rates.copy()
    returns["prev_date"] = returns["date"].shift(1)
    returns["gap_days"] = (returns["date"] - returns["prev_date"]).dt.days
    returns["log_return"] = np.log(returns["eur_usd"] / returns["eur_usd"].shift(1))
    returns = returns.iloc[1:].reset_index(drop=True)
    returns["gap_days"] = returns["gap_days"].astype(int)
    if not np.isfinite(returns["log_return"]).all():
        raise ValueError("Non-finite log returns found")
    return returns[["date", "prev_date", "gap_days", "eur_usd", "log_return"]]


def split_by_date(returns, splits=DEFAULT_SPLITS):
    periods = [(name, pd.Timestamp(start), pd.Timestamp(end)) for name, (start, end) in splits.items()]
    for (_, _, end_before), (name, start, _) in zip(periods, periods[1:]):
        if start <= end_before:
            raise ValueError(f"Split '{name}' starts before the previous split ends")

    parts = {}
    for name, start, end in periods:
        part = returns[returns["date"].between(start, end)].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Split '{name}' has no observations")
        parts[name] = part

    used = sum(len(part) for part in parts.values())
    if used != len(returns):
        raise ValueError(f"{len(returns) - used} returns fall outside every split period")
    return parts


def fit_standardizer(train_returns):
    values = np.asarray(train_returns, dtype="float64")
    std = values.std(ddof=0)
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training standard deviation must be positive")
    return {"mean": float(values.mean()), "std": float(std), "ddof": 0, "n_train": int(values.size)}


def standardize(values, params):
    return (np.asarray(values, dtype="float64") - params["mean"]) / params["std"]


def inverse_standardize(values, params):
    return np.asarray(values, dtype="float64") * params["std"] + params["mean"]


def add_standardized_column(parts, params):
    return {name: part.assign(z_return=standardize(part["log_return"], params)) for name, part in parts.items()}


def save_splits(parts, folder, prefix="returns"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, part in parts.items():
        paths[name] = folder / f"{prefix}_{name}.csv"
        part.to_csv(paths[name], index=False, date_format="%Y-%m-%d")
    return paths


def load_split(path):
    return pd.read_csv(path, parse_dates=["date", "prev_date"], float_precision="round_trip")


def save_params(params, path, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**params, **extra}, indent=2))
    return path


def load_params(path):
    return json.loads(Path(path).read_text())


def split_summary(parts):
    rows = {}
    for name, part in parts.items():
        rows[name] = {
            "first date": part["date"].iloc[0].date(),
            "last date": part["date"].iloc[-1].date(),
            "returns": len(part),
            "mean": part["log_return"].mean(),
            "std": part["log_return"].std(ddof=0),
        }
    return pd.DataFrame(rows).T


SEQUENCE_LENGTH = 64


def make_windows(values, length=SEQUENCE_LENGTH, stride=1):
    values = np.asarray(values, dtype="float64")
    if values.ndim != 1:
        raise ValueError("Expected a 1-D series of returns")
    if length <= 0 or stride <= 0:
        raise ValueError("Window length and stride must be positive")
    if len(values) < length:
        raise ValueError(f"Need at least {length} observations, got {len(values)}")
    windows = np.lib.stride_tricks.sliding_window_view(values, length)[::stride]
    return np.ascontiguousarray(windows, dtype=np.float32)


def window_dates(dates, length=SEQUENCE_LENGTH, stride=1):
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    starts = np.arange(0, len(dates) - length + 1, stride)
    return pd.DataFrame({
        "window": np.arange(len(starts)),
        "start_row": starts,
        "start_date": dates.iloc[starts].to_numpy(),
        "end_date": dates.iloc[starts + length - 1].to_numpy(),
    })


def build_windows(parts, column="z_return", length=SEQUENCE_LENGTH, stride=1):
    arrays, dates = {}, {}
    for name, part in parts.items():
        arrays[name] = make_windows(part[column], length, stride)
        dates[name] = window_dates(part["date"], length, stride)
    return arrays, dates


def check_windows(windows, dates, part, column="z_return", length=SEQUENCE_LENGTH):
    problems = []
    expected_count = len(dates)
    if windows.dtype != np.float32:
        problems.append(f"dtype is {windows.dtype}, expected float32")
    if windows.ndim != 2 or windows.shape != (expected_count, length):
        problems.append(f"shape is {windows.shape}, expected ({expected_count}, {length})")
    if not np.isfinite(windows).all():
        problems.append("non-finite values")
    if dates["start_date"].min() < part["date"].min() or dates["end_date"].max() > part["date"].max():
        problems.append("a window reaches outside its split")
    if not (dates["start_date"].is_monotonic_increasing and (dates["start_date"] <= dates["end_date"]).all()):
        problems.append("window dates out of order")
    if not problems:
        source = part[column].to_numpy(dtype=np.float32)
        expected = np.stack([source[start:start + length] for start in dates["start_row"]])
        if not np.array_equal(windows, expected):
            problems.append("window values do not match the series in order")
    if problems:
        raise ValueError("Window checks failed: " + "; ".join(problems))
    return True


def save_windows(arrays, dates, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, windows in arrays.items():
        paths[name] = folder / f"X_{name}.npy"
        np.save(paths[name], windows)
        dates[name].to_csv(folder / f"window_dates_{name}.csv", index=False, date_format="%Y-%m-%d")
    return paths



def load_windows(folder, names=("train", "val", "test")):
    folder = Path(folder)
    return {name: np.load(folder / f"X_{name}.npy") for name in names}


def prepare_dataset(zip_path, end_date, splits=DEFAULT_SPLITS, length=SEQUENCE_LENGTH, currency="USD"):
    raw = read_ecb_rates(zip_path, currency=currency)
    rates, dropped = clean_rates(raw, end_date=end_date)
    returns = add_log_returns(rates)
    parts = split_by_date(returns, splits)
    params = fit_standardizer(parts["train"]["log_return"])
    scaled = add_standardized_column(parts, params)
    windows, dates = build_windows(scaled, column="z_return", length=length)
    for name in windows:
        check_windows(windows[name], dates[name], scaled[name], column="z_return", length=length)
    return {
        "rates": rates,
        "dropped": dropped,
        "returns": returns,
        "splits": scaled,
        "params": params,
        "windows": windows,
        "window_dates": dates,
    }


def load_processed(folder, names=("train", "val", "test")):
    folder = Path(folder)
    return {
        "windows": load_windows(folder, names),
        "splits": {name: load_split(folder / f"returns_{name}.csv") for name in names},
        "params": load_params(folder / "standardization_params.json"),
    }
