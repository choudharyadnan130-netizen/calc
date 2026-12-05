import pandas as pd
from .schema import FEATURES, TARGET, LABELS


def profile(frame):
    numeric = frame[FEATURES].apply(pd.to_numeric, errors="coerce").replace(
        [float("inf"), -float("inf")], float("nan")
    )
    labels = frame[TARGET].astype("string").str.strip().str.lower().map(LABELS)
    lower, upper = numeric.quantile(0.25), numeric.quantile(0.75)
    spread = upper - lower
    summary = numeric.describe().T
    summary["skew"] = numeric.skew()
    summary["iqr_outliers"] = ((numeric < lower - 1.5 * spread) | (numeric > upper + 1.5 * spread)).sum()
    summary["outside_0_100"] = ((numeric < 0) | (numeric > 100)).sum()
    return {
        "shape": frame.shape,
        "duplicates": int(frame.duplicated().sum()),
        "columns": pd.DataFrame({"type": frame.dtypes.astype(str), "missing": frame.isna().sum()}),
        "summary": summary,
        "balance": labels.map({0: "No", 1: "Yes"}).fillna("Missing or invalid").value_counts(),
        "correlation": numeric.assign(needs_support=labels).corr(),
        "class_means": numeric.groupby(labels.map({0: "No", 1: "Yes"})).mean(),
    }
