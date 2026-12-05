import pandas as pd
from .schema import FEATURES, ID, LABELS, TARGET


def clean(frame):
    data = frame.copy()
    exact_duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    labels = data[TARGET].astype("string").str.strip().str.lower().map(LABELS)
    invalid_labels = int(labels.isna().sum())
    data[TARGET] = labels
    data = data.dropna(subset=[TARGET]).copy()
    duplicate_ids = 0
    if ID in data:
        ids = data[ID].astype("string").str.strip()
        duplicate = ids.notna() & ids.ne("") & ids.duplicated()
        duplicate_ids = int(duplicate.sum())
        data = data.loc[~duplicate].copy()
    numeric = data[FEATURES].apply(pd.to_numeric, errors="coerce").replace(
        [float("inf"), -float("inf")], float("nan")
    )
    clipped = int(((numeric < 0) | (numeric > 100)).sum().sum())
    X = numeric.clip(0, 100).reset_index(drop=True)
    y = data[TARGET].astype(int).reset_index(drop=True)
    return X, y, {
        "Exact duplicate rows removed": exact_duplicates,
        "Repeated student IDs removed": duplicate_ids,
        "Missing or invalid labels removed": invalid_labels,
        "Scores clipped to 0–100": clipped,
        "Missing feature cells for imputation": int(X.isna().sum().sum()),
        "Rows retained": len(y),
    }
