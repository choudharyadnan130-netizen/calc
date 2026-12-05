import pandas as pd
from .schema import FEATURES, TARGET, ID


def read_csv(source):
    frame = pd.read_csv(source, dtype={ID: "string", TARGET: "string"}, encoding="utf-8-sig")
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    return frame
