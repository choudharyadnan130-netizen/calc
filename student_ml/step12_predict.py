import math
import pandas as pd
from .schema import FEATURES
from .step07_validate import THRESHOLD


def predict(package, values):
    row = {}
    notes = []
    for name in FEATURES:
        value = values.get(name)
        if value is None:
            if name != "assignment_pct":
                raise ValueError(f"{name} is required.")
            row[name] = float("nan")
            notes.append("Assignment score missing. The pipeline uses the training median.")
            continue
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        row[name] = min(100.0, max(0.0, value))
        if row[name] != value:
            notes.append(f"{name} was clipped to {row[name]:g}.")
    probability = float(package["model"].predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1])
    band = next(label for minimum, label in ((0.75, "High risk"), (0.50, "Moderate risk"),
                (0.25, "Watch list"), (0, "On track")) if probability >= minimum)
    return {"probability": probability, "label": "Needs support" if probability >= THRESHOLD else "On track",
            "risk_band": band, "notes": notes}
