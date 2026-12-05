from dataclasses import dataclass

FEATURES = ["attendance_pct", "assignment_pct", "quiz_score"]
TARGET = "needs_support"
ID = "student_id"
LABELS = {"yes": 1, "y": 1, "true": 1, "1": 1, "1.0": 1,
          "no": 0, "n": 0, "false": 0, "0": 0, "0.0": 0}


@dataclass(frozen=True)
class Settings:
    metric: str = "f1"
    goal: float = 0.90
    test_size: float = 0.15
    validation_size: float = 0.15
    seed: int = 42
    force_tuning: bool = False
