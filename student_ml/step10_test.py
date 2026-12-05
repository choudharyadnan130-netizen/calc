import pandas as pd
from sklearn.base import clone
from .step04_algorithms import BASELINE
from .step07_validate import evaluate


def rank(report, metric):
    return sorted(report, key=lambda row: (-row[metric], -row["roc_auc"]))


def final_test(candidates, report, training, validation, test, metric):
    winner = rank([row for row in report if row["model"] != BASELINE], metric)[0]
    X = pd.concat([training[0], validation[0]])
    y = pd.concat([training[1], validation[1]])
    champion = clone(candidates[winner["stage"], winner["model"]]).fit(X, y)
    baseline = clone(candidates["Base", BASELINE]).fit(X, y)
    context = X.fillna(X.median()).groupby(y).mean()
    return champion, winner, evaluate(champion, *test), evaluate(baseline, *test), context
