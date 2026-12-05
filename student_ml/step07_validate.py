from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_val_score

THRESHOLD = 0.5


def evaluate(model, X, y):
    probability = model.predict_proba(X)[:, 1]
    predicted = probability >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def scoring(metric):
    def score(model, X, y):
        return evaluate(model, X, y)[metric]
    return score


def validate(models, training, validation, settings, cv, times):
    report = []
    for name, model in models.items():
        metrics = evaluate(model, *validation)
        train_metrics = evaluate(model, *training)
        scores = cross_val_score(model, *training, cv=cv, scoring=scoring(settings.metric), error_score="raise")
        report.append({"model": name, "stage": "Base", **metrics,
                       "train_seconds": times[name], "cv_folds": cv.n_splits,
                       "cv_mean": float(scores.mean()), "cv_std": float(scores.std()),
                       "train_validation_gap": train_metrics[settings.metric] - metrics[settings.metric]})
    return report
