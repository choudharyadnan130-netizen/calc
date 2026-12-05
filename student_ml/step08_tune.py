from sklearn.model_selection import GridSearchCV
from .step07_validate import evaluate, scoring


def tune(models, training, validation, settings, cv, smallest_fold):
    grids = {
        "Logistic Regression": {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
        "K-Nearest Neighbours": {"n_neighbors": [k for k in (1, 3, 5, 9, 15) if k <= smallest_fold],
                                 "weights": ["uniform", "distance"]},
        "Decision Tree": {"max_depth": [2, 4, 6], "min_samples_leaf": [1, 2, 4]},
        "Gaussian Naive Bayes": {"var_smoothing": [1e-9, 1e-6, 1e-3, 0.1]},
    }
    tuned, report = {}, []
    for name, grid in grids.items():
        search = GridSearchCV(models[name], {f"model__{key}": values for key, values in grid.items()},
                              cv=cv, scoring=scoring(settings.metric), error_score="raise")
        search.fit(*training)
        tuned[name] = search.best_estimator_
        report.append({"model": name, "stage": "Tuned", **evaluate(tuned[name], *validation),
                       "cv_mean": float(search.best_score_),
                       "params": {key.removeprefix("model__"): value for key, value in search.best_params_.items()}})
    return tuned, report
