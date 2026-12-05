from dataclasses import asdict
from .schema import Settings
from .step02_eda import profile
from .step03_clean import clean
from .step04_algorithms import algorithms, BASELINE
from .step05_split_preprocess import split, stratified_cv
from .step06_train import train
from .step07_validate import validate
from .step08_tune import tune
from .step09_ensembles import ensembles
from .step10_test import final_test, rank


def run(frame, settings=Settings(), progress=lambda message: None):
    if settings.metric not in {"accuracy", "recall", "f1"} or not 0 <= settings.goal <= 1:
        raise ValueError("Choose F1, accuracy or recall and a goal from zero to one.")
    progress("Profiling and cleaning data")
    eda = profile(frame)
    X, y, cleaning = clean(frame)
    if y.nunique() != 2:
        raise ValueError("Training data must contain both support labels after cleaning.")
    training, validation, test = split(X, y, settings)
    cv = stratified_cv(training[1], settings.seed)
    smallest_fold = min(len(indices) for indices, _ in cv.split(*training))

    progress("Training and validating four models")
    models, times = train(algorithms(settings.seed, smallest_fold), *training)
    report = validate(models, training, validation, settings, cv, times)
    candidates = {("Base", name): model for name, model in models.items()}
    base = rank([row for row in report if row["model"] != BASELINE], settings.metric)[0]
    improved = settings.force_tuning or base[settings.metric] < settings.goal
    if improved:
        progress("Tuning hyperparameters with stratified cross-validation")
        tuned, rows = tune(models, training, validation, settings, cv, smallest_fold)
        report.extend(rows)
        candidates.update({("Tuned", name): model for name, model in tuned.items()})
        progress("Fitting voting, stacking and bagged trees")
        combined, rows = ensembles(tuned, training, validation, settings, cv)
        report.extend(rows)
        candidates.update({("Ensemble", name): model for name, model in combined.items()})

    progress("Refitting the champion and scoring the held-out test set")
    model, winner, metrics, baseline, context = final_test(
        candidates, report, training, validation, test, settings.metric
    )
    package = {"model": model, "name": winner["model"], "stage": winner["stage"],
               "settings": asdict(settings), "metrics": metrics, "class_means": context}
    return {"package": package, "eda": eda, "cleaning": cleaning, "baseline": baseline,
            "validation": rank(report, settings.metric), "tuning_ran": improved,
            "splits": [{"split": name, "rows": len(labels), "support_yes": int(labels.sum()),
                        "support_no": int((labels == 0).sum())}
                       for name, (_, labels) in zip(("Train", "Validation", "Test"),
                                                    (training, validation, test))]}
