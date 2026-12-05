from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from .step05_split_preprocess import with_preprocessing
from .step07_validate import evaluate


def ensembles(tuned, training, validation, settings, cv):
    members = [(f"member_{index}", estimator) for index, estimator in enumerate(tuned.values())]
    candidates = {
        "Soft Voting": VotingClassifier(members, voting="soft"),
        "Stacking": StackingClassifier(members, final_estimator=LogisticRegression(), cv=cv,
                                       stack_method="predict_proba"),
        "Bagged Trees": with_preprocessing(RandomForestClassifier(n_estimators=60, max_depth=6,
                                                                 random_state=settings.seed)),
    }
    report = []
    for name, model in candidates.items():
        model.fit(*training)
        report.append({"model": name, "stage": "Ensemble", **evaluate(model, *validation)})
    return candidates, report
