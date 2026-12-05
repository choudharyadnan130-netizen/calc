from time import perf_counter
from .step05_split_preprocess import with_preprocessing


def train(estimators, X, y):
    models, times = {}, {}
    for name, estimator in estimators.items():
        start = perf_counter()
        models[name] = with_preprocessing(estimator).fit(X, y)
        times[name] = perf_counter() - start
    return models, times
