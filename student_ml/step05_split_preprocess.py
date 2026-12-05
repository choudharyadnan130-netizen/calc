from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def split(X, y, settings):
    fractions = (settings.test_size, settings.validation_size)
    if any(not 0 < fraction <= 0.40 for fraction in fractions):
        raise ValueError("Test and validation fractions must each be above zero and at most 0.40.")
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=settings.test_size, random_state=settings.seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=settings.validation_size / (1 - settings.test_size),
        random_state=settings.seed, stratify=y_dev
    )
    if any(labels.nunique() != 2 for labels in (y_train, y_val, y_test)):
        raise ValueError("Each split needs both labels. Add minority-class rows or change the split sizes.")
    if y_train.value_counts().min() < 2:
        raise ValueError("Training needs at least two students per class for cross-validation.")
    empty = X_train.columns[X_train.isna().all()].tolist()
    if empty:
        raise ValueError(f"No training values available for: {', '.join(empty)}.")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def stratified_cv(y, seed):
    return StratifiedKFold(n_splits=min(5, int(y.value_counts().min())), shuffle=True, random_state=seed)


def with_preprocessing(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
