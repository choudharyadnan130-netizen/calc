from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

BASELINE = "Majority baseline"
MODEL_NOTES = {
    "Logistic Regression": "Estimates support probability from a linear combination of scores.",
    "K-Nearest Neighbours": "Uses the outcomes of students with similar scaled scores.",
    "Decision Tree": "Learns score thresholds and interactions through branching rules.",
    "Gaussian Naive Bayes": "Models how each score is distributed within each class.",
    BASELINE: "Always predicts the most common training label.",
}


def algorithms(seed, smallest_fold):
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=min(5, smallest_fold)),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_split=4, min_samples_leaf=2, random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
        BASELINE: DummyClassifier(strategy="most_frequent"),
    }
