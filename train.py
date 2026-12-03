"""Predict weight category from lifestyle and health indicators.

Usage: python train.py path/to/obesity.csv
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

TARGET = "NObeyesdad"
SEED = 42
OUT = Path("results")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close("all")


def load(path):
    df = pd.read_csv(path).drop(columns=["id"], errors="ignore")
    if TARGET not in df.columns:
        sys.exit(f"Column '{TARGET}' not found. Columns: {list(df.columns)}")
    return df.drop_duplicates().dropna(subset=[TARGET])


def explore(df):
    df.describe(include="all").T.to_csv(OUT / "summary.csv")
    df.isna().sum().to_csv(OUT / "missing_values.csv")
    df[TARGET].value_counts().plot.barh(title="Class distribution")
    save("class_distribution.png")
    num = df.select_dtypes("number")
    plt.figure(figsize=(8, 7))
    plt.imshow(num.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(num.shape[1]), num.columns, rotation=90)
    plt.yticks(range(num.shape[1]), num.columns)
    plt.colorbar()
    save("correlation.png")


def build_search(X, model, grid):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    pipe = Pipeline([("prep", prep), ("select", SelectKBest(f_classif)), ("model", model)])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, {"select__k": [10, "all"], **grid},
                        scoring="f1_macro", cv=cv, n_jobs=-1)


MODELS = {
    "logistic_regression": (LogisticRegression(max_iter=5000), {"model__C": [0.1, 1, 10]}),
    "knn": (KNeighborsClassifier(), {"model__n_neighbors": [3, 7, 11]}),
    "svm": (SVC(), {"model__C": [1, 10]}),
    "random_forest": (RandomForestClassifier(random_state=SEED), {"model__n_estimators": [200]}),
    "gradient_boosting": (GradientBoostingClassifier(random_state=SEED), {"model__max_depth": [2, 3]}),
}


def run(df, drop, tag):
    X, y = df.drop(columns=[TARGET, *drop]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    rows, fitted = [], {}
    for name, (model, grid) in MODELS.items():
        search = build_search(X, model, grid).fit(X_tr, y_tr)
        fitted[name] = search
        rows.append({"model": name, "cv_macro_f1": search.best_score_,
                     "params": search.best_params_})
    table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    table.to_csv(OUT / f"{tag}_model_comparison.csv", index=False)

    # Model is chosen on cross-validation; the test set is used only once.
    best_name = table.iloc[0]["model"]
    best = fitted[best_name].best_estimator_
    pred = best.predict(X_te)
    report = classification_report(y_te, pred, zero_division=0)
    (OUT / f"{tag}_test_report.txt").write_text(f"Best model: {best_name}\n\n{report}")
    ConfusionMatrixDisplay.from_predictions(y_te, pred, xticks_rotation=90)
    plt.gcf().set_size_inches(9, 8)
    save(f"{tag}_confusion_matrix.png")

    imp = permutation_importance(best, X_te, y_te, scoring="f1_macro",
                                 n_repeats=10, random_state=SEED)
    pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(
        title="Permutation importance")
    save(f"{tag}_feature_importance.png")
    joblib.dump(best, OUT / f"{tag}_model.joblib")
    print(f"\n== {tag} ==\n{table[['model', 'cv_macro_f1']].to_string(index=False)}\n{report}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    OUT.mkdir(exist_ok=True)
    data = load(sys.argv[1])
    explore(data)
    run(data, [], "all_features")
    # Height and Weight nearly determine the label (BMI), so also test without them.
    run(data, ["Height", "Weight"], "lifestyle_only")
