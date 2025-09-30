import argparse
import joblib
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report

from utils import load_data, ensure_dirs, MODELS_DIR, RESULTS_DIR
from preprocess import batch_clean


def make_search(X, y):
    """Create GridSearchCV with dynamic n_splits based on dataset size."""
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.95,
        strip_accents="unicode"
    )

    pipeline = Pipeline([("tfidf", tfidf), ("clf", LogisticRegression())])

    param_grid = [
        {"clf": [LogisticRegression(max_iter=500)], "clf__C": [0.5, 1.0, 2.0]},
        {"clf": [LinearSVC()], "clf__C": [0.5, 1.0, 2.0]},
        {"clf": [MultinomialNB()], "clf__alpha": [0.5, 1.0]},
        {"clf": [RandomForestClassifier()], "clf__max_depth": [None, 10, 20]},
    ]

    # Dynamically choose CV folds
    class_counts = Counter(y)
    min_class_count = min(class_counts.values())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        n_splits = 2

    print(f"ℹ️ Using StratifiedKFold with n_splits={n_splits}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )


def main(args):
    ensure_dirs()

    df_train, df_val, _ = load_data(csv_path=args.csv)
    X_train, y_train = batch_clean(df_train["text"]), df_train["label"]
    X_val, y_val = batch_clean(df_val["text"]), df_val["label"]

    search = make_search(X_train, y_train)
    search.fit(X_train, y_train)

    print(f"\n✅ Best params: {search.best_params_}")
    print(f"✅ Best CV score (f1_macro): {search.best_score_:.4f}")

    # Validation performance
    val_pred = search.predict(X_val)
    report = classification_report(y_val, val_pred, digits=4)
    print("\n📊 Validation Report:\n", report)

    # Save best model + report
    joblib.dump(search.best_estimator_, MODELS_DIR / "best_model.joblib")
    print(f"\n💾 Model saved to {MODELS_DIR / 'best_model.joblib'}")
    print(f"📄 Validation report saved to {RESULTS_DIR / 'validation_report.txt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV with columns: text,label")
    args = parser.parse_args()
    main(args)
