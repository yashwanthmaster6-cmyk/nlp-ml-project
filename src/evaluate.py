import argparse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from utils import load_data, RESULTS_DIR, MODELS_DIR
from preprocess import batch_clean

def main(args):
    model_path = Path(args.model) if args.model else (MODELS_DIR / "best_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train first.")

    model = joblib.load(model_path)

    _, _, df_test = load_data(csv_path=args.csv)
    X_test = batch_clean(df_test["text"].tolist())
    y_test = df_test["label"].values

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, digits=4)
    print("\nTest report:\n", report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    labels = sorted(list(set(y_test)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(xticks_rotation=45)
    plt.tight_layout()
    fig_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(fig_path, dpi=160)
    print(f"Saved confusion matrix → {fig_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV with columns: text,label")
    parser.add_argument("--model", type=str, default=None, help="Path to saved joblib model")
    args = parser.parse_args()
    main(args)
