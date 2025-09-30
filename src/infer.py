import argparse
import joblib
from pathlib import Path

from preprocess import batch_clean
from utils import MODELS_DIR

def main(args):
    model_path = Path(args.model) if args.model else (MODELS_DIR / "best_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train first.")
    model = joblib.load(model_path)

    text = args.text
    if not text:
        raise SystemExit("Provide --text 'your sentence'")
    cleaned = batch_clean([text])
    pred = model.predict(cleaned)[0]
    print(f"Input: {text}\nPrediction: {pred}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="Text to classify")
    parser.add_argument("--model", type=str, default=None, help="Path to saved joblib model")
    args = parser.parse_args()
    main(args)
