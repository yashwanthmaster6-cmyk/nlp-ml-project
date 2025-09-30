import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_data.csv"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

def ensure_dirs():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def load_data(csv_path=None, test_size=0.2, val_size=0.1, random_state=42):
    path = Path(csv_path) if csv_path else DATA_PATH
    df = pd.read_csv(path)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must have 'text' and 'label' columns")

    # Handle tiny datasets (skip splitting if too few rows)
    if len(df) < 30:
        print("⚠️ Dataset is very small — skipping train/val/test split.")
        return df, df, df

    # Normal stratified split
    df_trainval, df_test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=random_state
    )
    rel_val_size = val_size / (1 - test_size)
    df_train, df_val = train_test_split(
        df_trainval, test_size=rel_val_size, stratify=df_trainval["label"], random_state=random_state
    )

    return df_train.reset_index(drop=True), df_val.reset_index(drop=True), df_test.reset_index(drop=True)
