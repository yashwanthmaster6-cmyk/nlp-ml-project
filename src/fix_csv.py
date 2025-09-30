import csv
from pathlib import Path

inp = Path("data/sample_data.csv")
out = Path("data/sample_data_fixed.csv")

with inp.open("r", encoding="utf-8") as f_in, out.open("w", newline="", encoding="utf-8") as f_out:
    writer = csv.writer(f_out)
    writer.writerow(["text", "label"])
    for line in f_in:
        line = line.strip()
        if not line or line.lower().startswith("text"):
            continue
        # Split by the last space to separate text and label
        if line.endswith("positive"):
            text = line.replace("positive", "").strip().rstrip(",")
            label = "positive"
        elif line.endswith("negative"):
            text = line.replace("negative", "").strip().rstrip(",")
            label = "negative"
        elif line.endswith("neutral"):
            text = line.replace("neutral", "").strip().rstrip(",")
            label = "neutral"
        else:
            continue
        writer.writerow([text, label])

print(f"✅ Cleaned file saved as {out}")
