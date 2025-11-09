# inspect_features.py
import os
import json
import pandas as pd
from feature_extraction import extract_from_file

CSV_DIR = "data/parkinsons"

def find_csv():
    if os.path.exists(CSV_DIR):
        for fname in os.listdir(CSV_DIR):
            if fname.lower().endswith(".data") or fname.lower().endswith(".csv"):
                return os.path.join(CSV_DIR, fname)
    return None

def main(sample_audio=None):
    csv = find_csv()
    if csv is None:
        print("CSV not found under data/parkinsons/. Place parkinsons.data there.")
        return
    print("Using CSV:", csv)
    df = pd.read_csv(csv)
    csv_cols = [c for c in df.columns if c not in ('name', 'status')]
    print(f"CSV columns ({len(csv_cols)}):")
    print(csv_cols)

    # produce extractor keys by running on sample audio or silence
    if sample_audio:
        vec, keys = extract_from_file(sample_audio)
    else:
        import soundfile as sf
        import numpy as np
        tmp = "temp_probe.wav"
        sf.write(tmp, np.zeros(22050), 22050)
        vec, keys = extract_from_file(tmp)
        os.remove(tmp)

    matched = [k for k in keys if k in csv_cols]
    unmatched_extractor = [k for k in keys if k not in csv_cols]
    unmatched_csv = [c for c in csv_cols if c not in keys]

    report = {
        "csv_columns": csv_cols,
        "extractor_keys": keys,
        "matched": matched,
        "unmatched_extractor": unmatched_extractor,
        "unmatched_csv": unmatched_csv
    }
    os.makedirs("models", exist_ok=True)
    with open("models/feature_match_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved models/feature_match_report.json")
    print("Matched:", len(matched), "out of", len(csv_cols))

if __name__ == "__main__":
    main()
