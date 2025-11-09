# model_utils.py
import os
import joblib
import numpy as np
import json
import warnings
from feature_extraction import extract_from_file

MODEL_PATH = "models/model.pkl"
FEATURE_NAMES_PATH = "models/feature_names.json"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run `python train.py` first.")
    return joblib.load(MODEL_PATH)

def save_feature_names(names):
    os.makedirs(os.path.dirname(FEATURE_NAMES_PATH), exist_ok=True)
    with open(FEATURE_NAMES_PATH, 'w') as f:
        json.dump(names, f)

def load_feature_names():
    if not os.path.exists(FEATURE_NAMES_PATH):
        return None
    with open(FEATURE_NAMES_PATH, 'r') as f:
        return json.load(f)

def prepare_input_vector(audio_path, model_feature_names=None):
    """
    Extract features from audio and map to model_feature_names.
    Returns:
      X (np.ndarray) shape (1, n_features)
      matched (list) features that matched
    """
    try:
        vec, keys = extract_from_file(audio_path)
    except Exception as e:
        # raise a clearer error for app.py to return
        raise RuntimeError(f"Feature extraction failed: {e}")

    extractor_dict = dict(zip(keys, vec.tolist()))

    if model_feature_names is None:
        return np.array([vec]), keys

    X = np.zeros(len(model_feature_names), dtype=np.float64)
    matched = []
    for i, name in enumerate(model_feature_names):
        if name in extractor_dict:
            X[i] = extractor_dict[name]
            matched.append(name)
        else:
            X[i] = 0.0

    match_ratio = len(matched) / max(1, len(model_feature_names))
    if match_ratio < 0.25:
        warnings.warn(
            f"Only {len(matched)}/{len(model_feature_names)} model features were found in extractor output "
            f"({match_ratio:.2%}). Prediction may be unreliable. Run inspect_features.py for details."
        )
    return X.reshape(1, -1), matched
