# train.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from joblib import dump
import json

DATA_DIR = "data/parkinsons"
MODEL_OUT = "models/model.pkl"
FEATURE_NAMES_OUT = "models/feature_names.json"

def find_csv():
    if os.path.exists(DATA_DIR):
        for fname in os.listdir(DATA_DIR):
            if fname.lower().endswith(".data") or fname.lower().endswith(".csv"):
                return os.path.join(DATA_DIR, fname)
    return None

def load_dataset():
    path = find_csv()
    if path is None:
        raise FileNotFoundError("parkinsons dataset not found under data/parkinsons/. Place parkinsons.data there.")
    print("Loading dataset:", path)
    df = pd.read_csv(path)
    print("Columns:", list(df.columns))
    if 'status' not in df.columns:
        possible = [c for c in df.columns if 'status' in c.lower()]
        if possible:
            df = df.rename(columns={possible[0]: 'status'})
        else:
            raise ValueError("CSV doesn't contain 'status' label column.")
    X = df.drop(columns=['name', 'status'], errors='ignore')
    X = X.select_dtypes(include=[np.number])
    y = df['status'].astype(int)
    return X, y

def train_and_save():
    X, y = load_dataset()
    print("Training features shape:", X.shape)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', probability=True, C=1.0))
    ])

    print("Running 5-fold cross validation...")
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='accuracy')
    print("CV acc: {:.4f} ± {:.4f}".format(scores.mean(), scores.std()))

    print("Fitting on training set...")
    pipe.fit(X_train, y_train)
    test_acc = pipe.score(X_test, y_test)
    print("Test accuracy:", round(test_acc, 4))

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    dump(pipe, MODEL_OUT)
    print("Saved model to", MODEL_OUT)

    feature_names = list(X.columns)
    os.makedirs(os.path.dirname(FEATURE_NAMES_OUT), exist_ok=True)
    with open(FEATURE_NAMES_OUT, 'w') as f:
        json.dump(feature_names, f)
    print("Saved feature names to", FEATURE_NAMES_OUT)

if __name__ == "__main__":
    train_and_save()
