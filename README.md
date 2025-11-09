# Parkinson's Voice Detector (Flask MVP)

## Summary
This Flask app predicts Parkinson's disease risk from voice recordings. It:
- Trains an SVM on the UCI `parkinsons.data` (classification).
- Uses a Parselmouth (Praat) based extractor to compute MDVP-style features from live audio so runtime features match the CSV feature names.
- Provides a browser UI for live microphone recording and upload.

## Setup
1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
