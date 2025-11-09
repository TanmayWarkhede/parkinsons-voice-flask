# app.py
import os
import traceback
import uuid
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from model_utils import load_model, load_feature_names, prepare_input_vector
from utils import save_bytes_to_tempfile

UPLOAD_DIR = "uploads"
ALLOWED_EXT = {'wav', 'mp3', 'ogg', 'm4a', 'flac'}

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024  # 15 MB

try:
    model = load_model()
    model_feature_names = load_feature_names()
    print("Model loaded. Feature count:", len(model_feature_names) if model_feature_names else "unknown")
except Exception as e:
    model = None
    model_feature_names = None
    print("Model not loaded:", e)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        temp_path = None
        # If form upload
        if 'audio_data' in request.files:
            f = request.files['audio_data']
            if f.filename == '':
                return jsonify({"error": "No file selected"}), 400
            if not allowed_file(f.filename):
                return jsonify({"error": "Unsupported file type"}), 400
            filename = secure_filename(f.filename)
            unique = f"{uuid.uuid4().hex}_{filename}"
            path = os.path.join(app.config['UPLOAD_FOLDER'], unique)
            f.save(path)
            temp_path = path
        else:
            # raw body bytes (we expect client sent WAV blob)
            raw = request.get_data()
            if not raw:
                return jsonify({"error": "No audio data received"}), 400
            tmp = save_bytes_to_tempfile(raw, suffix=".wav")
            temp_path = tmp
            path = tmp

        if model is None:
            try:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
            except:
                pass
            return jsonify({"error": "Model not loaded. Run python train.py first."}), 500

        # prepare input (extract features)
        try:
            X, matched = prepare_input_vector(path, model_feature_names)
        except Exception as e:
            # cleanup
            try:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
            except:
                pass
            return jsonify({"error": "Feature extraction failed", "detail": str(e)}), 500

        # predict
        try:
            if hasattr(model, "predict_proba"):
                proba = float(model.predict_proba(X)[:, 1][0])
            else:
                proba = float(model.decision_function(X)[0])
            pred = int(model.predict(X)[0])
        except Exception as e:
            traceback.print_exc()
            try:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
            except:
                pass
            return jsonify({"error": "Prediction failed", "detail": str(e)}), 500

        result = {
            "label": pred,
            "label_text": "High risk of Parkinson's" if pred == 1 else "Low risk / Healthy-like",
            "probability": round(proba, 4),
            "risk_score": round(proba * 100, 2),
            "matched_features_count": len(matched),
            "matched_features": matched
        }

        # cleanup temp file
        try:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        except:
            pass

        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/status")
def status():
    return jsonify({
        "model_loaded": model is not None,
        "model_feature_count": len(model_feature_names) if model_feature_names else None
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
