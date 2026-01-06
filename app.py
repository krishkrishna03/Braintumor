# app.py
import os
import io
import pickle
from flask import Flask, request, jsonify, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np

UPLOAD_FOLDER = "uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg"}
MODEL_PATH = "model.h5"
LABELS_PATH = "labels.pkl"
IMG_SIZE = (224, 224)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and labels once at startup
model = load_model(MODEL_PATH)
with open(LABELS_PATH, "rb") as f:
    class_indices = pickle.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def preprocess_image_from_file(file_stream):
    # file_stream is a FileStorage stream
    img = load_img(io.BytesIO(file_stream.read()), target_size=IMG_SIZE)
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, 0)
    return arr

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "no file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "no selected file"}), 400
    if file and allowed_file(file.filename):
        # For safety, don't save if not needed. But we can optionally save.
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.seek(0)
        file.save(save_path)  # optional
        file.seek(0)
        x = preprocess_image_from_file(file)
        preds = model.predict(x)[0]
        top_idx = int(preds.argmax())
        class_name = idx_to_class[top_idx]
        confidence = float(preds[top_idx])
        return jsonify({
            "predicted_class": class_name,
            "confidence": confidence,
            "all_probs": {idx_to_class[i]: float(p) for i, p in enumerate(preds)}
        })
    else:
        return jsonify({"error": "invalid file type"}), 400

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
