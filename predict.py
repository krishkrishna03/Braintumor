# predict.py
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import pickle

MODEL_PATH = "model.h5"
LABELS_PATH = "labels.pkl"
IMG_SIZE = (224, 224)

# load
model = load_model(MODEL_PATH)
with open(LABELS_PATH, "rb") as f:
    class_indices = pickle.load(f)

# invert dict: index -> class_name
idx_to_class = {v: k for k, v in class_indices.items()}

def prepare_image(image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, 0)
    return arr

def predict_image(image_path):
    x = prepare_image(image_path)
    preds = model.predict(x)[0]  # probabilities
    top_idx = int(preds.argmax())
    confidence = float(preds[top_idx])
    class_name = idx_to_class[top_idx]
    return {"class_name": class_name, "confidence": confidence, "all_probs": preds.tolist()}

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        print(predict_image(sys.argv[1]))
