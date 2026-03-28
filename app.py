from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app, origins=["http://localhost:3000", "http://127.0.0.1:3000"])

# ---- LOAD MODELS ----
try:
    import tensorflow as tf
    image_model = tf.keras.models.load_model("saved_models/autism_1.h5")
    IMAGE_MODEL_LOADED = True
    print("✓ Image model loaded")
except Exception as e:
    IMAGE_MODEL_LOADED = False
    print(f"⚠ Image model not loaded: {e}")

try:
    artifact = joblib.load("saved_models/autism_xgboost_tabular_new.pkl")
    tabular_model = artifact["model"]
    label_encoders = artifact["label_encoders"]
    features = artifact["features"]
    TABULAR_MODEL_LOADED = True
    print("✓ Tabular model loaded")
except Exception as e:
    TABULAR_MODEL_LOADED = False
    print(f"⚠ Tabular model not loaded: {e}")


# ---- IMAGE PREPROCESSING ----
def preprocess_image(img):
    from skimage.transform import resize
    import cv2
    img = resize(img, (150, 150), anti_aliasing=True)
    if len(img.shape) == 3:
        img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    img = np.expand_dims(img, axis=-1)
    return img.reshape(1, 150, 150, 1)


# ---- HEALTH CHECK ----
@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "tabular_model": TABULAR_MODEL_LOADED,
        "image_model": IMAGE_MODEL_LOADED
    })


# ---- TABULAR PREDICT ----
@app.route("/api/predict/tabular", methods=["POST"])
def predict_tabular():
    if not TABULAR_MODEL_LOADED:
        return jsonify({"error": "Tabular model not loaded"}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        input_data = []
        for feature in features:
            val = data.get(feature)
            if val is None:
                return jsonify({"error": f"Missing feature: {feature}"}), 400

            if feature in label_encoders:
                val = label_encoders[feature].transform([str(val)])[0]
            else:
                val = float(val)
            input_data.append(val)

        X = np.array(input_data).reshape(1, -1)
        pred = tabular_model.predict(X)[0]

        # Get probability if available
        if hasattr(tabular_model, "predict_proba"):
            proba = tabular_model.predict_proba(X)[0]
            probability = float(proba[1])  # class 1 = autism risk
        else:
            probability = float(pred)

        return jsonify({
            "prediction": int(pred),
            "probability": probability,
            "confidence": 0.90
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---- IMAGE PREDICT ----
@app.route("/api/predict/image", methods=["POST"])
def predict_image():
    if not IMAGE_MODEL_LOADED:
        return jsonify({"error": "Image model not loaded"}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        from skimage.io import imread
        import io
        file = request.files["image"]
        img_bytes = file.read()
        img = imread(io.BytesIO(img_bytes))
        processed = preprocess_image(img)
        pred_proba = image_model.predict(processed)[0]
        pred = int(np.argmax(pred_proba))
        # class 0 = autism in original model
        probability = float(pred_proba[0]) if pred == 0 else 1.0 - float(pred_proba[0])

        return jsonify({
            "prediction": pred,
            "probability": float(pred_proba[0]),  # probability of autism (class 0)
            "confidence": float(np.max(pred_proba))
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---- COMBINED PREDICT ----
@app.route("/api/predict/combined", methods=["POST"])
def predict_combined():
    results = {}

    # Tabular
    if TABULAR_MODEL_LOADED and request.form.get("data"):
        import json
        try:
            data = json.loads(request.form.get("data"))
            input_data = []
            for feature in features:
                val = data.get(feature)
                if val is not None:
                    if feature in label_encoders:
                        val = label_encoders[feature].transform([str(val)])[0]
                    else:
                        val = float(val)
                    input_data.append(val)

            if len(input_data) == len(features):
                X = np.array(input_data).reshape(1, -1)
                pred = tabular_model.predict(X)[0]
                if hasattr(tabular_model, "predict_proba"):
                    proba = tabular_model.predict_proba(X)[0]
                    probability = float(proba[1])
                else:
                    probability = float(pred)
                results["tabular"] = {"prediction": int(pred), "probability": probability}
        except Exception as e:
            results["tabular_error"] = str(e)

    # Image
    if IMAGE_MODEL_LOADED and "image" in request.files:
        try:
            from skimage.io import imread
            import io
            file = request.files["image"]
            img = imread(io.BytesIO(file.read()))
            processed = preprocess_image(img)
            pred_proba = image_model.predict(processed)[0]
            pred = int(np.argmax(pred_proba))
            results["image"] = {"prediction": pred, "probability": float(pred_proba[0])}
        except Exception as e:
            results["image_error"] = str(e)

    # Combined probability
    probs = []
    if "tabular" in results:
        probs.append(results["tabular"]["probability"])
    if "image" in results:
        probs.append(results["image"]["probability"])

    if probs:
        combined_prob = sum(probs) / len(probs)
        results["combined"] = {"probability": combined_prob, "prediction": 1 if combined_prob >= 0.5 else 0}

    return jsonify(results)


# ---- LEGACY ROUTE (backward compat) ----
@app.route("/", methods=["GET"])
def index():
    return jsonify({"message": "AutiScan API v2.0 - Use React frontend at http://localhost:3000"})


# if __name__ == "__main__":
#     app.run(debug=True, port=5000)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
