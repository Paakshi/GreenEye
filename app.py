import os
from dotenv import load_dotenv

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import requests
load_dotenv()

# ================= INIT =================
app = Flask(__name__)
CORS(app)

# ================= LOAD MODELS =================
potato_model = tf.keras.models.load_model("model/model1.h5", compile=False)
rice_model = tf.keras.models.load_model("model/rice_model.keras", compile=False)
cotton_model = tf.keras.models.load_model("model/cotton_model.keras", compile=False)

# ================= API KEYS =================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")


# ================= CLASS NAMES =================
POTATO_CLASSES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

RICE_CLASSES = [
    "Bacterial_Leaf_Blight",
    "Brown_Spot",
    "Healthy",
    "Leaf_Blast",
    "Leaf_Scald",
    "Narrow_Brown_Spot"
]

COTTON_CLASSES = [
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

# ================= REMEDIES =================
REMEDIES = {
    'Potato___Early_blight': {
        "en": "Spray fungicides containing chlorothalonil.",
        "hi": "क्लोरोथालोनिल का छिड़काव करें।"
    },
    'Potato___Late_blight': {
        "en": "Use mancozeb or metalaxyl.",
        "hi": "मैनकोज़ेब या मेटालेक्सिल का उपयोग करें।"
    },
    'Potato___healthy': {
        "en": "Crop is healthy.",
        "hi": "फसल स्वस्थ है।"
    }
}

# ================= WEATHER =================
def get_weather_by_coords(lat, lon):
    try:
        url = "https://api.tomorrow.io/v4/weather/realtime"
        params = {
            "location": f"{lat},{lon}",
            "apikey": WEATHER_API_KEY,
            "units": "metric"
        }
        res = requests.get(url, params=params).json()
        values = res["data"]["values"]

        return {
            "temp": values["temperature"],
            "humidity": values["humidity"],
            "condition": values["weatherCode"]
        }
    except:
        return None


def generate_weather_crop_advice(temp, humidity, condition, disease=None):
    advice = []
    risk_level = "low"

    if humidity > 80:
        advice.append("⚠️ High humidity → fungal risk")
        risk_level = "high"
    elif humidity > 65:
        advice.append("🌫 Moderate humidity → monitor crops")
        risk_level = "medium"

    if temp < 15:
        advice.append("❄️ Cold → blight risk")
    elif temp > 30:
        advice.append("☀️ Hot → irrigation needed")

    if disease:
        advice.append(f"Detected: {disease}")

    return {
        "advice": " ".join(advice),
        "risk_level": risk_level,
        "condition_text": str(condition)
    }

# ================= LEAF CHECK =================
def is_leaf_image(img):
    arr = np.array(img)
    if arr.ndim != 3:
        return False
    R, G, B = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    green = (G > 80) & (G > R+10) & (G > B+10)
    return np.mean(green) > 0.02

# ================= PREPROCESS =================
def preprocess(img, model):
    size = model.input_shape[1:3]
    img = img.resize(size)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

# ================= HOME =================
@app.route("/")
def home():
    return render_template(
          "index.html",
          firebase_api_key=os.getenv("FIREBASE_API_KEY", ""),
          firebase_auth_domain=os.getenv("FIREBASE_AUTH_DOMAIN", ""),
          firebase_project_id=os.getenv("FIREBASE_PROJECT_ID", ""),
          firebase_storage_bucket=os.getenv("FIREBASE_STORAGE_BUCKET", ""),
          firebase_messaging_sender_id=os.getenv(
              "FIREBASE_MESSAGING_SENDER_ID", ""
          ),
          firebase_app_id=os.getenv("FIREBASE_APP_ID", ""),
          firebase_measurement_id=os.getenv("FIREBASE_MEASUREMENT_ID", ""),
      )

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    crop = request.form.get("crop")

    if not crop:
        return jsonify({"error": "Crop not selected"}), 400

    try:
        file = request.files["image"]
        img = Image.open(io.BytesIO(file.read())).convert("RGB")

        if not is_leaf_image(img):
            return jsonify({
                "class": "Not a leaf",
                "confidence": None,
                "remedy_en": "Upload proper leaf image",
                "remedy_hi": "सही पत्ते की छवि अपलोड करें"
            })

        # ===== SELECT MODEL =====
        if crop == "potato":
            model = potato_model
            classes = POTATO_CLASSES
        elif crop == "tomato":
            model = potato_model
            classes = POTATO_CLASSES
        elif crop == "bell_pepper":
            model = potato_model
            classes = POTATO_CLASSES
        elif crop == "rice":
            model = rice_model
            classes = RICE_CLASSES
        elif crop == "cotton":
            model = cotton_model
            classes = COTTON_CLASSES
        else:
            return jsonify({"error": "Invalid crop"}), 400

        img_array = preprocess(img, model)

        predictions = model.predict(img_array)
        predicted_class = classes[np.argmax(predictions[0])]
        confidence = float(np.max(predictions[0]))

        # ===== CLEAN CLASS NAME (ONLY FOR POTATO) =====
        if crop == "potato":
            if "___" in predicted_class:
                display_class = predicted_class.split("___")[1].replace("_", " ")
            else:
                display_class = predicted_class
        else:
            display_class = predicted_class

        # Optional: Capitalize nicely
        display_class = display_class.title()

        remedies = REMEDIES.get(
            predicted_class,
            {"en": "No remedy", "hi": "कोई उपाय नहीं"}
        )

        return jsonify({
            "class": display_class,
            "confidence": round(confidence, 4),
            "remedy_en": remedies["en"],
            "remedy_hi": remedies["hi"]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
# ================= WEATHER ROUTE =================
@app.route("/weather")
def weather():
    lat = request.args.get("lat")
    lon = request.args.get("lon")
    disease = request.args.get("disease")

    data = get_weather_by_coords(lat, lon)

    if data:
        adv = generate_weather_crop_advice(
            data["temp"], data["humidity"], data["condition"], disease
        )
        return jsonify({**data, **adv})
    else:
        return jsonify({"error": "Weather failed"})

# ================= GEMINI AI =================
def generate_ai_answer(user_message, disease=None, weather=None):
    try:
        prompt = f"""
        You are an agriculture expert.

        Disease: {disease}
        Weather: {weather}

        Question: {user_message}
        """

        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

        res = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": GEMINI_API_KEY
            },
            json={
                "contents": [{"parts": [{"text": prompt}]}]
            }
        )

        data = res.json()

        return data["candidates"][0]["content"]["parts"][0]["text"]

    except:
        return "AI not available right now."

# ================= AI CHAT =================
@app.route("/ai-chat", methods=["POST"])
def ai_chat():
    data = request.get_json()
    msg = data.get("message", "")
    disease = data.get("disease")
    weather = data.get("weather")

    reply = generate_ai_answer(msg, disease, weather)

    return jsonify({"reply": reply})

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)