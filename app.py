from flask import Flask, jsonify, request, send_from_directory
from google import genai
from dotenv import load_dotenv
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "sustainable_tourism_tracking_data.xlsx"

# Load local environment variables (keeps the API key out of frontend code)
load_dotenv(BASE_DIR / ".env")

AI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
AI_SYSTEM_PROMPT = """
You are Yatra Mitra AI, a friendly and knowledgeable travel assistant for Odisha, India.

Your job is to help visitors with:
- Odisha destinations, temples, beaches, wildlife and nature
- Trip planning and itineraries
- Local culture, crafts and food
- Sustainable and responsible tourism
- Lower-crowd and lower-impact travel choices
- Suggestions that support local communities and livelihoods

Guidelines:
- Be concise, practical and friendly.
- Prefer sustainable, respectful travel recommendations.
- Do not pretend to have live crowd, weather, transport or booking data unless the user explicitly provides it.
- If a question requires current official information, advise the user to verify it with an official source.
- When useful, suggest alternatives to overcrowded destinations.
"""

app = Flask(__name__)

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.route("/api/forecast")
def forecast():
    if not DATA_FILE.exists():
        return jsonify({
            "error": "tourism_simplified_data.csv not found. Put your dataset in the same folder as app.py."
        }), 500

    destination = request.args.get("destination", "Chandaka Nature Sanctuary")
    df = pd.read_excel(DATA_FILE)
    print(df.columns.tolist())
    required = {"Date", "Destination Zone", "Visitor Count", "Local Purchase Share (%)"}
    missing = required - set(df.columns)
    if missing:
        return jsonify({"error": f"Dataset missing columns: {', '.join(sorted(missing))}"}), 400

    df["Date"] = pd.to_datetime(df["Date"])
    place = df[df["Destination Zone"] == destination].sort_values("Date").copy()

    if len(place) < 2:
        return jsonify({"error": f"Not enough data for {destination}"}), 400

    y = place["Visitor Count"].to_numpy()
    share = place["Local Purchase Share (%)"].to_numpy()
    time_idx = np.arange(len(y))
    X_time = time_idx.reshape(-1, 1)

    # Step 1: predict future Local Purchase Share
    share_model = LinearRegression().fit(X_time, share)
    future_time = np.arange(len(y), len(y) + 12).reshape(-1, 1)
    predicted_share = np.clip(share_model.predict(future_time), 0, 100)

    # Step 2: predict future Visitor Count from time + predicted share
    X_visitor = np.column_stack((time_idx, share))
    visitor_model = LinearRegression().fit(X_visitor, y)
    X_future = np.column_stack((future_time.flatten(), predicted_share))
    predicted_visitors = np.maximum(visitor_model.predict(X_future), 0).astype(int)

    start = place["Date"].max() + pd.offsets.MonthEnd(1)
    dates = pd.date_range(start=start, periods=12, freq="ME")

    results = [{
        "month": date.strftime("%Y-%m"),
        "predicted_share": round(float(share_value), 2),
        "predicted_visitors": int(visitor_value)
    } for date, share_value, visitor_value in zip(dates, predicted_share, predicted_visitors)]

    return jsonify({
        "destination": destination,
        "training_rows": int(len(place)),
        "forecast": results
    })


# Map destinations grouped by the dataset zones. This endpoint returns a
# continuously refreshed crowd *estimate* (not an exact physical headcount).
CROWD_ZONE_MAP = {
    "Old Town Heritage Zone": ["Bhubaneswar", "Lingaraj Temple", "Bindu Sagar", "Dhauli", "Udayagiri & Khandagiri", "Nandankanan"],
    "Chilika Eco-Lagoon Reserve": ["Chilika Lake", "Puri", "Jagannath Temple", "Konark", "Chandrabhaga Beach", "Raghurajpur", "Pipili", "Bhitarkanika", "Chandipur Beach"],
    "Chandaka Nature Sanctuary": ["Chandaka", "Kuldiha Wildlife Sanctuary", "Similipal National Park", "Barehipani Waterfall", "Joranda Waterfall", "Deomali", "Duduma Waterfall", "Gupteswar Temple"],
}

# Demo calibration for destinations that do not have destination-specific live
# headcount data in the workbook. These are intensity baselines, not headcounts.
PLACE_CROWD_BASELINE = {
    "Nandankanan": 38, "Chandaka": 28, "Kuldiha Wildlife Sanctuary": 22,
    "Similipal National Park": 30, "Barehipani Waterfall": 24,
    "Joranda Waterfall": 20, "Deomali": 25, "Duduma Waterfall": 24,
    "Gupteswar Temple": 32, "Bhubaneswar": 55, "Lingaraj Temple": 62,
    "Bindu Sagar": 38, "Dhauli": 32, "Udayagiri & Khandagiri": 48,
    "Chilika Lake": 48, "Puri": 68, "Jagannath Temple": 72,
    "Konark": 58, "Chandrabhaga Beach": 42, "Raghurajpur": 28,
    "Pipili": 30, "Bhitarkanika": 32, "Chandipur Beach": 40,
}

def _crowd_level(score):
    if score >= 80:
        return "Very High", "🔴"
    if score >= 60:
        return "High", "🟠"
    if score >= 35:
        return "Moderate", "🟡"
    return "Low", "🟢"


@app.route("/api/crowd-live")
def crowd_live():
    """Return dynamic crowd estimates for map markers.

    This is a dynamic ESTIMATE, not an exact live headcount. The workbook's
    historical visitor counts provide the data baseline; destination-specific
    demo calibration plus local time/weekend effects make the map responsive.
    """
    if not DATA_FILE.exists():
        return jsonify({"error": "Tourism dataset not found."}), 500

    df = pd.read_excel(DATA_FILE)
    required = {"Destination Zone", "Visitor Count"}
    missing = required - set(df.columns)
    if missing:
        return jsonify({"error": f"Dataset missing columns: {', '.join(sorted(missing))}"}), 400

    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    hour = now.hour

    # Places are generally closed/very quiet overnight. This avoids showing
    # tourist attractions as "High" at midnight simply because their zone has
    # a high historical average.
    if 7 <= hour <= 10:
        time_factor = 12
    elif 11 <= hour <= 15:
        time_factor = 20
    elif 16 <= hour <= 18:
        time_factor = 12
    elif 19 <= hour <= 21:
        time_factor = 3
    else:
        time_factor = -25

    weekend_factor = 8 if now.weekday() >= 5 else 0

    locations = []
    for zone, names in CROWD_ZONE_MAP.items():
        zone_rows = df[df["Destination Zone"] == zone]
        zone_mean = float(zone_rows["Visitor Count"].mean()) if not zone_rows.empty else 0

        for name in names:
            # Use calibrated destination intensity when available. Otherwise
            # fall back to a conservative zone-derived value.
            base = PLACE_CROWD_BASELINE.get(name)
            if base is None:
                base = 30 if zone_mean == 0 else 30 + min(30, zone_mean / 100)

            # Small deterministic variation prevents every place in a zone
            # from having exactly the same score, without pretending it is a
            # measured headcount.
            variation = (sum(ord(c) for c in name) % 7) - 3
            score = int(max(5, min(98, round(base + time_factor + weekend_factor + variation))))
            level, emoji = _crowd_level(score)

            locations.append({
                "name": name,
                "crowd_score": score,
                "crowd_level": level,
                "crowd": f"{emoji} {level}",
                "source": "Dynamic estimate using historical visitor data + time/weekend factors",
                "verification_status": "Estimate — not a live physical headcount",
            })

    return jsonify({
        "updated_at": now.isoformat(),
        "updated_display": now.strftime("%I:%M %p IST"),
        "refresh_seconds": 60,
        "data_type": "dynamic_estimate",
        "locations": locations,
    })


def _forecast_predictions(place):
    """Train the same two-stage forecasting model used by /api/forecast."""
    y = place["Visitor Count"].to_numpy(dtype=float)
    share = place["Local Purchase Share (%)"].to_numpy(dtype=float)
    time_idx = np.arange(len(y))
    X_time = time_idx.reshape(-1, 1)

    share_model = LinearRegression().fit(X_time, share)
    predicted_share = np.clip(share_model.predict(X_time), 0, 100)

    X_visitor = np.column_stack((time_idx, share))
    visitor_model = LinearRegression().fit(X_visitor, y)
    predicted_visitors = np.maximum(
        visitor_model.predict(np.column_stack((time_idx, predicted_share))), 0
    )
    return predicted_visitors


@app.route("/api/model-metrics")
def model_metrics():
    """Evaluate the visitor forecasting model using a chronological holdout.

    The final 20% of each destination's rows are held out as test data, so
    future rows are not allowed to leak into training.
    """
    if not DATA_FILE.exists():
        return jsonify({"error": "Tourism dataset not found."}), 500

    df = pd.read_excel(DATA_FILE)
    required = {"Date", "Destination Zone", "Visitor Count", "Local Purchase Share (%)"}
    missing = required - set(df.columns)
    if missing:
        return jsonify({"error": f"Dataset missing columns: {', '.join(sorted(missing))}"}), 400

    df["Date"] = pd.to_datetime(df["Date"])
    output = {}

    for destination, place in df.groupby("Destination Zone"):
        place = place.sort_values("Date").reset_index(drop=True)
        n = len(place)
        test_n = max(1, int(np.ceil(n * 0.20)))
        train = place.iloc[:-test_n].copy()
        test = place.iloc[-test_n:].copy()

        if len(train) < 3:
            continue

        # Fit only on the training period.
        y_train = train["Visitor Count"].to_numpy(dtype=float)
        share_train = train["Local Purchase Share (%)"].to_numpy(dtype=float)
        train_idx = np.arange(len(train))
        test_idx = np.arange(len(train), len(place))

        share_model = LinearRegression().fit(train_idx.reshape(-1, 1), share_train)
        share_test_pred = np.clip(share_model.predict(test_idx.reshape(-1, 1)), 0, 100)

        visitor_model = LinearRegression().fit(
            np.column_stack((train_idx, share_train)), y_train
        )
        visitor_pred = np.maximum(
            visitor_model.predict(np.column_stack((test_idx, share_test_pred))), 0
        )
        actual = test["Visitor Count"].to_numpy(dtype=float)

        errors = visitor_pred - actual
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        nonzero = actual != 0
        mape = float(np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100) if np.any(nonzero) else None
        ss_res = float(np.sum(errors ** 2))
        ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None

        output[destination] = {
            "train_rows": len(train),
            "test_rows": len(test),
            "mae_visitors": round(mae, 2),
            "rmse_visitors": round(rmse, 2),
            "mape_percent": round(mape, 2) if mape is not None else None,
            "r2": round(r2, 4) if r2 is not None else None,
        }

    return jsonify({
        "evaluation": "Chronological 80/20 holdout",
        "metric_note": "This is regression forecasting; there is no classification accuracy percentage.",
        "results": output,
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    """Connect the Yatra Mitra frontend chatbot to the AI backend."""
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Please enter a message."}), 400

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return jsonify({
            "error": "AI backend is not configured. Add GEMINI_API_KEY to the .env file."
        }), 503

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=AI_MODEL,
            contents=f"{AI_SYSTEM_PROMPT}\n\nUser: {message}"
        )

        reply = (response.text or "").strip()
        if not reply:
            reply= "Sorry, I could not generate a response."
        print("AI Reply:", reply)

        return jsonify({"reply": reply}),200

    except Exception as e:
        print(f"AI chat error: {e}")
        return jsonify({
            "error": "The AI service is temporarily unavailable. Please try again."
        }), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
