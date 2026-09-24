# YatraMitra + ML Forecast + AI Chatbot

## Features
- Odisha tourism website
- 12-month ML tourism forecasting with scikit-learn
- Interactive frontend with Leaflet map
- Dynamic crowd intensity estimates (dataset + current time + weekday factors) displayed on map markers
- Yatra Mitra AI chatbot connected through a Flask backend

## Project files
- `index.html` — website frontend
- `app.py` — Flask backend for forecasting and AI chat
- `requirements.txt` — Python dependencies
- `.env.example` — API key configuration template
- `sustainable_tourism_tracking_data.xlsx` — tourism dataset

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your API key
Copy `.env.example` and rename the copy to `.env`.

Then add your own key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash
```

Never put the API key inside `index.html`, and do not upload `.env` to GitHub.

### 3. Run the website
```bash
python app.py
```

Open:
`http://127.0.0.1:5000`

## API endpoints
- `GET /api/forecast?destination=...`
- `POST /api/chat`
- `GET /api/crowd-live` — dynamic crowd estimates for map markers

Example chat request:
```json
{
  "message": "Plan a sustainable 3-day trip in Odisha"
}
```

The frontend chatbot sends the user's message to `/api/chat`, Flask calls the AI API securely using the server-side key, and the response is returned to the chatbot.


## Render deployment
Build command:
```bash
pip install -r requirements.txt
```

Start command:
```bash
gunicorn app:app
```

Add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) in Render Environment Variables.

> Note: `/api/crowd-live` currently provides a dynamic AI/data-driven estimate, not an exact physical headcount. A real sensor, CCTV analytics, ticketing, or official live visitor feed can later replace the estimator while keeping the same frontend API.
