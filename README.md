# SHL Assessment Recommender

Conversational FastAPI agent that recommends SHL Individual Test Solutions through dialogue.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY
uvicorn app.main:app --reload
```

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → see schema below

## Request / Response

```json
POST /chat
{
  "messages": [
    {"role": "user", "content": "I need to hire a Java developer"},
    {"role": "assistant", "content": "What seniority level?"},
    {"role": "user", "content": "Mid-level, 4 years experience"}
  ]
}

Response:
{
  "reply": "For a mid-level Java developer, here are my recommendations...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Re-scrape Catalog

```bash
python script/scrape_shl.py
```

## Docker

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 --env-file .env shl-recommender
```
