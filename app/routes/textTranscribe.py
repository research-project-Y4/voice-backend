from fastapi import APIRouter,Form
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel
import os
import json

from app.services.predict_service import predict

load_dotenv()

router = APIRouter()

class TextRequest(BaseModel):
    text: str
    model: str

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY not found. Make sure it's set in your .env file "
        "in the backend root directory."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

TEXT_TRANSCRIBE_PROMPT = """You will be given raw user-typed text. The text may be in Sinhala script, English, or code-mixed Singlish (Sinhala and English mixed together), and it may contain typos, missing words, or incomplete phrasing since it was typed quickly.

Rules for the transcript:
- Correct any typos and complete any missing or incomplete words so the sentence reads naturally, without changing the user's intended meaning.
- Keep the corrected text in the same code-mixed style as the input: Sinhala words in Sinhala script, English words kept as English.
- Do not add extra commentary, punctuation beyond what's needed for readability, or explanations.
- Do not invent new meaning or add information the user didn't imply — only fill in what's clearly missing (e.g. a dropped word needed for the sentence to make sense).

Rules for the translation:
- Provide a natural, complete English translation of the corrected transcript.
- Preserve named entities, numbers, and locations as accurately as possible.

Respond ONLY with a JSON object in this exact format, nothing else:
{"transcript": "...", "translation": "..."}"""


class TextInput(BaseModel):
    text: str


@router.post("/api/process-text")
async def process_text(
        payload:TextRequest,

):
    user_text = payload.text.strip()
    model = payload.model.lower()

    print("User input:", user_text)
    print("Model input:", model)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            TEXT_TRANSCRIBE_PROMPT,
            f"User input: {user_text}",
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )

    try:
        result = json.loads(response.text)
        transcript = result.get("transcript", "").strip()
        translation = result.get("translation", "").strip()
    except (json.JSONDecodeError, AttributeError):
        # fallback in case the model doesn't return valid JSON
        transcript = user_text
        translation = ""

    print("Transcript:", transcript)
    print("Translation:", translation)

    if translation:
        prediction = predict(translation)
    else:
        prediction = "Sorry, I did not understand. Please try again."

    return {
        "text": transcript,
        "translation": translation,
        "prediction": prediction,
    }