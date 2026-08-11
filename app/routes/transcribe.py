from fastapi import UploadFile, File, APIRouter,Form
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import json

from app.services.predict_service import predict

load_dotenv()

router = APIRouter()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY not found. Make sure it's set in your .env file "
        "in the backend root directory."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

TRANSCRIBE_PROMPT = """Transcribe this audio exactly as spoken, then translate it to English.
The speaker may mix Sinhala and English (Singlish/code-mixed speech).

Rules for transcript:
- Write Sinhala words in Sinhala script (not romanized).
- Keep English words as English (don't translate them).
- Do not add punctuation, commentary, or explanations.

Rules for translation:
- Provide a natural English translation of the full utterance.
- Preserve named entities, numbers, and locations as accurately as possible.

Respond ONLY with a JSON object in this exact format, nothing else:
{"transcript": "...", "translation": "..."}"""


@router.post("/api/transcribe")
async def transcribe(
        file: UploadFile = File(...),
        model:str = Form(...),
):

    audio_bytes = await file.read()
    # v2 development  -- check the model type
    model_name = model.lower()
    print("The model is ",model_name) # debug line to see if we get input from the front


    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            TRANSCRIBE_PROMPT,
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm"),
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
        transcript = response.text.strip()
        translation = ""

    print("Transcript:", transcript)
    print("Translation:", translation)

    if translation:
        prediction = predict(translation)
    else:
        prediction = "Sorry, I did not understand. Please try again."


    return {"text": transcript, "translation": translation,"prediction":prediction}