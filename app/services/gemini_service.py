import json
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from app.core.logger import logger
load_dotenv()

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

TRANSLATE_PROMPT = """Translate this text to English.
The text may mix Sinhala and English (Singlish/code-mixed writing), and Sinhala
may appear either in Sinhala script or romanized.

Rules:
- Provide a natural English translation of the full text.
- Preserve named entities, numbers, and locations as accurately as possible.
- Do not add commentary or explanations.

Respond ONLY with a JSON object in this exact format, nothing else:
{"translation": "..."}"""

VISION_PROMPT_TEMPLATE = """You are triaging a photo submitted alongside a home/vehicle/appliance
service request. Describe what the photo shows in plain English, in enough
detail for a dispatcher to understand the situation and who should be sent
(e.g. what object/appliance/vehicle is involved, and what looks wrong with it).

Then pick the single closest-matching service category strictly from this list:
{labels}
If nothing on the list plausibly fits, use "unknown".
{caption_context}
Respond ONLY with a JSON object in this exact format, nothing else:
{{"description": "...", "suggested_service_type": "..."}}"""


def _generate_json(contents: list) -> tuple[dict, str]:
    """Runs a Gemini generate_content call expecting strict JSON back.
    Returns (parsed_dict, raw_text) — parsed_dict is {} on parse failure so
    callers can fall back to raw_text or their own defaults."""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw = (response.text or "").strip()
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("expected a JSON object")
    except (json.JSONDecodeError, ValueError):
        logger.warning(f"Gemini response was not valid JSON: {raw!r}")
        parsed = {}
    return parsed, raw


def transcribe_audio(audio_bytes: bytes) -> tuple[str, str]:
    """Blocking call — this is why it's dispatched to a background task
    rather than awaited inline on the request. Returns (transcript, translation)."""
    parsed, raw = _generate_json([
        TRANSCRIBE_PROMPT,
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm"),
    ])
    transcript = parsed.get("transcript", "").strip() if parsed else raw
    translation = parsed.get("translation", "").strip() if parsed else ""

    logger.info(f"transcript: {transcript}")
    logger.info(f"translation: {translation}")

    return transcript, translation


def translate_text(text: str) -> tuple[str, str]:
    """Blocking call, dispatched from a background task like transcribe_audio.
    Returns (original_text, translation) so call sites can destructure both
    the same way regardless of whether the input came from audio or typed text."""
    parsed, raw = _generate_json([TRANSLATE_PROMPT, text])
    translation = parsed.get("translation", "").strip() if parsed else ""

    logger.info(f"translation: {translation}")

    return text, translation


def analyze_image(image_bytes: bytes, mime_type: str, service_type_labels: list[str],
                   caption: str = "") -> dict:
    """Blocking call, dispatched from a background task. Returns
    {"description": str, "suggested_service_type": str | None} — the
    description feeds the existing text classifier, and the suggested
    service type is used as an independent cross-check against it."""
    caption_context = (
        f'\nThe user captioned this photo: "{caption}"\n' if caption.strip() else ""
    )
    prompt = VISION_PROMPT_TEMPLATE.format(
        labels=", ".join(service_type_labels),
        caption_context=caption_context,
    )
    parsed, raw = _generate_json([
        prompt,
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
    ])
    description = parsed.get("description", "").strip() if parsed else raw
    suggested_service_type = parsed.get("suggested_service_type", "").strip() if parsed else ""

    if suggested_service_type not in service_type_labels:
        if suggested_service_type and suggested_service_type != "unknown":
            logger.warning(
                f"Gemini suggested an out-of-vocabulary service type: {suggested_service_type!r}"
            )
        suggested_service_type = None

    logger.info(f"image description: {description}")
    logger.info(f"suggested_service_type: {suggested_service_type}")

    return {"description": description, "suggested_service_type": suggested_service_type}
