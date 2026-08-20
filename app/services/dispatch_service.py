"""
Shared classification orchestration for text/audio/image messages.

Centralizes what used to be duplicated between process_text_message and
process_audio_message in routers/chats.py: building the case context,
running the classifier, deciding whether the result is confident enough to
commit to, and constructing the assistant's reply message.
"""
import asyncio
import json

from sqlalchemy.orm import Session

from app.config import CONFIDENCE_THRESHOLD, MAX_CLARIFICATION_ROUNDS
from app.connection_manager import manager
from app.models import Message, MessageSender, MessageType, MessageStatus
from app.services.predict_service import predict
from app.core.logger import logger

FALLBACK_REPLY_EN = "Got it — here's what I found for your request."
FALLBACK_REPLY_SI = "හරි — ඔබේ ඉල්ලීම සඳහා මට හම්බ වූ දේ මෙන්න."


def broadcast_sync(chat_id: str, payload: dict):
    """Broadcast from a *sync* context (background tasks run in a threadpool
    with no running event loop), so we spin up a short-lived one."""
    asyncio.run(manager.broadcast(chat_id, payload))


def build_case_context(chat_id: str, db: Session) -> str:
    """Concatenates every user message's best-available text for this chat
    (translated audio, typed text, image description) into one narrative —
    a chat is one dispatch case, so a follow-up answer should be classified
    together with everything said earlier in it, not in isolation."""
    messages = (
        db.query(Message)
        .filter(Message.chat_id == chat_id, Message.sender == MessageSender.user)
        .order_by(Message.created_at)
        .all()
    )
    parts = [m.translation or m.content for m in messages if (m.translation or m.content)]
    return "\n".join(parts)


def _count_clarification_rounds(chat_id: str, db: Session) -> int:
    assistant_messages = (
        db.query(Message)
        .filter(Message.chat_id == chat_id, Message.sender == MessageSender.assistant)
        .all()
    )
    rounds = 0
    for m in assistant_messages:
        if not m.classification:
            continue
        try:
            if json.loads(m.classification).get("needs_clarification"):
                rounds += 1
        except json.JSONDecodeError:
            continue
    return rounds


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _lowercase_first(text: str) -> str:
    """Lowercases the first letter for mid-sentence splicing, but leaves the
    standalone pronoun "I" alone — always capitalized in English regardless
    of sentence position."""
    if text.split(" ", 1)[0] == "I":
        return text
    return text[:1].lower() + text[1:]


def _latest_user_message_type(chat_id: str, db: Session) -> str | None:
    latest = (
        db.query(Message)
        .filter(Message.chat_id == chat_id, Message.sender == MessageSender.user)
        .order_by(Message.created_at.desc())
        .first()
    )
    return latest.type.value if latest else None


# Two phrasings per failing check — round 0 uses the plain version, any
# later round uses the second so consecutive turns can never repeat
# verbatim (a byte-identical follow-up question reads as a broken bot).
_QUESTION_TEMPLATES = {
    "service": [
        "Could you tell me a bit more about what kind of service you need?",
        "I still need a bit more to go on — what exactly needs fixing or attention here?",
    ],
    "urgency": [
        "How urgent is this — does it need help right away, or can it wait?",
        "One more check — is this urgent right now, or can it wait a bit?",
    ],
    "intent": [
        "Just to confirm — are you requesting a service, reporting an issue, or is this an emergency?",
        "Sorry, still not fully sure — is this a service request, an issue report, or an emergency?",
    ],
}

# Sinhala counterparts of _QUESTION_TEMPLATES, same keys/tiers — kept as a
# separate parallel dict (rather than tuples) so each language stays easy to
# scan/edit on its own.
_QUESTION_TEMPLATES_SI = {
    "service": [
        "ඔබට අවශ්‍ය සේවාව මොනවාද කියලා තව ටිකක් විස්තර කරන්න පුළුවන්ද?",
        "තවමත් මට හරියටම තේරෙන්නේ නැහැ — හරියටම මොකක්ද අලුත්වැඩියා කරන්න ඕන හෝ බලන්න ඕන දේ?",
    ],
    "urgency": [
        "මේක කොච්චර හදිසිද — දැන්ම උදව් ඕනද, නැත්නම් පොඩ්ඩක් ඉන්න පුළුවන්ද?",
        "තව එක දෙයක් අහන්නම් — මේක දැන් හදිසියිද, නැත්නම් ටිකක් ඉන්න පුළුවන්ද?",
    ],
    "intent": [
        "තහවුරු කරගන්න විතරයි — ඔබ සේවාවක් ඉල්ලනවාද, ගැටලුවක් වාර්තා කරනවාද, නැත්නම් මේක හදිසි අවස්ථාවක්ද?",
        "සමාවෙන්න, තවමත් මට හරියටම විශ්වාස නැහැ — මේක සේවා ඉල්ලීමක්ද, ගැටලු වාර්තාවක්ද, නැත්නම් හදිසි අවස්ථාවක්ද?",
    ],
}

# Sinhala labels for the closed service_type vocabulary the classifier was
# trained on (app/training/dataset_with_index.csv). Falls back to the raw
# English label for anything not listed here, so a future/unknown label
# degrades gracefully instead of raising.
_SERVICE_TYPE_SI = {
    "air_condition_technician": "ඒසී තාක්ෂණිකයා",
    "ambulance_service": "ගිලන්රථ සේවාව",
    "appliance_repair_service": "උපකරණ අලුත්වැඩියා සේවාව",
    "battery_jump_start_service": "බැටරි ජම්ප් ස්ටාර්ට් සේවාව",
    "car_care": "කාර් රැකවරණය",
    "carpenter": "වඩුකාරයා",
    "cctv_installer": "CCTV සවි කරන්නා",
    "cleaning_service": "පිරිසිදු කිරීමේ සේවාව",
    "computer_repair_service": "පරිගණක අලුත්වැඩියා සේවාව",
    "electrician": "විදුලි කාර්මිකයා",
    "gardner": "උයන්පල්ලා",
    "hospital_service": "රෝහල් සේවාව",
    "laptop_repair": "ලැප්ටොප් අලුත්වැඩියාව",
    "locksmith": "යතුරු පණ්ඩිතයා",
    "mason": "ගොඩනැගිලි කාර්මිකයා",
    "mechanic": "මිස්ත්‍රි",
    "mobile_phone_repair": "ජංගම දුරකථන අලුත්වැඩියාව",
    "movers": "ගෙදර මාරු කිරීමේ සේවාව",
    "network_operator": "ජාල ක්‍රියාකරු",
    "nursing_assistance": "හෙදියා සහාය",
    "painter": "සායම්කරු",
    "pest_controller": "පළිබෝධ පාලකයා",
    "plumber": "නළ කාර්මිකයා",
    "request_service": "සේවා ඉල්ලීම",
    "solar_technician": "සූර්ය බල තාක්ෂණිකයා",
    "tv_repair": "රූපවාහිනී අලුත්වැඩියාව",
    "water_pump_repair_service": "ජල පොම්ප අලුත්වැඩියා සේවාව",
}


def _service_type_si(label: str) -> str:
    return _SERVICE_TYPE_SI.get(label, label.replace("_", " "))


_MISMATCH_TEMPLATES_EN = [
    "Just to double check — the photo looks like it might be about {article} "
    "{vision_label}, but your message points to {service_type}. Which one is it?",
    "I want to get this right — is it really {service_type}, or is it more about "
    "{article} {vision_label} like the photo suggests?",
]

_MISMATCH_TEMPLATES_SI = [
    "දෙපාරක් හරිද බලමු — ෆොටෝවෙන් පේන්නේ {vision_label} වගේ, නමුත් ඔබේ පණිවිඩයෙන් "
    "පේන්නේ {service_type} කියලා. හරියටම මොකක්ද?",
    "මට හරියටම තේරුම් ගන්න ඕන — මේක ඇත්තටම {service_type} ද, නැත්නම් ෆොටෝවෙන් "
    "පේන විදිහට {vision_label} එකක්ද?",
]


def _build_clarifying_question(prediction: dict, mismatch: bool,
                                vision_suggested_service_type: str | None,
                                round_index: int, latest_is_image: bool) -> tuple[str, str]:
    """Returns (question_en, question_si) — the same question phrased in
    both languages, since Sinhala-only speakers otherwise can't read a
    clarifying follow-up written purely in English."""
    tier = min(round_index, 1)  # only two phrasings exist per check, cap the index

    if mismatch:
        # Mismatch only fires right after a photo was analyzed, so it
        # already references "the photo" directly — no separate ack needed.
        vision_label_en = vision_suggested_service_type.replace("_", " ")
        vision_label_si = _service_type_si(vision_suggested_service_type)
        service_type_en = prediction["service_type"].replace("_", " ")
        service_type_si = _service_type_si(prediction["service_type"])
        question_en = _MISMATCH_TEMPLATES_EN[tier].format(
            article=_article(vision_label_en), vision_label=vision_label_en,
            service_type=service_type_en,
        )
        question_si = _MISMATCH_TEMPLATES_SI[tier].format(
            vision_label=vision_label_si, service_type=service_type_si,
        )
        return question_en, question_si

    if prediction["service_confidence"] < CONFIDENCE_THRESHOLD:
        key = "service"
    elif prediction["urgency_confidence"] < CONFIDENCE_THRESHOLD:
        key = "urgency"
    else:
        key = "intent"
    question_en = _QUESTION_TEMPLATES[key][tier]
    question_si = _QUESTION_TEMPLATES_SI[key][tier]

    if latest_is_image:
        question_en = f"Thanks for the photo — {_lowercase_first(question_en)}"
        question_si = f"ෆොටෝවට ස්තූතියි — {question_si}"
    return question_en, question_si


def classify_and_respond(chat_id: str, db: Session,
                          vision_suggested_service_type: str | None = None) -> Message:
    """The single entry point process_text_message/process_audio_message/
    process_image_message all call once their user message's translated
    text is persisted. Runs the classifier over the whole case so far,
    decides whether to ask a clarifying question or commit to an answer,
    and creates+broadcasts the assistant's reply message."""
    case_text = build_case_context(chat_id, db)
    prediction = predict(case_text)

    low_intent = prediction["intent_confidence"] < CONFIDENCE_THRESHOLD
    low_service = prediction["service_confidence"] < CONFIDENCE_THRESHOLD
    low_urgency = prediction["urgency_confidence"] < CONFIDENCE_THRESHOLD
    mismatch = bool(
        vision_suggested_service_type
        and vision_suggested_service_type != prediction["service_type"]
    )

    rounds_used = _count_clarification_rounds(chat_id, db)
    needs_clarification = (low_intent or low_service or low_urgency or mismatch) and (
        rounds_used < MAX_CLARIFICATION_ROUNDS
    )

    prediction["needs_clarification"] = needs_clarification
    prediction["vision_suggested_service_type"] = vision_suggested_service_type
    prediction["clarification_round"] = rounds_used

    content, translation = (
        _build_clarifying_question(
            prediction, mismatch, vision_suggested_service_type,
            round_index=rounds_used, latest_is_image=_latest_user_message_type(chat_id, db) == "image",
        )
        if needs_clarification
        else (FALLBACK_REPLY_EN, FALLBACK_REPLY_SI)
    )

    assistant_msg = Message(
        chat_id=chat_id, sender=MessageSender.assistant, type=MessageType.text,
        content=content, translation=translation,
        classification=json.dumps(prediction), status=MessageStatus.complete,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)
    broadcast_sync(chat_id, {"type": "message", "message": assistant_msg.serialize()})
    return assistant_msg


def send_fallback_message(chat_id: str, db: Session, text_en: str, text_si: str) -> Message:
    """For the 'couldn't extract any usable text' cases (empty translation,
    empty image description) — no classification attempted."""
    assistant_msg = Message(
        chat_id=chat_id, sender=MessageSender.assistant, type=MessageType.text,
        content=text_en, translation=text_si, status=MessageStatus.complete,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)
    broadcast_sync(chat_id, {"type": "message", "message": assistant_msg.serialize()})
    return assistant_msg
