"""
Chat/session REST API.

TODO Note : Need to implement true JWT user_id here to secure chat in production - Thilina
"""
import os

from fastapi import APIRouter, Depends, File, Form, UploadFile, HTTPException, BackgroundTasks, Header
from sqlalchemy.orm import Session

from app.database import get_db, SessionLocal
from app.models import Chat, Message, MessageSender, MessageType, MessageStatus
from app.schemas import CreateChatRequest, SendTextRequest
from app.connection_manager import manager
from app.services.gemini_service import transcribe_audio, translate_text, analyze_image
from app.services.predict_service import SERVICE_TYPE_LABELS
from app.services.dispatch_service import classify_and_respond, send_fallback_message, broadcast_sync
from app.core.logger import logger

router = APIRouter()

MEDIA_DIR = os.getenv("MEDIA_DIR", "./media")
os.makedirs(MEDIA_DIR, exist_ok=True)


def get_chat_or_404(chat_id: str, db: Session) -> Chat:
    chat = db.query(Chat).filter(Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


#Chat (session) management

@router.post("/api/chats")
def create_chat(payload: CreateChatRequest, db: Session = Depends(get_db)):
    logger.info(
        "[cyan]Creating new chat[/cyan] for user [bold]%s[/bold]",
        payload.user_id,
    )

    chat = Chat(user_id=payload.user_id, title=payload.title or "New request")
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return {"id": chat.id, "title": chat.title, "status": chat.status.value}


@router.get("/api/chats")
def list_chats(user_id: str, db: Session = Depends(get_db)):
    """All chats/cases for a user — this is what powers a ChatGPT-style
    sidebar of past and ongoing requests."""
    chats = (
        db.query(Chat)
        .filter(Chat.user_id == user_id)
        .order_by(Chat.updated_at.desc())
        .all()
    )
    return [
        {"id": c.id, "title": c.title, "status": c.status.value, "updated_at": c.updated_at.isoformat()}
        for c in chats
    ]


@router.get("/api/chats/{chat_id}/messages")
def get_messages(chat_id: str, db: Session = Depends(get_db)):
    chat = get_chat_or_404(chat_id, db)
    return [m.serialize() for m in chat.messages]


# ---------- Sending messages into a chat ----------

@router.post("/api/chats/{chat_id}/messages/text")
async def send_text(chat_id: str, payload: SendTextRequest, background_tasks: BackgroundTasks,
                     db: Session = Depends(get_db)):
    chat = get_chat_or_404(chat_id, db)

    # status=processing (not complete) — the text still needs a translation
    # pass before it's classifiable, same as audio's transcript/translation step.
    user_msg = Message(chat_id=chat.id, sender=MessageSender.user, type=MessageType.text,
                        content=payload.text, status=MessageStatus.processing)
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)
    await manager.broadcast(chat_id, {"type": "message", "message": user_msg.serialize()})

    background_tasks.add_task(process_text_message, chat_id, user_msg.id)
    return {"message_id": user_msg.id, "status": "processing"}


@router.post("/api/chats/{chat_id}/messages/audio")
async def send_audio(chat_id: str, background_tasks: BackgroundTasks,
                      file: UploadFile = File(...), model: str = Form(...),
                      db: Session = Depends(get_db)):
    chat = get_chat_or_404(chat_id, db)
    audio_bytes = await file.read()

    # Save immediately with status=processing so the UI can show "sent,
    # transcribing…" the instant it's posted, rather than only after the
    # (slow) Gemini round trip finishes.
    user_msg = Message(chat_id=chat.id, sender=MessageSender.user, type=MessageType.audio,
                        status=MessageStatus.processing)
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)
    await manager.broadcast(chat_id, {"type": "message", "message": user_msg.serialize()})

    background_tasks.add_task(process_audio_message, chat_id, user_msg.id, audio_bytes, model)
    return {"message_id": user_msg.id, "status": "processing"}


@router.post("/api/chats/{chat_id}/messages/image")
async def send_image(chat_id: str, background_tasks: BackgroundTasks,
                      file: UploadFile = File(...), caption: str = Form(""),
                      db: Session = Depends(get_db)):
    """Field photo attached to an existing case (e.g. a photo of the damaged
    pipe/appliance). Stored as its own message so it threads inline with
    the rest of the conversation. The photo is always analyzed by the vision
    model, whether or not a caption was typed."""
    chat = get_chat_or_404(chat_id, db)
    ext = os.path.splitext(file.filename or "")[1] or ".jpg"
    fname = f"{chat.id}-{Message().id}{ext}"  # fresh uuid for filename uniqueness
    fpath = os.path.join(MEDIA_DIR, fname)
    image_bytes = await file.read()
    with open(fpath, "wb") as f:
        f.write(image_bytes)
    mime_type = file.content_type or "image/jpeg"

    # status=processing — the photo still needs vision analysis before it's
    # classifiable, same as audio's transcript/translation step.
    user_msg = Message(
        chat_id=chat.id, sender=MessageSender.user, type=MessageType.image,
        content=caption or None, media_url=f"/media/{fname}",
        status=MessageStatus.processing,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)
    await manager.broadcast(chat_id, {"type": "message", "message": user_msg.serialize()})

    background_tasks.add_task(
        process_image_message, chat_id, user_msg.id, image_bytes, mime_type, caption.strip()
    )
    return {"message_id": user_msg.id, "status": "processing"}


# ---------- Background processing (runs after the HTTP response is sent) ----------

def process_text_message(chat_id: str, message_id: str):
    db = SessionLocal()
    try:
        user_msg = db.query(Message).filter(Message.id == message_id).first()
        _, translation = translate_text(user_msg.content or "")
        user_msg.translation = translation
        user_msg.status = MessageStatus.complete
        db.commit()
        db.refresh(user_msg)
        broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})

        if translation:
            classify_and_respond(chat_id, db)
        else:
            send_fallback_message(
                chat_id, db,
                "Sorry, I did not understand. Please try again.",
                "සමාවෙන්න, මට තේරුණේ නැහැ. නැවත උත්සාහ කරන්න.",
            )

    except Exception as e:
        user_msg = db.query(Message).filter(Message.id == message_id).first()
        if user_msg:
            user_msg.status = MessageStatus.failed
            user_msg.error = str(e)
            db.commit()
            broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})
    finally:
        db.close()


def process_audio_message(chat_id: str, message_id: str, audio_bytes: bytes, model: str):
    db = SessionLocal()
    try:
        transcript, translation = transcribe_audio(audio_bytes)

        user_msg = db.query(Message).filter(Message.id == message_id).first()
        user_msg.content = transcript
        user_msg.translation = translation
        user_msg.status = MessageStatus.complete
        db.commit()
        db.refresh(user_msg)
        broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})

        if translation:
            classify_and_respond(chat_id, db)
        else:
            send_fallback_message(
                chat_id, db,
                "Sorry, I did not understand. Please try again.",
                "සමාවෙන්න, මට තේරුණේ නැහැ. නැවත උත්සාහ කරන්න.",
            )

    except Exception as e:
        user_msg = db.query(Message).filter(Message.id == message_id).first()
        if user_msg:
            user_msg.status = MessageStatus.failed
            user_msg.error = str(e)
            db.commit()
            broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})
    finally:
        db.close()


def process_image_message(chat_id: str, message_id: str, image_bytes: bytes, mime_type: str, caption: str):
    db = SessionLocal()
    try:
        vision_result = analyze_image(image_bytes, mime_type, SERVICE_TYPE_LABELS, caption)
        description = vision_result.get("description", "")
        suggested_service_type = vision_result.get("suggested_service_type")

        user_msg = db.query(Message).filter(Message.id == message_id).first()
        # Reuse the existing `translation` column for the image's English
        # description — this is what lets build_case_context() treat
        # text/audio/image user messages uniformly with no schema change.
        user_msg.translation = f"{caption}. {description}".strip(". ") if caption else description
        user_msg.status = MessageStatus.complete
        db.commit()
        db.refresh(user_msg)
        broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})

        if description:
            classify_and_respond(chat_id, db, vision_suggested_service_type=suggested_service_type)
        else:
            send_fallback_message(
                chat_id, db,
                "Sorry, I couldn't analyze that photo. Please try again or add a description.",
                "සමාවෙන්න, ඒ ෆොටෝව විශ්ලේෂණය කරන්න බැරි වුණා. නැවත උත්සාහ කරන්න හෝ විස්තරයක් එකතු කරන්න.",
            )

    except Exception as e:
        user_msg = db.query(Message).filter(Message.id == message_id).first()
        if user_msg:
            user_msg.status = MessageStatus.failed
            user_msg.error = str(e)
            db.commit()
            broadcast_sync(chat_id, {"type": "message_update", "message": user_msg.serialize()})
    finally:
        db.close()