from pydantic import BaseModel
from typing import Optional


class CreateChatRequest(BaseModel):
    user_id: str
    title: Optional[str] = None


class SendTextRequest(BaseModel):
    text: str
    model: str = "gemini-flash"