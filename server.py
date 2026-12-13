
"""Run: uvicorn server:app --reload"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag import DisasterAssistant


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(title="DisasterAssist Nepal")

STATIC = Path(__file__).parent / "static"

_bot = None


# ============================================================
# INITIALIZE AI
# ============================================================

def get_bot():

    global _bot

    if _bot is None:
        _bot = DisasterAssistant()

    return _bot


# ============================================================
# REQUEST MODELS
# ============================================================

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=1000
    )

    history: list[Message] = Field(
        default_factory=list
    )


# ============================================================
# CHAT API - GENERAL AI ONLY
# ============================================================

@app.post("/api/chat")
def chat(req: ChatRequest):

    try:
        bot = get_bot()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not initialize AI: {e}"
        )

    history = [
        message.model_dump()
        for message in req.history[-10:]
        if message.role in ("user", "assistant")
    ]

    try:

        answer = bot.answer(
            history,
            req.message
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Could not generate answer: {e}"
        )

    return {
        "answer": answer
    }


# ============================================================
# FRONTEND
# ============================================================

@app.get("/")
def index():

    return FileResponse(
        STATIC / "index.html"
    )


app.mount(
    "/static",
    StaticFiles(directory=STATIC),
    name="static"
)
