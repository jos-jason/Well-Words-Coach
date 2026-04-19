"""
Well Words Coach — Omi Plugin
==============================
FastAPI webhook server that receives conversation transcripts from an Omi
wearable AI device, analyzes them for healthy and harmful communication
patterns using Claude, and returns a structured memory for Omi to store.

Omi webhook docs: https://docs.omi.me/docs/developer/apps/Introduction
"""

import asyncio
import os
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from analyzer import analyze_conversation

load_dotenv()

app = FastAPI(
    title="Well Words Coach",
    description="Omi AI companion plugin — analyzes conversation communication patterns",
    version="1.0.0",
)

MIN_WORDS = int(os.getenv("MIN_WORDS", "20"))
MIN_SPEAKERS = 2
TIMEOUT_SECONDS = int(os.getenv("ANALYSIS_TIMEOUT_SECONDS", "25"))


# ---------------------------------------------------------------------------
# Omi payload models
# ---------------------------------------------------------------------------

class Segment(BaseModel):
    text: str
    speaker: str = Field(..., description="Speaker label, e.g. SPEAKER_0")
    speaker_id: int
    is_user: bool = Field(..., description="True if this segment belongs to the Omi wearer")
    start: float
    end: float


class OmiPayload(BaseModel):
    session_id: str
    segments: list[Segment]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_conversation(segments: list[Segment]) -> str:
    """
    Merge consecutive segments from the same speaker into readable lines.
    The Omi wearer is labeled 'You'; others are labeled 'Speaker 2', etc.
    Speaker IDs are 0-based; speaker_id 0 for non-user maps to 'Speaker 2'
    so that numbering stays intuitive.
    """
    lines: list[str] = []
    current_label: str | None = None
    current_chunks: list[str] = []

    for seg in segments:
        if seg.is_user:
            label = "You"
        else:
            # speaker_id is 0-based; add 2 so the first "other" is Speaker 2
            label = f"Speaker {seg.speaker_id + 2}"

        chunk = seg.text.strip()
        if not chunk:
            continue

        if label != current_label:
            if current_label and current_chunks:
                lines.append(f"{current_label}: {' '.join(current_chunks)}")
            current_label = label
            current_chunks = [chunk]
        else:
            current_chunks.append(chunk)

    if current_label and current_chunks:
        lines.append(f"{current_label}: {' '.join(current_chunks)}")

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "service": "well-words-coach"}


@app.post("/webhook")
async def webhook(
    payload: OmiPayload,
    uid: Optional[str] = Query(None, description="Omi user UID"),
):
    """
    Omi calls this endpoint when a conversation session ends.
    We analyze the transcript and return a memory string for Omi to store.

    Returning an empty body (or {"memory": null}) tells Omi to skip memory
    creation for this session — used when the conversation is too short or
    is a monologue.
    """
    if not payload.segments:
        return {}

    conversation = _format_conversation(payload.segments)

    # Skip very short conversations — not enough signal for analysis
    if len(conversation.split()) < MIN_WORDS:
        return {}

    # Skip monologues — analysis only makes sense for multi-party conversations
    unique_speakers = {seg.speaker for seg in payload.segments}
    if len(unique_speakers) < MIN_SPEAKERS:
        return {}

    try:
        analysis = await asyncio.wait_for(
            analyze_conversation(conversation, payload.session_id),
            timeout=TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        # Return a graceful message rather than a 500 — Omi will store it
        return {
            "memory": (
                "⏱️ **Well Words Coach:** Analysis timed out — this conversation "
                "may have been very long. Try shorter conversations for faster results."
            )
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {"memory": analysis}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
