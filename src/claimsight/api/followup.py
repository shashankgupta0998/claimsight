"""The claimant's side of a follow-up (agents/followup.py).

    GET  /followup/{claim_id}?token=...                  the claimant's page
    GET  /claims/{claim_id}/followup?token=...           the open questions
    POST /claims/{claim_id}/followup/photos?token=...&photo_id=...
                                                         one photo's bytes: stored, EXIF and
                                                         hash read here
    POST /claims/{claim_id}/followup?token=...           the answer: vin, text, and the
                                                         photo_ids uploaded above
    POST /claims/{claim_id}/followup/expire              (insurer, X-API-Key) close an
                                                         unanswered follow-up: to an adjuster

The claimant has no API key: each claim's link carries an HMAC of the claim id, which the
insurer's own systems send by SMS or email (the token is in GET /claims/{id}'s
followup_request). The claimant sees the questions and whether the claim moved on, never
the system's reasons, scores or what the checks found.

A claimant's answer names photos by the id they were uploaded under, never as Photo
objects: EXIF, hash and location are read from the stored file here, so a claimant can't
send a timestamp, a hash or (in replay mode) recorded detections of their own.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import re
import secrets
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from claimsight.schemas import FollowUpAnswer, Photo
from claimsight.tools.photos import dhash, read_exif

MAX_PHOTO_BYTES = 15 * 1024 * 1024
PHOTO_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

PAGE = Path(__file__).with_name("static") / "followup.html"

CLAIMANT_STATUS = {
    "awaiting_claimant": "We need a little more from you.",
    "awaiting_review": "Thanks. An adjuster is reviewing your claim and will be in touch.",
    "decided": "Thanks. Your claim has been processed; you'll hear from us shortly.",
    "processing": "Thanks. We're processing your claim.",
}


def token_for(secret: str, claim_id: str) -> str:
    return hmac.new(secret.encode(), claim_id.encode(), hashlib.sha256).hexdigest()[:32]


class ClaimantReply(BaseModel):
    vin: str | None = Field(default=None, max_length=17)
    text: str | None = Field(default=None, max_length=2000)
    photo_ids: list[str] = Field(default_factory=list, max_length=12)


def save_photo(data: bytes, folder: Path, photo_id: str) -> Photo:
    """Check it's an image and store it (one file per photo_id)."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
            fmt = (img.format or "jpeg").lower()
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(415, "That file isn't a photo we can read.") from e
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{photo_id}.*"):
        old.unlink()
    path = folder / f"{photo_id}.{'jpg' if fmt == 'jpeg' else fmt}"
    path.write_bytes(data)
    return photo_from_file(path, photo_id)


def photo_from_file(path: Path, photo_id: str) -> Photo:
    taken, lat, lon = read_exif(path)
    return Photo(
        photo_id=photo_id,
        uri=str(path),
        exif_taken_at=taken,
        exif_lat=lat,
        exif_lon=lon,
        phash=dhash(path),
    )


def router(service, secret: str | None, guarded: list, upload_dir: Path) -> APIRouter:
    r = APIRouter()
    key = secret or secrets.token_hex(32)

    def check(claim_id: str, token: str) -> None:
        if not hmac.compare_digest(token, token_for(key, claim_id)):
            raise HTTPException(403, "This link isn't valid for this claim.")

    def claimant_view(claim_id: str) -> dict:
        st = service.status(claim_id)
        if st is None:
            raise HTTPException(404, "Claim not found.")
        out = {
            "claim_id": claim_id,
            "status": st.status,
            "message": CLAIMANT_STATUS.get(st.status, "Thanks. We're processing your claim."),
        }
        if st.status == "awaiting_claimant":
            out |= {
                "round": st.followup_request["round"],
                "questions": st.followup_request["questions"],
            }
        return out

    @r.get("/followup/{claim_id}", response_class=HTMLResponse, include_in_schema=False)
    async def page(claim_id: str) -> str:
        return PAGE.read_text()

    @r.get("/claims/{claim_id}/followup")
    async def questions(claim_id: str, token: str = Query(...)) -> dict:
        check(claim_id, token)
        return claimant_view(claim_id)

    @r.post("/claims/{claim_id}/followup/photos")
    async def upload(
        claim_id: str, request: Request, token: str = Query(...), photo_id: str = Query(...)
    ) -> dict:
        check(claim_id, token)
        st = service.status(claim_id)
        if st is None or st.status != "awaiting_claimant":
            raise HTTPException(409, "This claim isn't waiting for an answer.")
        if not PHOTO_ID.match(photo_id):
            raise HTTPException(422, "photo_id: letters, digits, - and _ only.")
        data = await request.body()
        if not data or len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "Send one photo, up to 15 MB.")
        photo = await asyncio.to_thread(save_photo, data, folder(claim_id), photo_id)
        return {"photo_id": photo.photo_id, "has_exif": photo.exif_taken_at is not None}

    def folder(claim_id: str) -> Path:
        return upload_dir / hashlib.sha256(claim_id.encode()).hexdigest()[:16]

    def uploaded(claim_id: str, photo_id: str) -> Photo:
        files = sorted(folder(claim_id).glob(f"{photo_id}.*")) if PHOTO_ID.match(photo_id) else []
        if not files:
            raise HTTPException(422, f"No uploaded photo {photo_id!r}: upload it first.")
        return photo_from_file(files[0], photo_id)

    @r.post("/claims/{claim_id}/followup")
    async def answer(claim_id: str, body: ClaimantReply, token: str = Query(...)) -> dict:
        check(claim_id, token)
        st = service.status(claim_id)
        if st is None or st.status != "awaiting_claimant":
            raise HTTPException(409, "This claim isn't waiting for an answer.")
        if not (body.vin or body.photo_ids or (body.text and body.text.strip())):
            raise HTTPException(422, "The answer is empty.")
        photos = [uploaded(claim_id, pid) for pid in dict.fromkeys(body.photo_ids)]
        reply = FollowUpAnswer(vin=body.vin, text=body.text, photos=photos)
        await asyncio.to_thread(service.answer_followup, claim_id, reply)
        return claimant_view(claim_id)

    @r.post("/claims/{claim_id}/followup/expire", dependencies=guarded)
    async def expire(claim_id: str):
        st = service.status(claim_id)
        if st is None or st.status != "awaiting_claimant":
            raise HTTPException(409, "This claim isn't waiting for an answer.")
        return await asyncio.to_thread(
            service.answer_followup, claim_id, FollowUpAnswer(declined=True)
        )

    r.token_for = lambda claim_id: token_for(key, claim_id)  # type: ignore[attr-defined]
    return r
