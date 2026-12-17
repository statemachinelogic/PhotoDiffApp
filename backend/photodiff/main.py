"""HTTP API for photo comparison, plus the built browser UI when it exists."""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.formparsers import MultiPartParser

from photodiff.engine import Settings
from photodiff.jobs import FILE_REJECTED, Busy, JobStore, stats_snapshot
from photodiff.pdf import build_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("photodiff")

PROFILE = os.environ.get("PHOTODIFF_PROFILE", "local")
_PUBLIC = PROFILE == "public"
PUBLIC_ORIGIN = os.environ.get("PHOTODIFF_PUBLIC_ORIGIN", "").strip().rstrip("/")
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "8" if _PUBLIC else "25")) * 1024 * 1024
MAX_EDGE = int(os.environ.get("MAX_EDGE", "4096" if _PUBLIC else "8192"))
MAX_BATCH = 3 if _PUBLIC else 4
DEFAULT_WORKING = "fast" if _PUBLIC else "balanced"
RATE_LIMIT = 30
UPLOAD_SLOTS = 2
_CSP = (
    "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
    "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_PERMISSIONS = "camera=(), microphone=(), geolocation=()"


def require_public_origin(profile: str, origin: str) -> None:
    if profile == "public" and not origin:
        raise RuntimeError("PHOTODIFF_PUBLIC_ORIGIN is required when PHOTODIFF_PROFILE=public")


require_public_origin(PROFILE, PUBLIC_ORIGIN)
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
COOKIE_NAME = "photodiff_session"
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES

store = JobStore(
    max_concurrent=int(os.environ.get("MAX_CONCURRENT", "1" if _PUBLIC else "2")),
    ttl_seconds=int(os.environ.get("JOB_TTL_SECONDS", "120" if _PUBLIC else "900")),
)

app = FastAPI(
    title="PhotoDiff",
    docs_url=None if _PUBLIC else "/api/docs",
    openapi_url=None if _PUBLIC else "/api/openapi.json",
    redoc_url=None,
)
_default_origins = "" if _PUBLIC else "http://localhost:5173,http://127.0.0.1:5173"
origins = [item.strip() for item in os.environ.get("CORS_ORIGINS", _default_origins).split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Accept"],
)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = _CSP
    response.headers["Permissions-Policy"] = _PERMISSIONS
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


class ReportNote(BaseModel):
    id: int
    status: Literal["open", "confirmed", "ignore"] = "open"
    comment: str = Field(default="", max_length=300)


class ReportRequest(BaseModel):
    name: str = Field(default="", max_length=80)
    image_name: str = Field(default="", max_length=120)
    summary: str = Field(default="", max_length=600)
    location: str = Field(default="", max_length=160)
    notes: list[ReportNote] = Field(default_factory=list, max_length=300)


class ExcludeRect(BaseModel):
    model_config = {"extra": "ignore"}
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)
    width: float = Field(gt=0, le=1, allow_inf_nan=False)
    height: float = Field(gt=0, le=1, allow_inf_nan=False)


@app.get("/api/health")
def health():
    body = {
        "status": "ok",
        "profile": PROFILE,
        "default_working": DEFAULT_WORKING,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "max_batch": MAX_BATCH,
    }
    if not _PUBLIC:
        body["counts"] = stats_snapshot()
    return body


@app.post("/api/jobs", status_code=202)
async def create_job(
    request: Request,
    response: Response,
    original: UploadFile = File(...),
    comparison: UploadFile = File(...),
    sensitivity: int = Form(50),
    ignore_lighting: str = Form("true"),
    working: str = Form(""),
    allow_unaligned: str = Form("false"),
    alignment_mode: str = Form("auto"),
    noise: int = Form(50),
    edge_tolerance: int = Form(1),
    exclude: str = Form("[]"),
):
    _reject_cross_site(request)
    chosen = working or DEFAULT_WORKING
    if chosen not in {"fast", "balanced", "full"} or alignment_mode not in {"auto", "homography", "affine", "translation", "in_place"}:
        raise _rejected("The compare settings were not recognized.")
    try:
        original_bytes = await _read_upload(original)
        comparison_bytes = await _read_upload(comparison)
        rectangles = _parse_exclude(exclude)
    except HTTPException:
        raise
    except ValueError:
        raise _rejected("The exclude rectangles could not be read.") from None
    finally:
        await original.close()
        await comparison.close()
    settings = _settings(chosen, sensitivity, ignore_lighting, allow_unaligned, alignment_mode, noise, edge_tolerance, rectangles)
    session = _ensure_session(request, response)
    ip = _client_ip(request)
    _begin(session, ip, 1, len(original_bytes) + len(comparison_bytes))
    try:
        job = store.create(original_bytes, comparison_bytes, settings, session, ip)
    except Busy:
        _refund_ip(ip, 1)
        raise _busy() from None
    return job


@app.post("/api/batches", status_code=202)
async def create_batch(
    request: Request,
    response: Response,
    original: UploadFile = File(...),
    comparison: list[UploadFile] = File(...),
    sensitivity: int = Form(50),
    ignore_lighting: str = Form("true"),
    working: str = Form(""),
    allow_unaligned: str = Form("false"),
    alignment_mode: str = Form("auto"),
    noise: int = Form(50),
    edge_tolerance: int = Form(1),
    exclude: str = Form("[]"),
):
    _reject_cross_site(request)
    if not comparison or len(comparison) > MAX_BATCH:
        raise _rejected(f"Send between 1 and {MAX_BATCH} comparison photos.")
    chosen = working or DEFAULT_WORKING
    if chosen not in {"fast", "balanced", "full"} or alignment_mode not in {"auto", "homography", "affine", "translation", "in_place"}:
        raise _rejected("The compare settings were not recognized.")
    try:
        original_bytes = await _read_upload(original)
        comparison_bytes = [await _read_upload(item) for item in comparison]
        rectangles = _parse_exclude(exclude)
    except HTTPException:
        raise
    except ValueError:
        raise _rejected("The exclude rectangles could not be read.") from None
    finally:
        await original.close()
        for item in comparison:
            await item.close()
    settings = _settings(chosen, sensitivity, ignore_lighting, allow_unaligned, alignment_mode, noise, edge_tolerance, rectangles)
    session = _ensure_session(request, response)
    ip = _client_ip(request)
    count = len(comparison_bytes)
    _begin(session, ip, count, len(original_bytes) + sum(len(item) for item in comparison_bytes))
    try:
        jobs = store.create_many(original_bytes, comparison_bytes, settings, session, ip)
    except Busy:
        _refund_ip(ip, count)
        raise _busy() from None
    return {"jobs": jobs}


@app.post("/api/jobs/{job_id}/rerun", status_code=202)
async def rerun_job(
    job_id: str,
    request: Request,
    sensitivity: int = Form(50),
    ignore_lighting: str = Form("true"),
    working: str = Form(""),
    allow_unaligned: str = Form("false"),
    alignment_mode: str = Form("auto"),
    noise: int = Form(50),
    edge_tolerance: int = Form(1),
    exclude: str = Form("[]"),
):
    _reject_cross_site(request)
    chosen = working or DEFAULT_WORKING
    if chosen not in {"fast", "balanced", "full"} or alignment_mode not in {"auto", "homography", "affine", "translation", "in_place"}:
        raise _rejected("The compare settings were not recognized.")
    try:
        rectangles = _parse_exclude(exclude)
    except ValueError:
        raise _rejected("The exclude rectangles could not be read.") from None
    settings = _settings(chosen, sensitivity, ignore_lighting, allow_unaligned, alignment_mode, noise, edge_tolerance, rectangles)
    session = _session(request)
    ip = _client_ip(request)
    current = store.get(job_id, session)
    if current is None or current["status"] in {"queued", "running"}:
        raise _missing()
    _begin(session, ip, 1, 0)
    try:
        job = store.rerun(job_id, session, settings, ip)
    except Busy:
        _refund_ip(ip, 1)
        raise _busy() from None
    if job is None:
        _refund_ip(ip, 1)
        raise _missing()
    return job


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str, request: Request):
    job = store.get(job_id, _session(request))
    if job is None:
        raise _missing()
    return job


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    import asyncio

    session = _session(request)

    async def stream():
        last = None
        while True:
            if await request.is_disconnected():
                return
            job = store.get(job_id, session)
            if job is None:
                yield "event: gone\ndata: {}\n\n"
                return
            token = (job["status"], job["stage"], job["percent"])
            if token != last:
                yield f"data: {json.dumps(job)}\n\n"
                last = token
            if job["status"] in {"done", "error", "cancelled"}:
                return
            await asyncio.to_thread(store.wait_update, job_id, session, 15)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/changes.csv")
def changes_csv(job_id: str, request: Request):
    job = _finished(job_id, request)
    return Response(content=_csv(job["result"]), media_type="text/csv", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/changes.json")
def changes_json(job_id: str, request: Request):
    job = _finished(job_id, request)
    return Response(content=json.dumps(job["result"]["differences"]), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/export.zip")
def export_zip(job_id: str, request: Request):
    import io
    import zipfile

    session = _session(request)
    job = store.get(job_id, session)
    if job is None or job["status"] != "done":
        raise _missing()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in ("original.webp", "comparison.webp", "overlay.webp", "heatmap.webp"):
            data = store.image(job_id, name, session)
            if data:
                archive.writestr(name, data)
        for region in job["result"]["differences"]:
            crop = store.image(job_id, f"crops/{region['id']}.webp", session)
            if crop:
                archive.writestr(f"crops/{region['id']}.webp", crop)
    return Response(content=buffer.getvalue(), media_type="application/zip", headers={"Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="photodiff.zip"'})


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str, request: Request):
    if not store.delete(job_id, _session(request)):
        raise _missing()
    return Response(status_code=204)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    if not store.cancel(job_id, _session(request)):
        raise _missing()
    return {"status": "cancelled"}


@app.post("/api/jobs/{job_id}/forget", status_code=204)
def forget_job(job_id: str, request: Request):
    store.delete(job_id, _session(request))
    return Response(status_code=204)


@app.get("/api/jobs/{job_id}/crops/{region_id}.webp")
def read_crop(job_id: str, region_id: int, request: Request):
    return _image(job_id, f"crops/{region_id}.webp", request)


@app.get("/api/jobs/{job_id}/{kind}.webp")
def read_image(job_id: str, kind: str, request: Request):
    if kind not in {"original", "comparison", "overlay", "heatmap"}:
        raise _missing()
    return _image(job_id, f"{kind}.webp", request)


@app.post("/api/jobs/{job_id}/report.pdf")
def read_report(job_id: str, request: Request, body: ReportRequest):
    session = _session(request)
    job = store.get(job_id, session)
    if job is None:
        raise _missing()
    if job["status"] != "done" or not job["result"]:
        raise HTTPException(status_code=409, detail={"code": "not-ready", "message": "The comparison is not ready for a report."})
    images = {name: store.image(job_id, name, session) for name in ("original.webp", "comparison.webp", "overlay.webp")}
    fields = body.model_dump()
    fields["compared_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        pdf = build_report(job["result"], {key: value for key, value in images.items() if value}, fields, [note.model_dump() for note in body.notes])
    except Exception as exc:
        logger.error("report failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail={"code": "failed", "message": "The report could not be built."}) from None
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="photodiff-report.pdf"', "Cache-Control": "no-store"},
    )


@app.get("/")
@app.get("/help")
def index():
    page = DIST / "index.html"
    if page.is_file():
        return FileResponse(page)
    return JSONResponse({"service": "photodiff", "health": "/api/health"})


def _image(job_id: str, name: str, request: Request) -> Response:
    data = store.image(job_id, name, _session(request))
    if data is None:
        raise _missing()
    return Response(content=data, media_type="image/webp", headers={"Cache-Control": "no-store"})


def _session(request: Request) -> str:
    return request.cookies.get(COOKIE_NAME, "")


def _ensure_session(request: Request, response: Response) -> str:
    current = _session(request)
    if len(current) < 20:
        current = secrets.token_urlsafe(32)
    response.set_cookie(
        COOKIE_NAME,
        current,
        httponly=True,
        samesite="strict",
        secure=_PUBLIC,
        path="/",
        max_age=60 * 60 * 12,
    )
    return current


async def _read_upload(upload: UploadFile) -> bytes:
    data = await upload.read()
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise _rejected(FILE_REJECTED)
    return data


def _missing() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "missing", "message": "That comparison is no longer available."})


def _parse_exclude(raw: str) -> list[tuple[float, float, float, float]]:
    try:
        parsed = json.loads(raw or "[]")
        if not isinstance(parsed, list):
            raise ValueError("exclude must be a list")
        rectangles = [ExcludeRect.model_validate(item) for item in parsed[:50]]
    except (ValidationError, TypeError, ValueError) as exc:
        raise ValueError("exclude") from exc
    return [(item.x, item.y, item.width, item.height) for item in rectangles]


def _settings(working, sensitivity, ignore_lighting, allow_unaligned, alignment_mode, noise, edge_tolerance, rectangles):
    return Settings(
        sensitivity=min(100, max(0, sensitivity)),
        ignore_lighting=_flag(ignore_lighting),
        working=working,
        allow_unaligned=_flag(allow_unaligned),
        alignment_mode=alignment_mode,
        noise=min(100, max(0, noise)),
        edge_tolerance=min(3, max(0, edge_tolerance)),
        exclude=rectangles,
        max_bytes=MAX_UPLOAD_BYTES,
        max_edge=MAX_EDGE,
    )


def _finished(job_id: str, request: Request) -> dict:
    job = store.get(job_id, _session(request))
    if job is None or job["status"] != "done" or not job["result"]:
        raise _missing()
    return job


def _csv(result: dict) -> str:
    lines = ["id,x,y,width,height,area,score"]
    for region in result["differences"]:
        lines.append(
            f"{region['id']},{region['x']},{region['y']},{region['width']},{region['height']},{region['area']},{region['score']}"
        )
    return "\n".join(lines) + "\n"


_rate_lock = threading.Lock()
_rate_hits: dict[str, list[float]] = {}
_upload_lock = threading.Lock()
_uploads_held = 0


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "local"


def _fresh_hits(ip: str, now: float) -> list[float]:
    hits = [stamp for stamp in _rate_hits.get(ip, []) if now - stamp < 60]
    _rate_hits[ip] = hits
    stale = [key for key, values in _rate_hits.items() if not values or now - values[-1] >= 60]
    for key in stale:
        _rate_hits.pop(key, None)
    return hits


def _rate_remaining(ip: str) -> int:
    with _rate_lock:
        return RATE_LIMIT - len(_fresh_hits(ip, time.time()))


def _rate_consume(ip: str, count: int) -> None:
    now = time.time()
    with _rate_lock:
        hits = _fresh_hits(ip, now)
        hits.extend([now] * count)
        _rate_hits[ip] = hits


def _refund_ip(ip: str, count: int) -> None:
    with _rate_lock:
        hits = _rate_hits.get(ip, [])
        del hits[max(0, len(hits) - count) :]
        _rate_hits[ip] = hits


def _begin(session: str, ip: str, count: int, extra_bytes: int) -> None:
    if not store.fits(session, ip, count, extra_bytes) or _rate_remaining(ip) < count:
        raise _busy()
    _rate_consume(ip, count)


def _busy() -> HTTPException:
    return HTTPException(status_code=429, detail={"code": "busy", "message": "The server is busy. Try again in a moment."})


def acquire_upload() -> bool:
    global _uploads_held
    with _upload_lock:
        if _uploads_held >= UPLOAD_SLOTS:
            return False
        _uploads_held += 1
        return True


def release_upload() -> None:
    global _uploads_held
    with _upload_lock:
        _uploads_held = max(0, _uploads_held - 1)


def _reject_cross_site(request: Request) -> None:
    site = request.headers.get("sec-fetch-site", "")
    if site == "cross-site":
        raise HTTPException(status_code=403, detail={"code": "rejected", "message": "Cross-site comparisons are not accepted."})
    origin = request.headers.get("origin")
    if not origin:
        return
    expected = PUBLIC_ORIGIN or f"{request.url.scheme}://{request.url.netloc}"
    if origin != expected and origin not in origins:
        raise HTTPException(status_code=403, detail={"code": "rejected", "message": "Cross-site comparisons are not accepted."})


def _flag(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _rejected(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"code": "rejected", "message": message})


_assets = DIST / "assets"
if _assets.is_dir():
    app.mount("/assets", StaticFiles(directory=_assets), name="assets")


_body_overrides: dict[str, int] = {}


def body_limit(path: str) -> int:
    if path in _body_overrides:
        return _body_overrides[path]
    if path == "/api/jobs":
        return MAX_UPLOAD_BYTES * 2 + 1_000_000
    if path == "/api/batches":
        return MAX_UPLOAD_BYTES * (MAX_BATCH + 1) + 1_000_000
    return 2_000_000


def _raw_headers() -> list[tuple[bytes, bytes]]:
    return [
        (b"content-type", b"application/json"),
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
        (b"x-frame-options", b"DENY"),
        (b"content-security-policy", _CSP.encode()),
        (b"permissions-policy", _PERMISSIONS.encode()),
    ]


async def _send_raw(send, status: int, payload: bytes) -> None:
    await send({"type": "http.response.start", "status": status, "headers": _raw_headers()})
    await send({"type": "http.response.body", "body": payload})


class BodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = str(scope.get("path", ""))
        limited = scope["type"] == "http" and scope.get("method") in {"POST", "PUT", "PATCH"} and path.startswith("/api/")
        if not limited:
            await self.app(scope, receive, send)
            return
        if not acquire_upload():
            await _send_raw(send, 429, b'{"detail":{"code":"busy","message":"The server is busy. Try again in a moment."}}')
            return
        held = True
        try:
            chunks = []
            total = 0
            limit = body_limit(path)
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] != "http.request":
                    continue
                body = message.get("body") or b""
                total += len(body)
                if total > limit:
                    await _send_raw(send, 413, b'{"detail":{"code":"rejected","message":"Upload is too large."}}')
                    return
                chunks.append(message)
                if not message.get("more_body", False):
                    break
            release_upload()
            held = False
            index = 0

            async def replay():
                nonlocal index
                if index < len(chunks):
                    item = chunks[index]
                    index += 1
                    return item
                return {"type": "http.request", "body": b"", "more_body": False}

            await self.app(scope, replay, send)
        finally:
            if held:
                release_upload()


app.add_middleware(BodyLimitMiddleware)
