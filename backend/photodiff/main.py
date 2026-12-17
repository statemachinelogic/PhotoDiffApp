"""HTTP API for photo comparison, plus the built browser UI when it exists."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from photodiff.engine import Settings
from photodiff.jobs import Busy, JobStore
from photodiff.pdf import build_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("photodiff")

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024
MAX_EDGE = int(os.environ.get("MAX_EDGE", "12000"))
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

store = JobStore(
    max_concurrent=int(os.environ.get("MAX_CONCURRENT", "2")),
    ttl_seconds=int(os.environ.get("JOB_TTL_SECONDS", "900")),
)

app = FastAPI(title="PhotoDiff", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
origins = [item.strip() for item in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


class ReportRequest(BaseModel):
    name: str = ""
    image_name: str = ""
    summary: str = ""
    location: str = ""


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/jobs", status_code=202)
async def create_job(
    original: UploadFile = File(...),
    comparison: UploadFile = File(...),
    sensitivity: int = Form(50),
    ignore_lighting: str = Form("true"),
    working: str = Form("balanced"),
    allow_unaligned: str = Form("false"),
    exclude: str = Form("[]"),
):
    if working not in {"fast", "balanced", "full"}:
        raise _rejected("The working size was not recognized.")
    original_bytes = await _read_upload(original)
    comparison_bytes = await _read_upload(comparison)
    try:
        rectangles = _parse_exclude(exclude)
    except ValueError:
        raise _rejected("The exclude rectangles could not be read.") from None
    settings = Settings(
        sensitivity=min(100, max(0, sensitivity)),
        ignore_lighting=_flag(ignore_lighting),
        working=working,
        allow_unaligned=_flag(allow_unaligned),
        exclude=rectangles,
        max_bytes=MAX_UPLOAD_BYTES,
        max_edge=MAX_EDGE,
    )
    try:
        job = store.create(original_bytes, comparison_bytes, settings)
    except Busy:
        raise HTTPException(
            status_code=429,
            detail={"code": "busy", "message": "The server is busy. Try again in a moment."},
        ) from None
    return job


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "missing", "message": "That comparison is no longer available."})
    return job


@app.get("/api/jobs/{job_id}/crops/{region_id}.webp")
def read_crop(job_id: str, region_id: int):
    return _image(job_id, f"crops/{region_id}.webp")


@app.get("/api/jobs/{job_id}/{kind}.webp")
def read_image(job_id: str, kind: str):
    if kind not in {"original", "comparison", "overlay", "heatmap"}:
        raise HTTPException(status_code=404, detail={"code": "missing", "message": "That image is not available."})
    return _image(job_id, f"{kind}.webp")


@app.post("/api/jobs/{job_id}/report.pdf")
def read_report(job_id: str, body: ReportRequest):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "missing", "message": "That comparison is no longer available."})
    if job["status"] != "done" or not job["result"]:
        raise HTTPException(status_code=409, detail={"code": "not-ready", "message": "The comparison is not ready for a report."})
    images = {name: store.image(job_id, name) for name in ("original.webp", "comparison.webp", "overlay.webp")}
    fields = body.model_dump()
    fields["compared_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        pdf = build_report(job["result"], {key: value for key, value in images.items() if value}, fields)
    except Exception as exc:
        logger.exception("report failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail={"code": "failed", "message": "The report could not be built."}) from None
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="photodiff-report.pdf"'},
    )


@app.get("/")
def index():
    page = DIST / "index.html"
    if page.is_file():
        return FileResponse(page)
    return JSONResponse({"service": "photodiff", "health": "/api/health"})


def _image(job_id: str, name: str) -> Response:
    data = store.image(job_id, name)
    if data is None:
        raise HTTPException(status_code=404, detail={"code": "missing", "message": "That image is not available."})
    return Response(content=data, media_type="image/webp")


async def _read_upload(upload: UploadFile) -> bytes:
    data = await upload.read()
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise _rejected("One of the files was rejected. Use a JPEG or PNG under the size limit.")
    return data


def _parse_exclude(raw: str) -> list[tuple[float, float, float, float]]:
    parsed = json.loads(raw or "[]")
    if not isinstance(parsed, list):
        raise ValueError("exclude must be a list")
    rectangles = []
    for item in parsed[:50]:
        if not isinstance(item, dict):
            raise ValueError("exclude item")
        x = float(item["x"])
        y = float(item["y"])
        width = float(item["width"])
        height = float(item["height"])
        if width <= 0 or height <= 0:
            continue
        rectangles.append((x, y, width, height))
    return rectangles


def _flag(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _rejected(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"code": "rejected", "message": message})


_assets = DIST / "assets"
if _assets.is_dir():
    app.mount("/assets", StaticFiles(directory=_assets), name="assets")
