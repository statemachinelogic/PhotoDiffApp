"""In-memory compare jobs. One process, a short TTL, and a concurrency cap."""

from __future__ import annotations

import logging
import threading
import time
import uuid

import cv2
import numpy as np

from photodiff.engine import CompareResult, ImageRejected, Settings, compare

logger = logging.getLogger(__name__)


class Busy(Exception):
    """Too many compares are already running."""


class JobStore:
    def __init__(self, max_concurrent: int = 2, ttl_seconds: int = 900):
        self.max_concurrent = max_concurrent
        self.ttl_seconds = ttl_seconds
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()

    def create(self, original: bytes, comparison: bytes, settings: Settings) -> dict:
        with self._lock:
            self._purge()
            active = sum(1 for job in self._jobs.values() if job["status"] in {"queued", "running"})
            if active >= self.max_concurrent:
                raise Busy()
            job_id = uuid.uuid4().hex
            job = {
                "id": job_id,
                "status": "queued",
                "stage": "queued",
                "percent": 0,
                "error": None,
                "result": None,
                "images": {},
                "created": time.time(),
            }
            self._jobs[job_id] = job
        threading.Thread(
            target=self._run,
            args=(job_id, original, comparison, settings),
            daemon=True,
            name=f"photodiff-{job_id[:8]}",
        ).start()
        return self._public(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            self._purge()
            job = self._jobs.get(job_id)
            return None if job is None else self._public(job)

    def image(self, job_id: str, name: str) -> bytes | None:
        with self._lock:
            self._purge()
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "done":
                return None
            data = job["images"].get(name)
            return data

    def _run(self, job_id: str, original: bytes, comparison: bytes, settings: Settings) -> None:
        def progress(stage: str, percent: int) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job["status"] == "error":
                    return
                job["status"] = "running"
                job["stage"] = stage
                job["percent"] = percent

        try:
            progress("decode", 1)
            result = compare(original, comparison, settings, progress)
            images = _encode(result)
            payload = _payload(result, settings)
            with self._lock:
                job = self._jobs[job_id]
                job["images"] = images
                job["result"] = payload
                job["status"] = "done"
                job["stage"] = "done"
                job["percent"] = 100
            logger.info("job %s finished stage=done regions=%s", job_id, len(result.regions))
        except ImageRejected as exc:
            logger.info("job %s rejected (%s)", job_id, type(exc).__name__)
            self._fail(
                job_id,
                "rejected",
                "One of the files was rejected. Use a JPEG or PNG under the size limit.",
            )
        except Exception as exc:
            logger.exception("job %s failed (%s)", job_id, type(exc).__name__)
            self._fail(job_id, "failed", "Comparison failed. Try again with different photos.")

    def _fail(self, job_id: str, code: str, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "error"
            job["stage"] = "error"
            job["error"] = {"code": code, "message": message}

    def _purge(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        stale = [
            job_id
            for job_id, job in self._jobs.items()
            if job["status"] in {"done", "error"} and job["created"] < cutoff
        ]
        for job_id in stale:
            del self._jobs[job_id]

    @staticmethod
    def _public(job: dict) -> dict:
        return {
            "id": job["id"],
            "status": job["status"],
            "stage": job["stage"],
            "percent": job["percent"],
            "error": job["error"],
            "result": job["result"],
        }


def _encode(result: CompareResult) -> dict[str, bytes]:
    images = {
        "original.webp": _webp(result.original_rgb),
        "comparison.webp": _webp(result.aligned_rgb),
        "overlay.webp": _webp(result.overlay_rgb),
        "heatmap.webp": _webp(result.heatmap_rgb),
    }
    for region_id, crop in result.crops.items():
        images[f"crops/{region_id}.webp"] = _webp(crop, quality=75)
    return images


def _webp(rgb: np.ndarray, quality: int = 80) -> bytes:
    ok, encoded = cv2.imencode(".webp", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("webp encode failed")
    return encoded.tobytes()


def _payload(result: CompareResult, settings: Settings) -> dict:
    return {
        "alignment": {
            "method": result.alignment.method,
            "applied": result.alignment.applied,
            "inliers": result.alignment.inliers,
            "inlier_ratio": round(result.alignment.inlier_ratio, 4),
            "confidence": round(float(result.alignment.confidence), 4),
            "message": result.alignment.message,
        },
        "working_size": {"width": result.working_width, "height": result.working_height},
        "source_size": {
            "original": {"width": result.source_original[0], "height": result.source_original[1]},
            "comparison": {"width": result.source_comparison[0], "height": result.source_comparison[1]},
        },
        "resized": result.resized,
        "truncated": result.truncated,
        "differences": [
            {
                "id": region.id,
                "x": region.x,
                "y": region.y,
                "width": region.width,
                "height": region.height,
                "area": region.area,
                "score": region.score,
            }
            for region in result.regions
        ],
        "settings": {
            "sensitivity": settings.sensitivity,
            "ignore_lighting": settings.ignore_lighting,
            "working": settings.working,
            "allow_unaligned": settings.allow_unaligned,
        },
    }
