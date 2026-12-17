"""In-memory compare jobs. One process, a short TTL, and a concurrency cap."""

from __future__ import annotations

import hmac
import logging
import threading
import time
import uuid
from dataclasses import replace

import cv2
import numpy as np

from photodiff.engine import CompareCancelled, CompareResult, ImageRejected, Settings, compare

logger = logging.getLogger(__name__)
_stats_lock = threading.Lock()
stats = {"started": 0, "rejected": 0, "busy": 0, "durations_ms": []}


def stats_snapshot() -> dict:
    with _stats_lock:
        durations = list(stats["durations_ms"])
        buckets = {"under_1s": 0, "under_5s": 0, "under_30s": 0, "over_30s": 0}
        for value in durations:
            if value < 1000:
                buckets["under_1s"] += 1
            elif value < 5000:
                buckets["under_5s"] += 1
            elif value < 30000:
                buckets["under_30s"] += 1
            else:
                buckets["over_30s"] += 1
        return {
            "started": stats["started"],
            "rejected": stats["rejected"],
            "busy": stats["busy"],
            "latency": buckets,
        }


def _count(key: str) -> None:
    with _stats_lock:
        stats[key] += 1


def _record_duration(started_at: float) -> None:
    elapsed = int((time.time() - started_at) * 1000)
    with _stats_lock:
        stats["durations_ms"].append(elapsed)
        del stats["durations_ms"][:-200]


class Busy(Exception):
    """Too many compares are already running."""


SESSION_CAP = 4
ADDRESS_CAP = 4
GLOBAL_CAP = 12
_ACTIVE = {"queued", "running"}
FILE_REJECTED = "One of the files was rejected. Use a JPEG, PNG, WEBP, BMP, or HEIC under the size limit."


class JobStore:
    def __init__(self, max_concurrent: int = 2, ttl_seconds: int = 900, max_stored_bytes: int = 256 * 1024 * 1024):
        self.max_concurrent = max_concurrent
        self.ttl_seconds = ttl_seconds
        self.max_stored_bytes = max_stored_bytes
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()

    def fits(self, session: str, client_ip: str, count: int, extra_bytes: int) -> bool:
        with self._lock:
            self._purge()
            try:
                self._require(session, client_ip, count, extra_bytes, record=False)
            except Busy:
                return False
            return True

    def create(self, original: bytes, comparison: bytes, settings: Settings, session: str, client_ip: str) -> dict:
        with self._lock:
            self._purge()
            self._require(session, client_ip, 1, len(original) + len(comparison))
            job = self._make(original, comparison, settings, session, client_ip, id(original))
            self._jobs[job["id"]] = job
            job_id = job["id"]
        self._pump()
        return self.get(job_id, session) or {}

    def create_many(
        self,
        original: bytes,
        comparisons: list[bytes],
        settings: Settings,
        session: str,
        client_ip: str,
    ) -> list[dict]:
        extra = len(original) + sum(len(item) for item in comparisons)
        with self._lock:
            self._purge()
            self._require(session, client_ip, len(comparisons), extra)
            shared = id(original)
            job_ids = []
            for comparison in comparisons:
                job = self._make(original, comparison, settings, session, client_ip, shared)
                self._jobs[job["id"]] = job
                job_ids.append(job["id"])
        self._pump()
        with self._lock:
            return [self._public(self._jobs[job_id]) for job_id in job_ids if job_id in self._jobs]

    def get(self, job_id: str, session: str) -> dict | None:
        with self._lock:
            self._purge()
            job = self._owned(job_id, session)
            return None if job is None else self._public(job)

    def image(self, job_id: str, name: str, session: str) -> bytes | None:
        with self._lock:
            self._purge()
            job = self._owned(job_id, session)
            if job is None or job["status"] not in {"running", "done"}:
                return None
            return job["images"].get(name)

    def delete(self, job_id: str, session: str) -> bool:
        with self._lock:
            job = self._owned(job_id, session)
            if job is None:
                return False
            job["cancel"] = True
            self._release_held(job)
            del self._jobs[job_id]
            logger.info("job %s deleted", job_id[:8])
            return True

    def cancel(self, job_id: str, session: str) -> bool:
        with self._lock:
            job = self._owned(job_id, session)
            if job is None:
                return False
            job["cancel"] = True
            if job["status"] == "queued" and not job.get("dispatched"):
                self._release_held(job)
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["running_since"] = time.time()
                job["notify"].set()
            elif job["status"] not in _ACTIVE:
                self._release_held(job)
                job["result"] = None
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                if not job.get("running_since"):
                    job["running_since"] = time.time()
                job["notify"].set()
            logger.info("job %s cancel requested", job_id[:8])
            return True

    def _run(self, job_id: str, original: bytes, comparison: bytes, settings: Settings) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.get("cancel"):
                if job is not None:
                    self._release_held(job)
                    job["status"] = "cancelled"
                    job["stage"] = "cancelled"
                    job["images"] = {}
                    job["result"] = None
                    if not job.get("running_since"):
                        job["running_since"] = time.time()
                    job["notify"].set()
                aborted = True
            else:
                job["status"] = "running"
                aborted = False
        if aborted:
            self._pump()
            return

        def progress(stage: str, percent: int) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.get("cancel"):
                    raise CompareCancelled()
                job["status"] = "running"
                job["stage"] = stage
                job["percent"] = percent
                job["notify"].set()

        started_at = time.time()
        try:
            passes = ["fast"] if settings.working == "fast" else ["fast", settings.working]
            for index, size in enumerate(passes):
                final = index == len(passes) - 1
                result = compare(original, comparison, replace(settings, working=size), progress)
                images = _encode(result, include_crops=final)
                region_count = len(result.regions)
                payload = _payload(result, replace(settings, working=size))
                payload["preview"] = not final
                del result
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is None or job.get("cancel"):
                        raise CompareCancelled()
                    job["images"] = images
                    job["result"] = payload
                    if final:
                        job["status"] = "done"
                        job["stage"] = "done"
                        job["percent"] = 100
                    else:
                        job["status"] = "running"
                        job["stage"] = "preview"
                        job["percent"] = 55
                    job["notify"].set()
                    self._evict(keep=job_id)
                logger.info(
                    "job %s stage=%s regions=%s",
                    job_id[:8],
                    "done" if final else "preview",
                    region_count,
                )
            del original, comparison
        except CompareCancelled:
            self._wipe(job_id, "cancelled")
            logger.info("job %s stage=cancelled", job_id[:8])
        except ImageRejected as exc:
            logger.info("job %s rejected (%s)", job_id[:8], type(exc).__name__)
            _count("rejected")
            self._fail(
                job_id,
                "rejected",
                FILE_REJECTED,
            )
        except Exception as exc:
            logger.error("job %s failed (%s)", job_id[:8], type(exc).__name__)
            self._fail(job_id, "failed", "Comparison failed. Try again with different photos.")
        finally:
            _record_duration(started_at)
            self._pump()

    def rerun(self, job_id: str, session: str, settings: Settings, client_ip: str) -> dict | None:
        with self._lock:
            job = self._owned(job_id, session)
            if job is None or job["status"] in _ACTIVE:
                return None
            if not job.get("original_bytes") or not job.get("comparison_bytes"):
                return None
            self._require(session, client_ip, 1, 0)
            job["cancel"] = False
            job["dispatched"] = False
            job["status"] = "queued"
            job["stage"] = "queued"
            job["percent"] = 0
            job["error"] = None
            job["result"] = None
            job["images"] = {}
            job["settings"] = settings
            job["client_ip"] = client_ip
            job["running_since"] = None
            job["notify"].set()
        self._pump()
        return self.get(job_id, session)

    def wait_update(self, job_id: str, session: str, timeout: float) -> None:
        with self._lock:
            job = self._owned(job_id, session)
            if job is None:
                return
            event = job["notify"]
            event.clear()
        event.wait(timeout)

    def _make(self, original: bytes, comparison: bytes, settings: Settings, session: str, client_ip: str, original_key: int) -> dict:
        _count("started")
        return {
            "id": uuid.uuid4().hex,
            "session": session,
            "client_ip": client_ip,
            "status": "queued",
            "stage": "queued",
            "percent": 0,
            "error": None,
            "result": None,
            "images": {},
            "original_bytes": original,
            "original_key": original_key,
            "comparison_bytes": comparison,
            "settings": settings,
            "cancel": False,
            "dispatched": False,
            "notify": threading.Event(),
            "created": time.time(),
            "running_since": None,
        }

    def _require(self, session: str, client_ip: str, count: int, extra_bytes: int, record: bool = True) -> None:
        self._make_room(extra_bytes)
        active = [job for job in self._jobs.values() if job["status"] in _ACTIVE]
        session_count = sum(1 for job in active if job["session"] == session)
        address_count = sum(1 for job in active if job.get("client_ip") == client_ip)
        if (
            len(active) + count > GLOBAL_CAP
            or session_count + count > SESSION_CAP
            or address_count + count > ADDRESS_CAP
            or self._stored_bytes() + extra_bytes > self.max_stored_bytes
        ):
            if record:
                _count("busy")
            raise Busy()

    def _make_room(self, extra: int) -> None:
        while self._stored_bytes() + extra > self.max_stored_bytes:
            candidates = [job for job in self._jobs.values() if job["status"] not in _ACTIVE]
            if not candidates:
                return
            oldest = min(candidates, key=lambda job: job.get("running_since") or job["created"])
            del self._jobs[oldest["id"]]

    def _release_held(self, job: dict) -> None:
        job["comparison_bytes"] = None
        job["original_bytes"] = None
        job["images"] = {}

    def _pump(self) -> None:
        launch: list[tuple[str, bytes, bytes, Settings]] = []
        with self._lock:
            inflight = sum(1 for job in self._jobs.values() if job.get("dispatched") and job["status"] in _ACTIVE)
            for job in self._jobs.values():
                if inflight >= self.max_concurrent:
                    break
                if job["status"] != "queued" or job.get("cancel") or job.get("dispatched"):
                    continue
                original = job.get("original_bytes")
                comparison = job.get("comparison_bytes")
                if not original or not comparison:
                    continue
                job["dispatched"] = True
                job["running_since"] = time.time()
                inflight += 1
                launch.append((job["id"], original, comparison, job["settings"]))
        for job_id, original, comparison, settings in launch:
            threading.Thread(
                target=self._run,
                args=(job_id, original, comparison, settings),
                daemon=True,
                name=f"photodiff-{job_id[:8]}",
            ).start()

    def _stored_bytes(self) -> int:
        total = 0
        seen: set[int] = set()
        for job in self._jobs.values():
            total += sum(len(value) for value in job["images"].values())
            original = job.get("original_bytes")
            key = job.get("original_key")
            if original and key not in seen:
                seen.add(key)
                total += len(original)
            comparison = job.get("comparison_bytes")
            if comparison:
                total += len(comparison)
        return total

    def _evict(self, keep: str | None = None) -> None:
        while self._stored_bytes() > self.max_stored_bytes:
            candidates = [
                job
                for job in self._jobs.values()
                if job["id"] != keep and job["status"] not in {"queued", "running"}
            ]
            if not candidates:
                return
            oldest = min(candidates, key=lambda job: job["created"])
            del self._jobs[oldest["id"]]

    def _owned(self, job_id: str, session: str) -> dict | None:
        job = self._jobs.get(job_id)
        stored = (job or {}).get("session") or ""
        if job is None or len(stored) != len(session) or not hmac.compare_digest(stored, session):
            return None
        return job

    def _wipe(self, job_id: str, status: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            self._release_held(job)
            job["result"] = None
            job["status"] = status
            job["stage"] = status
            job["percent"] = 0
            if "notify" in job:
                job["notify"].set()

    def _fail(self, job_id: str, code: str, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "error"
            job["stage"] = "error"
            job["error"] = {"code": code, "message": message}
            job["notify"].set()

    def _purge(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        stale = [
            job_id
            for job_id, job in self._jobs.items()
            if job["status"] in {"done", "error", "cancelled"} and job.get("running_since") is not None and job["running_since"] < cutoff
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


def _encode(result: CompareResult, include_crops: bool = True) -> dict[str, bytes]:
    images = {
        "original.webp": _webp(result.original_rgb),
        "comparison.webp": _webp(result.aligned_rgb),
        "overlay.webp": _webp(result.overlay_rgb),
        "heatmap.webp": _webp(result.heatmap_rgb),
    }
    if include_crops:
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
            "transform": result.alignment.transform,
        },
        "changed_percent": result.changed_percent,
        "ssim": result.ssim,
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
            "alignment_mode": settings.alignment_mode,
            "noise": settings.noise,
            "edge_tolerance": settings.edge_tolerance,
        },
    }
