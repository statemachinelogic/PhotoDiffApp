import io
import threading
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import photodiff.jobs as jobs
import photodiff.main as main
from photodiff.engine import compare as real_compare
from tests.test_engine import texture


def png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def client() -> TestClient:
    main.store.clear()
    return TestClient(main.app)


def post_job(api: TestClient, original: bytes, comparison: bytes, **fields):
    data = {"sensitivity": "60", "ignore_lighting": "true", "working": "fast", "allow_unaligned": "false", "exclude": "[]"}
    data.update(fields)
    return api.post(
        "/api/jobs",
        files={
            "original": ("original.png", original, "image/png"),
            "comparison": ("comparison.png", comparison, "image/png"),
        },
        data=data,
    )


def wait(api: TestClient, job_id: str) -> dict:
    for _ in range(80):
        body = api.get(f"/api/jobs/{job_id}").json()
        if body["status"] in {"done", "error", "cancelled"}:
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health_sets_security_headers():
    response = client().get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"


def test_compare_job_returns_overlay_and_pdf():
    original = texture(160, 160, seed=8)
    comparison = original.copy()
    comparison[40:90, 50:110] = (8, 8, 8)
    api = client()
    created = post_job(api, png(original), png(comparison))
    assert created.status_code == 202
    job_id = created.json()["id"]
    finished = wait(api, job_id)
    assert finished["status"] == "done"
    assert finished["result"]["alignment"]["applied"] is True
    assert finished["result"]["differences"]
    overlay = api.get(f"/api/jobs/{job_id}/overlay.webp")
    assert overlay.status_code == 200
    assert overlay.headers["content-type"] == "image/webp"
    assert overlay.headers["cache-control"] == "no-store"
    region_id = finished["result"]["differences"][0]["id"]
    crop = api.get(f"/api/jobs/{job_id}/crops/{region_id}.webp")
    assert crop.status_code == 200
    report = api.post(
        f"/api/jobs/{job_id}/report.pdf",
        json={"name": "Ada", "image_name": "Door", "summary": "Scratch on the rail", "location": "Lab"},
    )
    assert report.status_code == 200
    assert report.content.startswith(b"%PDF")


def test_text_upload_finishes_as_rejected():
    api = client()
    created = post_job(api, b"hello", png(texture(40, 40, seed=1)))
    assert created.status_code == 202
    finished = wait(api, created.json()["id"])
    assert finished["status"] == "error"
    assert finished["error"]["code"] == "rejected"


def test_session_cookie_gates_the_job_and_delete_clears_it():
    api = client()
    image = png(texture(64, 64, seed=3))
    created = post_job(api, image, image)
    job_id = created.json()["id"]
    assert wait(api, job_id)["status"] == "done"
    outsider = TestClient(main.app)
    assert outsider.get(f"/api/jobs/{job_id}").status_code == 404
    assert outsider.get(f"/api/jobs/{job_id}/original.webp").status_code == 404
    assert api.delete(f"/api/jobs/{job_id}").status_code == 204
    assert api.get(f"/api/jobs/{job_id}").status_code == 404
    assert api.get(f"/api/jobs/{job_id}/original.webp").status_code == 404


def test_balanced_runs_a_fast_preview_first(monkeypatch):
    calls = []
    real = jobs.compare

    def wrapped(original, comparison, settings, progress=None):
        calls.append(settings.working)
        return real(original, comparison, settings, progress)

    monkeypatch.setattr(jobs, "compare", wrapped)
    api = client()
    image = png(texture(48, 48, seed=4))
    created = post_job(api, image, image, working="balanced")
    finished = wait(api, created.json()["id"])
    assert calls[0] == "fast"
    assert calls[-1] == "balanced"
    assert finished["status"] == "done"
    assert finished["result"]["preview"] is False


def test_cancel_clears_images(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow(original, comparison, settings, progress=None):
        started.set()
        assert release.wait(5)
        return real_compare(original, comparison, settings, progress)

    monkeypatch.setattr(jobs, "compare", slow)
    api = client()
    image = png(texture(40, 40, seed=5))
    created = post_job(api, image, image)
    job_id = created.json()["id"]
    assert started.wait(2)
    cancelled = api.post(f"/api/jobs/{job_id}/cancel")
    assert cancelled.status_code == 200
    release.set()
    finished = wait(api, job_id)
    assert finished["status"] == "cancelled"
    assert api.get(f"/api/jobs/{job_id}/overlay.webp").status_code == 404


def test_chunked_body_over_the_cap_is_rejected():
    previous = main.BODY_LIMIT["max"]
    main.BODY_LIMIT["max"] = 1000
    api = client()

    def chunks():
        yield b"a" * 700
        yield b"b" * 700

    try:
        response = api.post("/api/jobs", content=chunks(), headers={"content-type": "application/octet-stream"})
    finally:
        main.BODY_LIMIT["max"] = previous
    assert response.status_code == 413


def test_bad_exclude_is_400():
    api = client()
    image = png(texture(32, 32, seed=6))
    missing = post_job(api, image, image, exclude='[{"x": 0.1}]')
    assert missing.status_code == 400
    nan = post_job(api, image, image, exclude='[{"x": NaN, "y": 0, "width": 0.1, "height": 0.1}]')
    assert nan.status_code == 400


def test_tiff_is_rejected_and_heic_brand_is_not_a_generic_decode():
    api = client()
    tiff = io.BytesIO()
    Image.fromarray(texture(16, 16, seed=7)).save(tiff, format="TIFF")
    created = post_job(api, tiff.getvalue(), png(texture(16, 16, seed=7)))
    finished = wait(api, created.json()["id"])
    assert finished["status"] == "error"
    assert finished["error"]["code"] == "rejected"
    heic = b"\x00\x00\x00\x18ftypheic" + b"\x00" * 32
    created = post_job(api, heic, png(texture(16, 16, seed=8)))
    finished = wait(api, created.json()["id"])
    assert finished["status"] == "error"
    avif = b"\x00\x00\x00\x18ftypavif" + b"\x00" * 32
    created = post_job(api, avif, png(texture(16, 16, seed=9)))
    finished = wait(api, created.json()["id"])
    assert finished["error"]["code"] == "rejected"


def test_sse_emits_a_terminal_event():
    api = client()
    image = png(texture(40, 40, seed=10))
    job_id = post_job(api, image, image).json()["id"]
    with api.stream("GET", f"/api/jobs/{job_id}/events") as response:
        body = "".join(response.iter_text())
    assert "data: " in body
    assert '"status": "done"' in body or '"status":"done"' in body


def test_pdf_accepts_a_non_latin_name():
    api = client()
    image = png(texture(40, 40, seed=12))
    job_id = post_job(api, image, image).json()["id"]
    assert wait(api, job_id)["status"] == "done"
    report = api.post(f"/api/jobs/{job_id}/report.pdf", json={"name": "José Álvarez", "summary": "東京"})
    assert report.status_code == 200
    assert report.content.startswith(b"%PDF")


def test_cancelled_jobs_are_purged():
    store = jobs.JobStore(ttl_seconds=0)
    store._jobs["abc"] = {
        "id": "abc",
        "session": "session-token-value-123456",
        "status": "cancelled",
        "stage": "cancelled",
        "percent": 0,
        "error": None,
        "result": None,
        "images": {},
        "original_bytes": b"",
        "comparison_bytes": b"",
        "created": 0,
        "notify": threading.Event(),
    }
    assert store.get("abc", "session-token-value-123456") is None


def test_unknown_job_is_404():
    response = client().get("/api/jobs/missing")
    assert response.status_code == 404


def test_busy_queue_returns_429(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow(original, comparison, settings, progress=None):
        started.set()
        assert release.wait(5)
        return compare(original, comparison, settings, progress)

    monkeypatch.setattr(jobs, "compare", slow)
    previous = main.store
    main.store = jobs.JobStore(max_concurrent=1, ttl_seconds=60)
    api = TestClient(main.app)
    image = png(texture(48, 48, seed=2))
    try:
        first = post_job(api, image, image)
        assert first.status_code == 202
        assert started.wait(2)
        second = post_job(api, image, image)
        assert second.status_code == 429
        assert second.json()["detail"]["code"] == "busy"
        release.set()
        wait(api, first.json()["id"])
    finally:
        release.set()
        main.store = previous
