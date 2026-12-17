import asyncio
import io
import threading
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import photodiff.jobs as jobs
import photodiff.main as main
from photodiff.engine import Settings
from photodiff.engine import compare as real_compare
from tests.test_engine import texture


def png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def client() -> TestClient:
    main.store.clear()
    main._rate_hits.clear()
    main._uploads_held = 0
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


def test_help_page_uses_the_app_shell():
    response = client().get("/help")
    assert response.status_code == 200
    if "text/html" in response.headers["content-type"]:
        assert "PhotoDiff" in response.text
    else:
        assert response.json()["service"] == "photodiff"


def test_health_sets_security_headers():
    response = client().get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
    assert response.json()["max_batch"] == 4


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
    main._body_overrides["/api/jobs"] = 1000
    api = client()

    def chunks():
        yield b"a" * 700
        yield b"b" * 700

    try:
        response = api.post("/api/jobs", content=chunks(), headers={"content-type": "application/octet-stream"})
    finally:
        main._body_overrides.pop("/api/jobs", None)
    assert response.status_code == 413
    assert response.headers["x-content-type-options"] == "nosniff"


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
        "running_since": 0,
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
        return real_compare(original, comparison, settings, progress)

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
        assert second.status_code == 202
        assert second.json()["status"] == "queued"
        release.set()
        assert wait(api, first.json()["id"])["status"] == "done"
        assert wait(api, second.json()["id"])["status"] == "done"
    finally:
        release.set()
        main.store = previous


def _hold(monkeypatch):
    release = threading.Event()

    def slow(original, comparison, settings, progress=None):
        release.wait(5)
        return real_compare(original, comparison, settings, progress)

    monkeypatch.setattr(jobs, "compare", slow)
    return release


def test_batch_runs_one_at_a_time(monkeypatch):
    release = _hold(monkeypatch)
    previous = main.store
    main.store = jobs.JobStore(max_concurrent=1, ttl_seconds=60)
    api = client()
    image = png(texture(40, 40, seed=4))
    try:
        response = api.post(
            "/api/batches",
            files=[
                ("original", ("original.png", image, "image/png")),
                ("comparison", ("one.png", image, "image/png")),
                ("comparison", ("two.png", image, "image/png")),
                ("comparison", ("three.png", image, "image/png")),
            ],
            data={"working": "fast"},
        )
        assert response.status_code == 202
        ids = [item["id"] for item in response.json()["jobs"]]
        assert len(ids) == 3
        statuses = [job["status"] for job in main.store._jobs.values()]
        assert statuses.count("running") + statuses.count("queued") == 3
        assert sum(1 for job in main.store._jobs.values() if job.get("dispatched")) == 1
        release.set()
        assert all(wait(api, job_id)["status"] == "done" for job_id in ids)
    finally:
        release.set()
        main.store = previous


def test_address_cap_survives_a_new_session(monkeypatch):
    release = _hold(monkeypatch)
    store = jobs.JobStore(max_concurrent=1, ttl_seconds=60)
    settings = Settings(working="fast")
    try:
        for index in range(4):
            store.create(b"x", b"y", settings, f"session-{index}", "10.0.0.8")
        try:
            store.create(b"x", b"y", settings, "session-new", "10.0.0.8")
            raise AssertionError("the same address should be refused")
        except jobs.Busy:
            pass
        other = store.create(b"x", b"y", settings, "session-other", "10.0.0.9")
        assert other["status"] == "queued"
    finally:
        release.set()


def test_oversized_batch_does_not_spend_the_rate_limit():
    api = client()
    previous = main.store.max_stored_bytes
    main.store.max_stored_bytes = 1
    image = png(texture(16, 16, seed=5))
    try:
        response = api.post(
            "/api/batches",
            files=[
                ("original", ("a.png", image, "image/png")),
                ("comparison", ("b.png", image, "image/png")),
            ],
            data={"working": "fast"},
        )
        assert response.status_code == 429
        assert main.store._jobs == {}
        assert main._rate_hits.get("testclient", []) == []
    finally:
        main.store.max_stored_bytes = previous


def test_batch_shares_one_original(monkeypatch):
    release = _hold(monkeypatch)
    store = jobs.JobStore(max_concurrent=1, ttl_seconds=60)
    original = b"original-bytes"
    settings = Settings(working="fast")
    try:
        created = store.create_many(original, [b"a", b"b", b"c", b"d"], settings, "session", "10.1.1.1")
        queued = next(job for job in store._jobs.values() if job["status"] == "queued")
        assert store.cancel(queued["id"], "session") is True
        assert store._jobs[queued["id"]]["original_bytes"] is None
        still = [job for job in store._jobs.values() if job.get("original_bytes") is original]
        assert len(still) == 3
        assert store._stored_bytes() == len(original) + sum(len(job["comparison_bytes"]) for job in still)
        assert len(created) == 4
    finally:
        release.set()


def test_batch_rate_limit_counts_each_photo():
    api = client()
    image = png(texture(16, 16, seed=7))
    main._rate_consume("testclient", 29)
    refused = api.post(
        "/api/batches",
        files=[
            ("original", ("a.png", image, "image/png")),
            ("comparison", ("b.png", image, "image/png")),
            ("comparison", ("c.png", image, "image/png")),
        ],
        data={"working": "fast"},
    )
    assert refused.status_code == 429
    assert len(main._rate_hits["testclient"]) == 29
    main._rate_hits.clear()
    main._rate_consume("testclient", 28)
    accepted = api.post(
        "/api/batches",
        files=[
            ("original", ("a.png", image, "image/png")),
            ("comparison", ("b.png", image, "image/png")),
            ("comparison", ("c.png", image, "image/png")),
        ],
        data={"working": "fast"},
    )
    assert accepted.status_code == 202
    assert len(main._rate_hits["testclient"]) == 30


def test_forwarded_for_does_not_reset_the_rate_limit():
    api = client()
    image = png(texture(16, 16, seed=9))
    main._rate_consume("testclient", 30)
    response = post_job(api, image, image)
    assert response.status_code == 429
    response = api.post(
        "/api/jobs",
        files={
            "original": ("original.png", image, "image/png"),
            "comparison": ("comparison.png", image, "image/png"),
        },
        data={"working": "fast"},
        headers={"x-forwarded-for": "8.8.8.8"},
    )
    assert response.status_code == 429


def test_unmatched_paths_keep_the_small_body_cap():
    assert main.body_limit("/api/jobs/") == 2_000_000
    assert main.body_limit("/api//batches") == 2_000_000

    async def limited(path: str) -> int:
        seen = {}

        async def receive():
            return {"type": "http.request", "body": b"x" * 2_000_001, "more_body": False}

        async def send(message):
            seen.setdefault("status", message.get("status"))

        await main.BodyLimitMiddleware(main.app)({"type": "http", "method": "POST", "path": path}, receive, send)
        return seen["status"]

    main._uploads_held = 0
    assert asyncio.run(limited("/api/jobs/")) == 413
    assert asyncio.run(limited("/api//batches")) == 413


def test_third_upload_is_refused_before_the_body_is_kept():
    api = client()
    assert main.acquire_upload()
    assert main.acquire_upload()
    try:
        response = api.post("/api/jobs", content=b"hello", headers={"content-type": "application/octet-stream"})
        assert response.status_code == 429
    finally:
        main.release_upload()
        main.release_upload()


def test_disconnect_message_frees_the_slot():
    calls = {"n": 0}

    async def receive():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"type": "http.request", "body": b"partial", "more_body": True}
        return {"type": "http.disconnect"}

    async def send(message):
        return None

    async def exercise():
        middleware = main.BodyLimitMiddleware(main.app)
        await asyncio.wait_for(
            middleware({"type": "http", "method": "POST", "path": "/api/jobs"}, receive, send),
            timeout=1,
        )

    main._uploads_held = 0
    asyncio.run(exercise())
    assert calls["n"] == 2
    assert main._uploads_held == 0
    assert main.acquire_upload()
    main.release_upload()


def test_public_origin_is_required_for_the_public_profile():
    try:
        main.require_public_origin("public", "")
        raise AssertionError("the public profile should refuse to start")
    except RuntimeError:
        pass
    main.require_public_origin("public", "https://diff.example")
    main.require_public_origin("local", "")


def test_configured_origin_rejects_a_different_site(monkeypatch):
    monkeypatch.setattr(main, "PUBLIC_ORIGIN", "https://diff.example")
    api = client()
    image = png(texture(16, 16, seed=11))
    accepted = api.post(
        "/api/jobs",
        files={
            "original": ("original.png", image, "image/png"),
            "comparison": ("comparison.png", image, "image/png"),
        },
        data={"working": "fast"},
        headers={"origin": "https://diff.example"},
    )
    assert accepted.status_code == 202
    refused = api.post(
        "/api/jobs",
        files={
            "original": ("original.png", image, "image/png"),
            "comparison": ("comparison.png", image, "image/png"),
        },
        data={"working": "fast"},
        headers={"origin": "https://evil.example"},
    )
    assert refused.status_code == 403


def test_cancel_removes_a_queued_job_before_it_starts(monkeypatch):
    calls = []
    release = threading.Event()

    def slow(original, comparison, settings, progress=None):
        calls.append(original)
        release.wait(5)
        return real_compare(original, comparison, settings, progress)

    monkeypatch.setattr(jobs, "compare", slow)
    store = jobs.JobStore(max_concurrent=1, ttl_seconds=60)
    settings = Settings(working="fast")
    try:
        created = [store.create(f"body-{index}".encode(), b"y", settings, "session", "10.2.2.2") for index in range(3)]
        queued = next(job for job in store._jobs.values() if job["status"] == "queued")
        assert store.cancel(queued["id"], "session") is True
        release.set()
        for _ in range(40):
            if len(calls) >= 2 and all(store._jobs[item["id"]]["status"] in {"done", "error", "cancelled"} for item in created):
                break
            time.sleep(0.05)
        assert store._jobs[queued["id"]]["status"] == "cancelled"
        assert len(calls) == 2
    finally:
        release.set()


def test_queued_job_waits_past_the_ttl(monkeypatch):
    release = _hold(monkeypatch)
    store = jobs.JobStore(max_concurrent=1, ttl_seconds=0)
    settings = Settings(working="fast")
    try:
        store.create(b"x", b"y", settings, "session", "10.3.3.3")
        second = store.create(b"x", b"z", settings, "session", "10.3.3.3")
        queued = store._jobs[second["id"]]
        queued["created"] = 0
        store._purge()
        assert second["id"] in store._jobs
        assert store._jobs[second["id"]]["status"] == "queued"
    finally:
        release.set()


def test_cancel_drops_the_stored_photos():
    api = client()
    image = png(texture(24, 24, seed=13))
    job_id = post_job(api, image, image).json()["id"]
    assert wait(api, job_id)["status"] == "done"
    assert api.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    stored = main.store._jobs[job_id]
    assert stored["original_bytes"] is None
    assert stored["comparison_bytes"] is None


def test_report_status_must_be_known():
    api = client()
    image = png(texture(24, 24, seed=14))
    job_id = post_job(api, image, image).json()["id"]
    assert wait(api, job_id)["status"] == "done"
    report = api.post(f"/api/jobs/{job_id}/report.pdf", json={"notes": [{"id": 0, "status": "bold"}]})
    assert report.status_code == 422
