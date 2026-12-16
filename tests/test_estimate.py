from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from novel_tts.platform import audio

BOOK_ID = "bk_pytest_estimate"
CHAPTERS = [
    {
        "index": 0,
        "title": "第一章 预估",
        "sentences": ["天黑了下来。", "风从山谷里吹过，带着湿气。", "他握紧了手里的剑！"],
    },
    {
        "index": 1,
        "title": "第二章 预估",
        "sentences": ["城门在身后缓缓关上。", "远处传来一声钟响。"],
    },
]

needs_ffmpeg = pytest.mark.skipif(
    not audio.ffmpeg_available(), reason="需要 ffmpeg 编码朗读数据"
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def voice_id(client: TestClient) -> str:
    voices = client.get("/api/v1/voices").json()["voices"]
    assert voices
    return voices[0]["voice_id"]


def _register(client: TestClient) -> dict:
    resp = client.put(
        f"/api/v1/reader/books/{BOOK_ID}",
        json={"name": "pytest 预估", "total": len(CHAPTERS), "chapters": CHAPTERS},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _wait_job(client: TestClient, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{BOOK_ID}/status").json()
        job = status.get("job") or {}
        last = job
        if job.get("status") not in {"running", "queued"}:
            return status
        time.sleep(0.15)
    raise AssertionError(f"任务超时: {last}")


def test_voice_evaluate_api_runs_simple_probe(client: TestClient, voice_id: str) -> None:
    resp = client.post(
        f"/api/v1/voices/{voice_id}/evaluate",
        json={"engine": "mock", "speed": 1.0, "profile": "wav", "force": True},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["calibrated"] is True
    assert data["timing_calibrated"] is True
    assert data["samples"] >= 1
    assert data["timing_samples"] >= 1
    assert data["audio_sec_per_char"] > 0
    assert data["rtf"] > 0
    assert data["bytes_per_audio_sec"] > 0


def test_estimate_returns_chapter_and_book_pending(client: TestClient, voice_id: str) -> None:
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")
    _register(client)
    resp = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/estimate",
        params={
            "voice_id": voice_id,
            "engine": "mock",
            "speed": 1.0,
            "profile": "opus-24",
            "chapter": 0,
            "probe": "false",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["chapter"]["index"] == 0
    assert data["chapter"]["pending"]["chunks"] == 1
    assert data["chapter"]["pending"]["chars"] > 0
    assert data["chapter"]["pending"]["estimated_ms"] > 0
    assert data["chapter"]["pending"]["estimated_bytes"] > 0
    assert data["book"]["pending"]["chunks"] == 2
    assert data["book"]["pending"]["chars"] == sum(
        len(s) for chapter in CHAPTERS for s in chapter["sentences"]
    )
    assert data["book"]["pending"]["estimated_ms"] > data["chapter"]["pending"]["estimated_ms"]
    assert data["book"]["pending"]["estimated_bytes"] > data["chapter"]["pending"]["estimated_bytes"]
    assert data["profile"]["id"] == "opus-24"
    assert data["calibration"]["calibrating"] is False


def test_bad_voice_estimate_is_404(client: TestClient) -> None:
    _register(client)
    resp = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/estimate",
        params={"voice_id": "v_not_exists", "probe": "false"},
    )
    assert resp.status_code == 404


@needs_ffmpeg
def test_real_synthesis_updates_estimate(client: TestClient, voice_id: str) -> None:
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")
    _register(client)
    speed = 1.37
    before = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/estimate",
        params={
            "voice_id": voice_id,
            "engine": "mock",
            "speed": speed,
            "profile": "opus-24",
            "chapter": 0,
            "probe": "false",
        },
    )
    assert before.status_code == 200, before.text
    assert before.json()["book"]["pending"]["chunks"] == 2

    job = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/job",
        json={
            "voice_id": voice_id,
            "engine": "mock",
            "speed": speed,
            "profile": "opus-24",
        },
    )
    assert job.status_code == 200, job.text
    status = _wait_job(client)
    assert status["job"]["status"] == "done"

    manifest = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest",
        params={"voice": f"{voice_id}-s0137"},
    ).json()
    assert manifest["chars"] > 0
    assert manifest["elapsed_ms"] >= 0
    assert manifest["cached"] is False

    after = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/estimate",
        params={
            "voice_id": voice_id,
            "engine": "mock",
            "speed": speed,
            "profile": "opus-24",
            "chapter": 0,
            "probe": "false",
        },
    )
    assert after.status_code == 200, after.text
    data = after.json()
    assert data["book"]["pending"]["chunks"] == 0
    assert data["chapter"]["pending"]["chunks"] == 0
    assert data["calibration"]["calibrated"] is True
    assert data["calibration"]["timing_calibrated"] is True
    assert data["calibration"]["samples"] >= 2
    assert data["calibration"]["source"] in {"real", "mixed"}

    overwrite = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/estimate",
        params={
            "voice_id": voice_id,
            "engine": "mock",
            "speed": speed,
            "profile": "opus-24",
            "chapter": 0,
            "overwrite": "true",
            "probe": "false",
        },
    ).json()
    assert overwrite["book"]["pending"]["chunks"] == 2
    assert overwrite["chapter"]["pending"]["chunks"] == 1
