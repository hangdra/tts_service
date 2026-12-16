from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from novel_tts.platform import audio


@pytest.fixture(scope="session")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def first_voice(client: TestClient) -> dict:
    voices = client.get("/api/v1/voices").json()
    assert voices["count"] >= 1
    return voices["voices"][0]


def test_health(client: TestClient) -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["voices"] >= 1


def test_system_info_has_no_c_paths(client: TestClient) -> None:
    info = client.get("/api/v1/system/info").json()
    assert info["strict_no_c"] is True
    assert info["c_drive_paths"] == []
    assert info["engines"][0]["name"] == "mock"
    assert info["preset_pool"] >= 1


def test_random_candidates_and_save(client: TestClient) -> None:
    resp = client.post("/api/v1/voices/random", json={"attrs": {"gender": "male"}, "seed": 42, "count": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["candidates"]) == 2
    candidate = data["candidates"][0]
    audio = client.get(candidate["preview_url"])
    assert audio.status_code == 200
    assert audio.headers["content-type"].startswith("audio/")

    saved = client.post(
        "/api/v1/voices",
        json={"candidate_id": candidate["candidate_id"], "name": "测试-随机音色", "consent": {"type": "synthetic"}},
    )
    assert saved.status_code == 200, saved.text
    voice = saved.json()["voice"]
    assert voice["source"] == "random"
    assert voice["name"] == "测试-随机音色"

    deleted = client.delete(f"/api/v1/voices/{voice['voice_id']}")
    assert deleted.status_code == 200


@pytest.mark.skipif(not audio.ffmpeg_available(), reason="需要 ffmpeg 转码")
def test_studio_candidate_preview_formats(client: TestClient) -> None:
    resp = client.post("/api/v1/voices/random", json={"attrs": {"gender": "male"}, "seed": 7, "count": 1})
    assert resp.status_code == 200
    candidate = resp.json()["candidates"][0]
    expected = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "opus": "audio/ogg",
        "flac": "audio/flac",
        "aac": "audio/mp4",
    }
    for fmt, media in expected.items():
        audio_resp = client.get(candidate["preview_url"], params={"format": fmt})
        assert audio_resp.status_code == 200, (fmt, audio_resp.text)
        assert audio_resp.headers["content-type"].startswith(media), (fmt, audio_resp.headers["content-type"])
        assert len(audio_resp.content) > 0


def test_preview_voice(client: TestClient, first_voice: dict) -> None:
    resp = client.post(f"/api/v1/voices/{first_voice['voice_id']}/preview", json={"text": "你好，世界。"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/")
    assert len(resp.content) > 2000
    assert resp.content[:4] == b"RIFF"
    assert resp.headers["x-tts-engine"] == "mock"


def test_openai_speech(client: TestClient, first_voice: dict) -> None:
    resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "novel-tts",
            "input": "他重新拾起那柄重剑，抬头看了看天。",
            "voice": first_voice["voice_id"],
            "response_format": "wav",
            "speed": 1.0,
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.content[:4] == b"RIFF"
    assert resp.headers["x-tts-engine"] == "mock"
    assert resp.headers["x-ai-generated"] == "true"


def test_tts_timing_header(client: TestClient, first_voice: dict) -> None:
    import json

    resp = client.post(
        "/api/v1/tts",
        json={"text": "计时测试。", "voice_id": first_voice["voice_id"], "format": "wav", "cache": False},
    )
    assert resp.status_code == 200, resp.text
    timing = json.loads(resp.headers["x-tts-timing"])
    assert "engine_ms" in timing
    assert "http_ms" in timing
    assert "encode_ms" in timing
    assert timing["http_ms"] >= 0


def test_openai_speech_mp3(client: TestClient, first_voice: dict) -> None:
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "编码测试。", "voice": first_voice["voice_id"], "response_format": "mp3"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "audio/mpeg"
    assert len(resp.content) > 1000


def test_custom_tts_pcm(client: TestClient, first_voice: dict) -> None:
    resp = client.post(
        "/api/v1/tts",
        json={"text": "短句测试。", "voice_id": first_voice["voice_id"], "format": "pcm"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/L16")
    assert len(resp.content) % 2 == 0


def test_text_too_long(client: TestClient) -> None:
    resp = client.post("/v1/audio/speech", json={"input": "字" * 5000})
    assert resp.status_code == 413


def test_record_upload_rejects_empty(client: TestClient) -> None:
    resp = client.post("/api/v1/voices/record", files={"audio": ("x.webm", b"")}, data={"prompt_text": ""})
    assert resp.status_code == 400


def test_voice_export_import(client: TestClient, first_voice: dict) -> None:
    blob = client.get(f"/api/v1/voices/{first_voice['voice_id']}/export")
    assert blob.status_code == 200
    assert blob.headers["content-type"] == "application/zip"
    imported = client.post("/api/v1/voices/import", files={"file": ("v.zip", blob.content, "application/zip")})
    assert imported.status_code == 200, imported.text
    assert imported.json()["voice"]["voice_id"] != first_voice["voice_id"]


def test_main_service_does_not_import_torch() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    code = "import sys; import novel_tts.api.app; assert 'torch' not in sys.modules, 'torch leaked into main service'"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
