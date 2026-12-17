from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from novel_tts.services import quality, synth as synth_service


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def voice(client: TestClient) -> dict:
    return client.get("/api/v1/voices").json()["voices"][0]


def _cache_entries(client: TestClient, text: str, voice_id: str) -> list[dict]:
    resp = client.get(
        "/api/tts/cache",
        params={"text": text, "voice_id": voice_id},
    )
    assert resp.status_code == 200, resp.text
    return [row for row in resp.json()["entries"] if row["voice_id"] == voice_id]


def test_tts_cache_hit_and_regenerate_replaces_atomically(
    client: TestClient, voice: dict
) -> None:
    text = "缓存命中与原子替换测试。"
    voice_id = voice["voice_id"]
    first = client.post(
        "/api/v1/tts",
        json={"text": text, "voice_id": voice_id, "format": "wav"},
    )
    assert first.status_code == 200, first.text
    assert first.headers["x-tts-cache"] == "MISS"
    assert first.headers["x-tts-sampling"]
    assert first.headers["x-tts-seed"] == "42"
    assert len(first.headers["x-tts-cache-key"]) == 64
    assert len(first.headers["x-tts-sentence-md5"]) == 32

    second = client.post(
        "/api/v1/tts",
        json={"text": text, "voice_id": voice_id, "format": "wav"},
    )
    assert second.status_code == 200
    assert second.headers["x-tts-cache"] == "HIT"

    rows = _cache_entries(client, text, voice_id)
    assert len(rows) == 1
    old = rows[0]
    assert old["status"] == "ready"
    old_version = old["version"]
    old_audio = Path(old["audio_path_abs"])
    assert old_audio.is_file()

    regenerated = client.post(
        "/api/tts/regenerate",
        json={"text": text, "voice_id": voice_id},
    )
    assert regenerated.status_code == 200, regenerated.text
    body = regenerated.json()
    assert body["status"] == "replaced"
    assert body["old_version"] == old_version
    assert body["new_version"] == old_version + 1
    assert body["cache_key"] == old["cache_key"]
    assert body["audio_path"].startswith("audio/")
    assert Path(body["audioPath"]).is_file()

    after = _cache_entries(client, text, voice_id)
    assert len(after) == 1
    assert after[0]["version"] == old_version + 1
    assert after[0]["audio_path"] == body["audio_path"]
    # 旧版本以 .v{old_version}.wav 留存，可人工 / 管理接口回滚
    snapshot = Path(body["audioPath"]).with_name(
        f"{Path(body['audioPath']).stem}.v{old_version}.wav"
    )
    assert snapshot.is_file()

    hit = client.post(
        "/api/tts/regenerate",
        json={"text": text, "voice_id": voice_id, "force": False},
    )
    assert hit.status_code == 200
    assert hit.json()["status"] == "hit"


def test_new_sampling_params_get_a_new_cache_key_and_preserve_old(
    client: TestClient, voice: dict
) -> None:
    text = "换采样参数重生成测试。"
    voice_id = voice["voice_id"]
    client.post("/api/v1/tts", json={"text": text, "voice_id": voice_id})
    before = _cache_entries(client, text, voice_id)
    assert len(before) == 1
    old_key = before[0]["cache_key"]

    resp = client.post(
        "/api/tts/regenerate",
        json={
            "text": text,
            "voice_id": voice_id,
            "sampling_params": {"seed": 43},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "created"
    assert body["cache_key"] != old_key
    assert body["sampling_params"]["seed"] == 43
    after = _cache_entries(client, text, voice_id)
    assert {row["cache_key"] for row in after} == {old_key, body["cache_key"]}


def test_tts_sampling_override_changes_cache_key(client: TestClient, voice: dict) -> None:
    text = "采样覆盖影响缓存键。"
    voice_id = voice["voice_id"]
    first = client.post("/api/v1/tts", json={"text": text, "voice_id": voice_id})
    second = client.post(
        "/api/v1/tts",
        json={
            "text": text,
            "voice_id": voice_id,
            "sampling_params": {"seed": 43, "temperature": 0.7},
        },
    )
    assert first.status_code == second.status_code == 200
    assert first.headers["x-tts-cache-key"] != second.headers["x-tts-cache-key"]
    assert second.headers["x-tts-seed"] == "43"
    assert '"temperature":0.7' in second.headers["x-tts-sampling"]
    assert len(_cache_entries(client, text, voice_id)) == 2


def test_regenerate_inherits_old_sampling_when_omitted(client: TestClient, voice: dict) -> None:
    text = "重新生成继承旧采样参数。"
    voice_id = voice["voice_id"]
    created = client.post(
        "/api/v1/tts",
        json={
            "text": text,
            "voice_id": voice_id,
            "sampling_params": {"seed": 43, "temperature": 0.7},
        },
    )
    assert created.status_code == 200
    old_key = created.headers["x-tts-cache-key"]
    resp = client.post(
        "/api/tts/regenerate",
        json={"text": text, "voice_id": voice_id},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["cache_key"] == old_key
    assert body["sampling_params"]["seed"] == 43
    assert body["sampling_params"]["temperature"] == 0.7
    assert body["status"] == "replaced"


def test_quality_failure_keeps_old_entry_intact(
    client: TestClient, voice: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "质检失败不能覆盖旧条目。"
    voice_id = voice["voice_id"]
    client.post("/api/v1/tts", json={"text": text, "voice_id": voice_id})
    before = _cache_entries(client, text, voice_id)
    assert before and before[0]["status"] == "ready"
    old_path = Path(before[0]["audio_path_abs"])
    old_bytes = old_path.read_bytes()
    old_version = before[0]["version"]

    def fail(*args, **kwargs):
        report = quality.QualityReport(ok=False, issues=["repetition_loop"])
        raise quality.QualityError("模拟检测到重复循环", report, text=text)

    # 已有条目会走 synthesize_sentences（复用原分句），模拟质检失败
    monkeypatch.setattr(synth_service, "synthesize_sentences", fail)
    resp = client.post(
        "/api/tts/regenerate",
        json={"text": text, "voice_id": voice_id, "force": True},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "failed"
    assert "repetition_loop" in body["issues"]
    assert body["old_entry_preserved"] is True
    assert old_path.is_file()
    assert old_path.read_bytes() == old_bytes
    after = _cache_entries(client, text, voice_id)
    assert len(after) == 1
    assert after[0]["version"] == old_version
    assert after[0]["status"] == "ready"


def test_regenerate_requires_md5_or_text(client: TestClient, voice: dict) -> None:
    resp = client.post(
        "/api/tts/regenerate",
        json={"voice_id": voice["voice_id"]},
    )
    assert resp.status_code == 400
    bad = client.post(
        "/api/tts/regenerate",
        json={"sentence_md5": "not-md5", "voice_id": voice["voice_id"]},
    )
    assert bad.status_code == 400


def test_cache_versions_and_rollback_endpoint(client: TestClient, voice: dict) -> None:
    text = "管理接口回滚测试。"
    voice_id = voice["voice_id"]
    client.post("/api/v1/tts", json={"text": text, "voice_id": voice_id})
    client.post(
        "/api/tts/regenerate",
        json={"text": text, "voice_id": voice_id},
    )
    rows = _cache_entries(client, text, voice_id)
    assert len(rows) == 1
    entry = rows[0]
    key = entry["cache_key"]
    versions = client.get(f"/api/tts/cache/{key}/versions")
    assert versions.status_code == 200, versions.text
    data = versions.json()["versions"]
    assert data[0]["current"] is True
    assert any(item["version"] == 1 and not item["current"] for item in data)

    rollback = client.post(
        "/api/tts/cache/rollback",
        json={"cache_key": key, "version": 1},
    )
    assert rollback.status_code == 200, rollback.text
    body = rollback.json()
    assert body["status"] == "rolled_back"
    assert body["restored_from"] == 1
    after = _cache_entries(client, text, voice_id)[0]
    assert after["version"] == body["new_version"]
    assert after["status"] == "ready"
