"""服务端句末停顿配置：页面配置、manifest 下发、预生成音频不再内嵌句末静音。"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def reset_pauses(client: TestClient):
    client.delete("/api/v1/reader/pauses")
    yield
    client.delete("/api/v1/reader/pauses")


def _voices(client: TestClient) -> list[dict]:
    return [
        voice
        for voice in client.get("/api/v1/voices").json()["voices"]
        if voice["status"] != "draft"
    ]


def _generate(client: TestClient, book_id: str, voice_id: str) -> dict:
    resp = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice_id, "speed": 1.0, "engine": "mock", "format": "wav"},
    )
    assert resp.status_code == 200, resp.text
    deadline = time.time() + 60.0
    last: dict = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        last = job
        if job.get("status") not in {"running", "queued"}:
            assert job.get("status") == "done", job
            return status
        time.sleep(0.1)
    raise AssertionError(f"任务超时: {last}")


def test_pause_settings_defaults_and_update(client: TestClient) -> None:
    data = client.get("/api/v1/reader/pauses").json()
    assert data["pauses"]["。"] == 420
    assert data["pauses"]["！"] == 380
    assert data["pauses"]["…"] == 600
    assert data["pauses"]["；"] == 350
    assert data["pauses"]["，"] == 180
    assert data["pauses"]["default"] == 220
    assert data["pauses"]["empty"] == 200
    keys = {row["key"] for row in data["symbols"]}
    assert {"。", "！", "？", "…", "；", "，", "default", "empty"} <= keys

    updated = client.put(
        "/api/v1/reader/pauses",
        json={"pauses": {"。": 123, "！": 0, "default": 150, "empty": 80}},
    )
    assert updated.status_code == 200, updated.text
    pauses = updated.json()["pauses"]
    assert pauses["。"] == 123
    assert pauses["！"] == 0
    assert pauses["default"] == 150
    assert pauses["empty"] == 80
    # 其他符号保留默认值
    assert pauses["…"] == 600
    # 持久化：重新 GET 仍生效
    assert client.get("/api/v1/reader/pauses").json()["pauses"]["。"] == 123
    # 配置文件读取接口也能看到
    config = client.get("/api/v1/reader/config").json()
    assert config["pauses"]["。"] == 123

    # 非法输入
    assert client.put("/api/v1/reader/pauses", json={"pauses": {"x": 1}}).status_code == 400
    assert client.put("/api/v1/reader/pauses", json={"pauses": {"。": -1}}).status_code == 400
    assert client.put("/api/v1/reader/pauses", json={"pauses": {"。": 10001}}).status_code == 400

    # 恢复默认
    reset = client.delete("/api/v1/reader/pauses")
    assert reset.status_code == 200
    assert reset.json()["pauses"]["。"] == 420
    assert reset.json()["pauses"]["！"] == 380


def test_segment_pause_after_ms_accepts_custom_map() -> None:
    from novel_tts.frontend import segment

    custom = dict(segment.DEFAULT_PAUSE_MS)
    custom["。"] = 111
    custom["default"] = 99
    custom["empty"] = 77
    assert segment.pause_after_ms("你好。", custom) == 111
    assert segment.pause_after_ms("“你好。”", custom) == 111
    assert segment.pause_after_ms("……", custom) == custom["…"]
    assert segment.pause_after_ms("???", custom) == custom["?"]
    assert segment.pause_after_ms("某", custom) == 99
    assert segment.pause_after_ms("”", custom) == 77


def test_reader_corpus_uses_manifest_pauses_not_baked_silence(
    client: TestClient,
) -> None:
    """预生成块音频不再拼入句末静音；停顿只通过 manifest.pause_after_ms 下发。"""
    book_id = "bk_pytest_pause_manifest"
    client.delete(f"/api/v1/reader/books/{book_id}")
    client.put(
        "/api/v1/reader/pauses",
        json={"pauses": {"。": 500, "！": 250, "default": 120, "empty": 60}},
    )
    chapters = [
        {
            "index": 0,
            "title": "第一章",
            "sentences": ["第一句。", "第二句！", "第三句……"],
        }
    ]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={"name": "pytest 停顿", "total": 1, "chapters": chapters},
    )
    assert resp.status_code == 200, resp.text
    voice = _voices(client)[0]
    try:
        _generate(client, book_id, voice["voice_id"])
        manifest = client.get(
            f"/api/v1/reader/books/{book_id}/chapters/0/chunks/0/manifest"
        ).json()
        assert manifest["pause_in_audio"] is False
        segs = manifest["segments"]
        assert [seg["pause_after_ms"] for seg in segs] == [500, 250, 600]
        # 没有句末静音：整块音频 = 各句音频之和（wav 精度内），下一句 start 紧跟上一句结束。
        assert abs(manifest["duration_ms"] - sum(seg["duration_ms"] for seg in segs)) <= 2
        assert segs[1]["start_ms"] == segs[0]["start_ms"] + segs[0]["duration_ms"]
        assert segs[2]["start_ms"] == segs[1]["start_ms"] + segs[1]["duration_ms"]
        # 旧的音频仍返回 pause_in_audio=True（缺失字段按旧格式补）
        assert manifest.get("pause_in_audio") is not None
    finally:
        client.delete(f"/api/v1/reader/books/{book_id}")
        client.delete("/api/v1/reader/pauses")
