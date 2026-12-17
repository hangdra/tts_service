from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def voice_id(client: TestClient) -> str:
    return client.get("/api/v1/voices").json()["voices"][0]["voice_id"]


def test_markup_spec_and_markdown_endpoints(client: TestClient) -> None:
    data = client.get("/api/v1/tts/markup/spec").json()
    assert data["required_tags"] == [
        "happy", "sad", "excited", "angry", "calm",
        "dramatic", "news", "proud", "gloomy",
    ]
    assert data["docs"]["path"] == "docs/内联情绪标记规范.md"
    assert "[excited]" in data["markdown"]

    markdown = client.get("/api/v1/tts/markup/spec", params={"format": "md"})
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert "内联情绪标记（Inline Markup）规范" in markdown.text
    assert "attachment" in client.get(
        "/api/v1/tts/markup/spec.md", params={"download": "true"}
    ).headers["content-disposition"]


def test_web_has_training_view_and_markup_button(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "读音训练场" in page.text
    assert 'id="trainingMarkupBtn"' in page.text
    assert "查看内联标记后文本" in page.text
    assert 'id="readerMarkupBtn"' in page.text


def test_annotate_endpoint_returns_plain_and_marked_text(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/tts/markup/annotate",
        json={"text": "她低下头，眼泪滑落：“对不起，我要走了。”"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["annotated_text"] == "她低下头，眼泪滑落：“[sad] 对不起，我要走了。”"
    assert "[sad]" not in data["plain_text"]
    assert data["changed"] is True
    assert data["sentences"][-1]["emotion"] == "sad"
    assert data["sentences"][-1]["dialogues"][0]["source"] == "context"


def test_tts_explicit_markup_is_applied_and_tags_are_not_spoken(
    client: TestClient, voice_id: str
) -> None:
    resp = client.post(
        "/api/v1/tts",
        json={
            "text": "他怒吼道：“[angry] 滚出去！”",
            "voice_id": voice_id,
            "format": "wav",
            "cache": False,
            "auto_markup": False,
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.content[:4] == b"RIFF"
    markup_data = resp.headers["x-tts-inline-markup"]
    assert '"emotions":["angry"]' in markup_data
    assert '"styled_parts":1' in markup_data


def test_tts_auto_markup_analyzes_quoted_dialogue(client: TestClient, voice_id: str) -> None:
    resp = client.post(
        "/api/v1/tts",
        json={
            "text": "“我们赢了！”他兴奋地跳了起来。",
            "voice_id": voice_id,
            "format": "wav",
            "cache": False,
        },
    )
    assert resp.status_code == 200, resp.text
    assert '"emotions":["excited"]' in resp.headers["x-tts-inline-markup"]


def test_spec_export_writes_markdown(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from novel_tts.api import markup as markup_api

    target = tmp_path / "inline-emotion-markup.md"
    target.write_text("# test\n", encoding="utf-8")
    monkeypatch.setattr(
        markup_api.markup_frontend,
        "write_markup_spec_markdown",
        lambda: target,
    )
    resp = client.post("/api/v1/tts/markup/spec/export")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "written"
    assert Path(data["path"]) == target
    assert data["bytes"] == target.stat().st_size
