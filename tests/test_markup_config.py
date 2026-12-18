"""按引擎持久化的内联标记开关：文件读写与 API。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from novel_tts.services import markup_config


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _reset_config():
    markup_config.reset()
    yield
    markup_config.reset()


def test_defaults_are_persisted_and_read_back() -> None:
    fp = markup_config.ensure_file()
    payload = json.loads(fp.read_text(encoding="utf-8"))
    assert payload["engines"]["qwen3tts"] is False
    assert payload["engines"]["mlx"] is False
    assert payload["engines"]["mock"] is True
    assert payload["version"] == 2
    assert payload["quote_aware"]["qwen3tts"] is True
    assert payload["quote_default"] is True
    assert markup_config.enabled("qwen3tts") is False
    assert markup_config.enabled("mock") is True
    assert markup_config.quote_aware("qwen3tts") is True
    assert markup_config.quote_aware("unknown-engine") is True
    # 未列出的引擎沿用 default（默认 true，保持旧引擎行为）。
    assert markup_config.enabled("unknown-engine") is True


def test_update_merges_engine_flags_and_writes_file() -> None:
    updated = markup_config.update(
        {"qwen3tts": True, "custom": False},
        default=False,
        quote_aware={"qwen3tts": False},
        quote_default=False,
    )
    assert updated["engines"]["qwen3tts"] is True
    assert updated["engines"]["custom"] is False
    assert updated["engines"]["mock"] is True
    assert updated["default"] is False
    assert updated["quote_aware"]["qwen3tts"] is False
    assert updated["quote_default"] is False

    payload = json.loads(markup_config.path().read_text(encoding="utf-8"))
    assert payload["engines"]["qwen3tts"] is True
    assert payload["engines"]["custom"] is False
    assert payload["engines"]["mock"] is True
    assert payload["default"] is False
    assert payload["quote_aware"]["qwen3tts"] is False
    assert payload["quote_default"] is False

    assert markup_config.enabled("qwen3tts") is True
    assert markup_config.enabled("custom") is False
    assert markup_config.enabled("not-listed") is False
    assert markup_config.quote_aware("qwen3tts") is False
    assert markup_config.quote_aware("not-listed") is False

    with pytest.raises(ValueError):
        markup_config.update({"qwen3tts": "yes"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        markup_config.update(default="no")  # type: ignore[arg-type]


def test_inline_markup_api_roundtrip(client: TestClient) -> None:
    initial = client.get("/api/v1/reader/inline-markup")
    assert initial.status_code == 200, initial.text
    assert initial.json()["engines"]["qwen3tts"] is False
    assert initial.json()["quote_aware"]["qwen3tts"] is True
    assert initial.json()["path"].endswith("inline-markup.json")

    updated = client.put(
        "/api/v1/reader/inline-markup",
        json={"engines": {"qwen3tts": True}, "default": False},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["engines"]["qwen3tts"] is True
    assert updated.json()["default"] is False
    assert updated.json()["engines"]["mock"] is True
    assert updated.json()["quote_aware"]["qwen3tts"] is True

    quote_updated = client.put(
        "/api/v1/reader/inline-markup",
        json={"quote_aware": {"qwen3tts": False}, "quote_default": False},
    )
    assert quote_updated.status_code == 200, quote_updated.text
    assert quote_updated.json()["quote_aware"]["qwen3tts"] is False
    assert quote_updated.json()["quote_default"] is False

    config = client.get("/api/v1/reader/config").json()
    assert config["inline_markup"]["engines"]["qwen3tts"] is True
    info = client.get("/api/v1/system/info").json()
    assert info["inline_markup"]["engines"]["qwen3tts"] is True

    reset = client.delete("/api/v1/reader/inline-markup")
    assert reset.status_code == 200, reset.text
    assert reset.json()["engines"]["qwen3tts"] is False
    assert reset.json()["default"] is True
    assert reset.json()["quote_aware"]["qwen3tts"] is True
    assert reset.json()["quote_default"] is True
