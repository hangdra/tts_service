from __future__ import annotations

import pytest

from novel_tts.config import Settings
from novel_tts.platform import net


def test_default_listens_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOVEL_TTS_HOST", raising=False)
    settings = Settings()
    assert settings.host == "0.0.0.0"
    # 本机浏览器仍然用回环地址，不能打开 http://0.0.0.0/
    assert settings.local_host == "127.0.0.1"
    assert settings.local_url.startswith("http://127.0.0.1:")


def test_loopback_only_has_no_lan_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_TTS_HOST", "127.0.0.1")
    settings = Settings()
    assert settings.lan_urls() == ()
    assert net.lan_urls(8787, "127.0.0.1") == ()


def test_wildcard_expands_to_lan_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(net, "lan_ipv4_addresses", lambda: ("192.168.0.120", "10.0.0.8"))
    assert net.lan_urls(8787, "0.0.0.0") == (
        "http://192.168.0.120:8787/",
        "http://10.0.0.8:8787/",
    )


def test_specific_host_maps_to_itself() -> None:
    assert net.lan_urls(8787, "192.168.0.120") == ("http://192.168.0.120:8787/",)
    assert net.local_host("192.168.0.120") == "192.168.0.120"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_normalize_host(value: str | None) -> None:
    assert net.normalize_host(value) == "0.0.0.0"


def test_normalize_host_strips_brackets() -> None:
    assert net.normalize_host("[::]") == "::"
    assert net.normalize_host(" 127.0.0.1 ") == "127.0.0.1"


def test_host_classification() -> None:
    assert net.is_wildcard("0.0.0.0") and net.is_wildcard("::")
    assert not net.is_wildcard("127.0.0.1")
    assert net.is_loopback("127.0.0.1") and net.is_loopback("localhost") and net.is_loopback("::1")
    assert not net.is_loopback("192.168.0.120")
    assert net.local_host("0.0.0.0") == "127.0.0.1"
    assert net.local_host("[::]") == "127.0.0.1"
