from __future__ import annotations

import pytest

from novel_tts.services.sampling import SamplingParams


def test_official_defaults_are_explicit() -> None:
    params = SamplingParams.defaults()
    assert params.as_dict() == {
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 1.0,
        "repetition_penalty": 1.05,
        "repetition_window": -1,
        "seed": 42,
    }


def test_canonical_is_stable_and_order_independent() -> None:
    a = SamplingParams.defaults()
    b = SamplingParams.coerce(
        {"seed": 42, "top_p": 1, "top_k": 50, "temperature": 0.90, "repetition_penalty": 1.050},
        base=SamplingParams.defaults(),
    )
    assert a.canonical_json() == b.canonical_json()
    assert a.canonical_json().index("repetition_penalty") < a.canonical_json().index("temperature")


def test_seed_is_part_of_fingerprint() -> None:
    a = SamplingParams.defaults()
    b = SamplingParams.coerce({"seed": 43}, base=a)
    assert a.canonical()["seed"] == 42
    assert b.canonical()["seed"] == 43
    assert a.canonical_json() != b.canonical_json()


def test_seed_can_be_explicitly_disabled() -> None:
    params = SamplingParams.coerce({"seed": None}, base=SamplingParams.defaults())
    assert params.seed is None
    assert SamplingParams.coerce({"seed": ""}, base=SamplingParams.defaults()).seed is None


def test_invalid_values_are_rejected() -> None:
    base = SamplingParams.defaults()
    for bad in (
        {"temperature": 0},
        {"top_k": 0},
        {"top_p": 0},
        {"top_p": 1.2},
        {"repetition_penalty": 0.9},
        {"repetition_window": -2},
        {"seed": -1},
    ):
        with pytest.raises(ValueError):
            SamplingParams.coerce(bad, base=base)


def test_greedy_env_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_TTS_GREEDY", "1")
    assert SamplingParams.defaults().top_k == 1


def test_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_TTS_TEMPERATURE", "0.7")
    monkeypatch.setenv("NOVEL_TTS_TOP_K", "20")
    monkeypatch.setenv("NOVEL_TTS_SEED", "none")
    params = SamplingParams.defaults()
    assert params.temperature == 0.7
    assert params.top_k == 20
    assert params.seed is None


def test_generation_kwargs_do_not_forward_unsupported_fields() -> None:
    kwargs = SamplingParams.defaults().generation_kwargs()
    assert kwargs["repetition_penalty"] == 1.05
    assert "repetition_window" not in kwargs
    assert "seed" not in kwargs
