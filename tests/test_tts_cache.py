from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from novel_tts.platform import audio
from novel_tts.services import tts_cache
from novel_tts.services.sampling import SamplingParams


def _wave(freq: float = 220.0, seconds: float = 0.5) -> bytes:
    sr = 24000
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    data = 0.2 * np.sin(2 * np.pi * freq * t)
    return audio.to_wav_bytes(data.astype(np.float32), sr)


def _voice_config(**overrides):
    cfg = {
        "voice_id": "voice_a",
        "model_name": "qwen3tts-0.6b-custom",
        "sampling_params": SamplingParams.defaults(),
        "language": "Chinese",
        "extra": {"speed": 1.0, "sample_rate": 24000, "voice_content_hash": "h1"},
    }
    cfg.update(overrides)
    return cfg


def test_normalize_and_sentence_md5() -> None:
    raw = "  “你好”\t\n世界\u200b  "
    normalized = tts_cache.normalize_sentence_text(raw)
    assert normalized == '"你好" 世界'
    assert tts_cache.sentence_md5(raw) == tts_cache.sentence_md5('"你好"\n世界')
    assert len(tts_cache.sentence_md5(raw)) == 32


def test_put_get_roundtrip(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    wav = _wave()
    text = "他重新拾起那柄重剑。"
    config = _voice_config()
    public = cache.put(
        text,
        config,
        wav,
        metadata={"segments": [{"text": text, "index": 0}], "duration_ms": 500},
    )
    assert public["version"] == 1
    assert public["replaced"] is False
    assert Path(public["audioPath"]).is_file()
    assert public["audioPath"].startswith(str(cache.root))
    hit = cache.get(text, config)
    assert hit["hit"] is True
    assert hit["cacheKey"] == public["cacheKey"]
    assert hit["durationMs"] == 500
    assert Path(hit["audioPath"]).is_file()
    assert hit["segments"][0]["text"] == text


def test_cache_key_layers_separate_everything_that_changes_audio(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "同一句话。"
    base = tts_cache.key_for_text(text, _voice_config())["cache_key"]
    variants = [
        _voice_config(voice_id="voice_b"),
        _voice_config(model_name="other-model"),
        _voice_config(sampling_params={"temperature": 0.7}),
        _voice_config(language="English"),
        _voice_config(extra={"speed": 1.2}),
    ]
    keys = {base}
    for cfg in variants:
        keys.add(tts_cache.key_for_text(text, cfg)["cache_key"])
    assert len(keys) == len(variants) + 1


def test_l2_key_is_sha256_of_documented_components() -> None:
    cfg = _voice_config(extra=None)
    info = tts_cache.key_for_text("你好。", cfg)
    expected = tts_cache.cache_key(
        info["sentence_md5"],
        "voice_a",
        "qwen3tts-0.6b-custom",
        SamplingParams.defaults().canonical_json(),
        "Chinese",
    )
    assert info["cache_key"] == expected


def test_replacement_increments_version_and_keeps_previous_snapshot(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "替换测试。"
    config = _voice_config()
    first = cache.put(text, config, _wave(220.0), metadata={"duration_ms": 500})
    second = cache.put(text, config, _wave(330.0), metadata={"duration_ms": 500})
    assert first["version"] == 1
    assert second["version"] == 2
    assert second["oldVersion"] == 1
    assert second["replaced"] is True
    assert Path(second["previousAudioPath"]).is_file()
    assert Path(second["audioPath"]).is_file()
    assert Path(second["previousAudioPath"]).read_bytes() != Path(second["audioPath"]).read_bytes()
    assert cache.get(text, config)["version"] == 2


def test_missing_audio_is_not_a_hit_and_gets_marked_stale(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    public = cache.put("丢文件。", _voice_config(), _wave())
    Path(public["audioPath"]).unlink()
    hit = cache.get("丢文件。", _voice_config())
    assert hit["hit"] is False
    assert hit["status"] == "stale"
    entry = cache.entry_by_key(public["cacheKey"])
    assert entry["status"] == "stale"


def test_failure_record_does_not_overwrite_ready_entry(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "失败不覆盖。"
    config = _voice_config()
    ready = cache.put(text, config, _wave())
    failure = cache.record_failure(text, config, "repetition_loop", audio_bytes=_wave(440.0))
    assert failure["audioPath"]
    assert Path(failure["audioPath"]).is_file()
    hit = cache.get(text, config)
    assert hit["hit"] is True
    assert hit["version"] == ready["version"]
    assert cache.failures()[0]["reason"] == "repetition_loop"


def test_failure_without_ready_marks_index_failed_and_later_put_starts_v1(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "失败占位。"
    config = _voice_config()
    failure = cache.record_failure(text, config, "duration_runaway", audio_bytes=_wave(440.0))
    assert failure["audioPath"]
    hit = cache.get(text, config)
    assert hit["hit"] is False
    assert hit["status"] == "failed"
    failed_rows = cache.find(
        sentence_md5_value=tts_cache.sentence_md5(text),
        voice_id="voice_a",
        status="failed",
    )
    assert len(failed_rows) == 1
    assert failed_rows[0]["version"] == 0

    ready = cache.put(text, config, _wave())
    assert ready["version"] == 1
    assert ready["replaced"] is False
    assert ready["oldVersion"] == 0
    assert cache.get(text, config)["hit"] is True


def test_management_find_by_md5_voice_status(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "管理查询。"
    config = _voice_config()
    public = cache.put(text, config, _wave())
    md5 = tts_cache.sentence_md5(text)
    rows = cache.find(sentence_md5_value=md5, voice_id="voice_a", status="ready")
    assert [row["cache_key"] for row in rows] == [public["cacheKey"]]
    assert cache.find(sentence_md5_value=md5, voice_id="voice_b") == []
    assert cache.delete(public["cacheKey"]) is True
    assert cache.get(text, config)["hit"] is False


def test_rollback_restores_old_audio_without_losing_history(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    text = "回滚测试。"
    config = _voice_config()
    first = cache.put(text, config, _wave(220.0), metadata={"duration_ms": 500})
    second = cache.put(text, config, _wave(330.0), metadata={"duration_ms": 500})
    first_bytes = Path(second["previousAudioPath"]).read_bytes()
    assert Path(second["audioPath"]).read_bytes() != first_bytes
    restored = cache.rollback(second["cacheKey"], first["version"])
    assert restored["status"] == "rolled_back"
    assert restored["restored_from"] == first["version"]
    assert restored["new_version"] == second["version"] + 1
    latest = cache.get(text, config)
    assert latest["hit"] is True
    assert Path(latest["audioPath"]).read_bytes() == first_bytes
    # 回滚前的版本仍以快照存在，且原历史版本也仍在
    versions = cache.versions(second["cacheKey"])
    by_version = {item["version"]: item for item in versions}
    assert by_version[first["version"]]["exists"] is True
    assert by_version[second["version"]]["exists"] is True
    assert by_version[restored["new_version"]]["current"] is True


def test_sqlite_schema_and_wal(tmp_path: Path) -> None:
    cache = tts_cache.TtsCache(tmp_path / "cache")
    with cache._connect() as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(tts_cache)").fetchall()
        }
        user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert user_version == tts_cache.SCHEMA_VERSION
    assert {
        "cache_key",
        "sentence_md5",
        "text_normalized",
        "voice_id",
        "model_name",
        "sampling_params_json",
        "audio_path",
        "duration_ms",
        "status",
        "created_at",
        "updated_at",
        "version",
    } <= columns
