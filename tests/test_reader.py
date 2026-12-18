from __future__ import annotations

import io
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from novel_tts.platform import audio, paths
from novel_tts.services import identity, library

BOOK_ID = "bk_pytest_reader"

#: 预生成默认落 opus，需要 ffmpeg；没有 ffmpeg 的机器上这组测试没法跑。
needs_ffmpeg = pytest.mark.skipif(
    not audio.ffmpeg_available(), reason="需要 ffmpeg 编码 opus"
)
CHAPTERS = [
    {
        "index": 0,
        "title": "第一章 测试",
        "sentences": ["天黑了下来。", "风从山谷里吹过，带着湿气。", "他握紧了手里的剑！"],
    },
    {
        "index": 1,
        "title": "第二章 测试",
        "sentences": ["城门在身后缓缓关上。", "远处传来一声钟响。"],
    },
]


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
        json={
            "name": "pytest 小说",
            "total": len(CHAPTERS),
            "chapters": CHAPTERS,
        },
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


def test_shelf_lists_local_novels(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    shelf_dir = tmp_path / "novels"
    shelf_dir.mkdir()
    novel_file = shelf_dir / "测试小说.txt"
    novel_file.write_text(
        "第一章 起\n天黑了下来，风从山谷里吹过。\n", encoding="utf-8"
    )
    monkeypatch.setenv("NOVEL_TTS_NOVELS_DIR", str(shelf_dir))
    shelf = client.get("/api/v1/reader/shelf").json()
    assert str(shelf_dir.resolve()) in shelf["roots"]
    assert not any(
        "tests/outside" in root.replace("\\", "/") for root in shelf["roots"]
    ), shelf["roots"]
    names = [item["name"] for item in shelf["novels"]]
    assert "测试小说" in names, names
    novel = next(item for item in shelf["novels"] if item["name"] == "测试小说")
    full = client.get(f"/api/v1/reader/shelf/{novel['id']}")
    assert full.status_code == 200
    payload = full.json()
    assert payload["name"] == novel["name"]
    assert "第一章 起" in payload["text"]
    assert "风从山谷里吹过" in payload["text"]


def test_status_404_before_register(client: TestClient) -> None:
    assert client.get("/api/v1/reader/books/bk_not_exists/status").status_code == 404


def test_rejects_illegal_book_id(client: TestClient) -> None:
    resp = client.get("/api/v1/reader/books/bad%20id%21/status")
    assert resp.status_code in {400, 404}


@needs_ffmpeg
def test_register_and_generate(client: TestClient, voice_id: str) -> None:
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")
    status = _register(client)
    assert status["total_chapters"] == 2
    assert status["done_chapters"] == 0
    assert status["chunk_sentences"] >= 1
    assert status["chapters"][0]["chunks_total"] == 1
    assert "/readaloud/" in status["storage_dir"].replace("\\", "/")

    resp = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/job",
        json={"voice_id": voice_id, "speed": 1.0, "engine": "mock"},
    )
    assert resp.status_code == 200, resp.text
    job = resp.json()
    assert job["total"] == 2
    assert job["status"] in {"running", "done"}
    expected_chars = sum(len(sentence) for chapter in CHAPTERS for sentence in chapter["sentences"])
    assert job["total_chars"] == expected_chars
    assert 0 <= job["done_chars"] <= expected_chars

    status = _wait_job(client)
    assert status["done_chapters"] == 2
    assert status["job"]["status"] == "done"
    assert status["job"]["total_chars"] == expected_chars
    assert status["job"]["done_chars"] == expected_chars
    assert all(row["ready"] for row in status["chapters"])
    assert status["duration_ms"] > 0

    chapter = client.get(f"/api/v1/reader/books/{BOOK_ID}/chapters/0").json()
    assert chapter["ready"] is True
    assert chapter["chunks"][0]["count"] == 3

    manifest = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest"
    ).json()
    assert manifest["count"] == 3
    assert [seg["index"] for seg in manifest["segments"]] == [0, 1, 2]
    starts = [seg["start_ms"] for seg in manifest["segments"]]
    assert starts == sorted(starts)
    assert manifest["segments"][0]["duration_ms"] > 0

    audio_resp = client.get(f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/audio")
    assert audio_resp.status_code == 200
    fmt = manifest.get("format") or "wav"
    assert audio_resp.headers["content-type"] == audio.media_type_for(fmt)
    assert audio_resp.headers["x-audio-format"] == fmt
    assert audio_resp.content[:4] == (b"OggS" if fmt == "opus" else b"RIFF")

    # 体积回归：24kHz/16bit 单声道 PCM = 48000 B/s，压缩后必须远小于它
    pcm_bytes = manifest["duration_ms"] / 1000.0 * 48000
    assert manifest["bytes"] < pcm_bytes * 0.25, (manifest["bytes"], pcm_bytes)

    # 播不了 ogg 的客户端兜底：?format=wav 现场转码
    fallback = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/audio?format=wav"
    )
    assert fallback.status_code == 200
    assert fallback.headers["content-type"].startswith("audio/wav")
    assert fallback.content[:4] == b"RIFF"
    assert len(fallback.content) > len(audio_resp.content)

    ranged = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/audio",
        headers={"range": "bytes=0-99"},
    )
    assert ranged.status_code == 206
    assert len(ranged.content) <= 100

    # 已生成的块：第二次任务应全部跳过
    again = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/job",
        json={"voice_id": voice_id, "speed": 1.0, "engine": "mock"},
    ).json()
    assert again["total"] == 0
    assert again["skipped"] == 2


@needs_ffmpeg
def test_resume_only_missing_chunk(client: TestClient, voice_id: str) -> None:
    deleted = client.delete(f"/api/v1/reader/books/{BOOK_ID}/chapters/1")
    assert deleted.status_code == 200
    status = client.get(f"/api/v1/reader/books/{BOOK_ID}/status").json()
    assert status["chapters"][1]["ready"] is False
    assert status["done_chapters"] == 1

    job = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/job",
        json={"voice_id": voice_id, "engine": "mock"},
    ).json()
    assert job["total"] == 1
    status = _wait_job(client)
    assert status["done_chapters"] == 2
    assert status["job"]["skipped"] == 1


def test_reregister_changes_invalidate_old_chunks(client: TestClient) -> None:
    changed = [
        dict(CHAPTERS[0], sentences=["全新的第一句。", "全新的第二句。"]),
        CHAPTERS[1],
    ]
    resp = client.put(
        f"/api/v1/reader/books/{BOOK_ID}",
        json={"name": "pytest 小说", "total": 2, "chapters": changed},
    )
    assert resp.status_code == 200, resp.text
    status = resp.json()
    assert status["chapters"][0]["ready"] is False
    assert status["chapters"][0]["chunks_done"] == 0
    assert status["chapters"][0]["sentences"] == 2


def test_same_content_new_book_id_reuses_corpus_dir(client: TestClient) -> None:
    first_id = "bk_pytest_alias_one"
    second_id = "bk_pytest_alias_two"
    for book_id in (first_id, second_id):
        client.delete(f"/api/v1/reader/books/{book_id}")
    payload = {
        "name": "pytest 别名测试",
        "total": 1,
        "chapters": [
            {"index": 0, "title": "第一章", "sentences": ["原文第一句。", "原文第二句。"]}
        ],
    }
    try:
        first = client.put(f"/api/v1/reader/books/{first_id}", json=payload).json()
        second = client.put(f"/api/v1/reader/books/{second_id}", json=payload).json()
        # 外部换一个 book_id 登记同一内容：复用同一语料目录，不新建第二份语料。
        assert first["storage_dir"] == second["storage_dir"]
        assert first["md5"] == second["md5"]
        found = client.get(f"/api/v1/reader/by-md5/{first['md5']}").json()
        assert {row["book_id"] for row in found["books"]} == {first_id, second_id}
    finally:
        for book_id in (first_id, second_id):
            client.delete(f"/api/v1/reader/books/{book_id}")


@needs_ffmpeg
def test_manifest_keeps_raw_text_and_normalized_n_text(
    client: TestClient, voice_id: str
) -> None:
    book_id = "bk_pytest_norm_text"
    client.delete(f"/api/v1/reader/books/{book_id}")
    raw = "中国，1967年。"
    try:
        client.put(
            f"/api/v1/reader/books/{book_id}",
            json={
                "name": "pytest 归一化",
                "total": 1,
                "chapters": [
                    {"index": 0, "title": "第一章", "sentences": [raw]}
                ],
            },
        )
        resp = client.post(
            f"/api/v1/reader/books/{book_id}/job",
            json={"voice_id": voice_id, "engine": "mock"},
        )
        assert resp.status_code == 200, resp.text
        status: dict = {}
        deadline = time.time() + 30
        while time.time() < deadline:
            status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
            job = status.get("job") or {}
            if job.get("status") not in {"running", "queued"}:
                break
            time.sleep(0.15)
        assert status.get("chapters", [{}])[0].get("ready") is True
        manifest = client.get(
            f"/api/v1/reader/books/{book_id}/chapters/0/chunks/0/manifest"
        ).json()
        seg = manifest["segments"][0]
        # 新格式 segments[] 对应实际送引擎的片段；原句另存 sentence_text。
        assert manifest["segment_version"] == 2
        assert seg["text"] == "中国，一千九百六十七年。"
        assert seg["n_text"] == "中国，一千九百六十七年。"
        assert seg["raw_text"] == raw
        assert seg["sentence_text"] == raw
        assert seg["part_index"] == 0 and seg["part_count"] == 1
        assert seg["kind"] == "narration"
        assert seg["md5"] == identity.sentence_md5(raw)
    finally:
        client.delete(f"/api/v1/reader/books/{book_id}")


@needs_ffmpeg
def test_manifest_segments_follow_engine_parts(
    client: TestClient, voice_id: str, monkeypatch
) -> None:
    from novel_tts.services import synth

    # 让 mock 引擎走“不支持内联标记”的分支，从而验证无标签时的对白/旁白切分。
    monkeypatch.setattr(synth, "_uses_inline_markup", lambda _engine: False)
    book_id = "bk_pytest_engine_parts"
    raw = "他怒吼道：“滚出去！”"
    client.delete(f"/api/v1/reader/books/{book_id}")
    try:
        resp = client.put(
            f"/api/v1/reader/books/{book_id}",
            json={
                "name": "pytest 引擎片段",
                "total": 1,
                "chapters": [
                    {"index": 0, "title": "第一章", "sentences": [raw]}
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        resp = client.post(
            f"/api/v1/reader/books/{book_id}/job",
            json={"voice_id": voice_id, "engine": "mock"},
        )
        assert resp.status_code == 200, resp.text
        deadline = time.time() + 30
        status: dict = {}
        while time.time() < deadline:
            status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
            job = status.get("job") or {}
            if job.get("status") not in {"running", "queued"}:
                break
            time.sleep(0.15)
        assert status.get("chapters", [{}])[0].get("ready") is True
        manifest = client.get(
            f"/api/v1/reader/books/{book_id}/chapters/0/chunks/0/manifest"
        ).json()
        assert manifest["segment_version"] == 2
        assert manifest["count"] == 1
        assert manifest["segment_count"] == 2
        segs = manifest["segments"]
        assert [seg["text"] for seg in segs] == ["他怒吼道：", "“滚出去！”"]
        assert [seg["raw_text"] for seg in segs] == ["他怒吼道：", "“滚出去！”"]
        assert [seg["part_index"] for seg in segs] == [0, 1]
        assert [seg["index"] for seg in segs] == [0, 0]
        assert all(seg["sentence_text"] == raw for seg in segs)
        assert all(seg["md5"] == identity.sentence_md5(raw) for seg in segs)
        assert segs[0]["pause_after_ms"] == 0
        assert segs[1]["pause_after_ms"] > 0
        assert (
            segs[1]["start_ms"] == segs[0]["start_ms"] + segs[0]["duration_ms"]
        )
        assert sum(seg["duration_ms"] for seg in segs) == manifest["duration_ms"]
    finally:
        client.delete(f"/api/v1/reader/books/{book_id}")


def test_job_on_unknown_book_returns_404(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/reader/books/bk_not_exists/job",
        json={"voice_id": "whatever", "engine": "mock"},
    )
    assert resp.status_code == 404


def test_delete_book(client: TestClient) -> None:
    assert client.delete(f"/api/v1/reader/books/{BOOK_ID}").status_code == 200
    assert client.get(f"/api/v1/reader/books/{BOOK_ID}/status").status_code == 404


# --------------------------------------------------------------------------- #
# 同一本书、同一章保存多套 AI 音色朗读数据（并可分别下载）
# --------------------------------------------------------------------------- #
MULTI_BOOK = "bk_pytest_multi"
MULTI_CHAPTERS = [
    {
        "index": 0,
        "title": "第一章 多音色",
        "sentences": ["同一条街，两套声音。", "第二句用来对齐时间轴。", "第三句收尾。"],
    }
]


def _generate(client: TestClient, book_id: str, voice_id: str, *, chapters=None) -> dict:
    body = {"voice_id": voice_id, "speed": 1.0, "engine": "mock"}
    if chapters is not None:
        body["chapters"] = chapters
    resp = client.post(f"/api/v1/reader/books/{book_id}/job", json=body)
    assert resp.status_code == 200, resp.text
    deadline = time.time() + 60.0
    last: dict = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        last = job
        if job.get("status") not in {"running", "queued"}:
            return status
        time.sleep(0.15)
    raise AssertionError(f"任务超时: {last}")


def _variant_of(status: dict, voice_id: str) -> dict:
    for item in status.get("voices") or []:
        if item.get("voice_id") == voice_id:
            return item
    raise AssertionError(f"没有这个音色版本: {voice_id} / {status.get('voices')}")


def _active_voices(client: TestClient) -> list[dict]:
    voices = [v for v in client.get("/api/v1/voices").json()["voices"] if v["status"] != "draft"]
    assert len(voices) >= 2, "多音色测试需要至少两个音色"
    return voices


def _setup_two_voices(client: TestClient) -> tuple[dict, dict, dict, str, str]:
    """重建一本书并生成两套音色朗读数据，返回 (status, voices, voice_a, voice_b, variant_b)。"""
    voices = _active_voices(client)
    voice_a, voice_b = voices[0], voices[1]
    client.delete(f"/api/v1/reader/books/{MULTI_BOOK}")
    resp = client.put(
        f"/api/v1/reader/books/{MULTI_BOOK}",
        json={"name": "pytest 多音色", "total": 1, "chapters": MULTI_CHAPTERS},
    )
    assert resp.status_code == 200, resp.text
    _generate(client, MULTI_BOOK, voice_a["voice_id"])
    status = _generate(client, MULTI_BOOK, voice_b["voice_id"])
    return status, voices, voice_a, voice_b, status["variant_id"]


@needs_ffmpeg
def test_same_book_keeps_one_reading_per_voice(client: TestClient) -> None:
    status, voices, voice_a, voice_b, second_variant = _setup_two_voices(client)
    first_variant = _variant_of(status, voice_a["voice_id"])["variant_id"]
    assert second_variant != first_variant
    assert status["done_chapters"] == 1
    assert status["variant_id"] == second_variant

    # 两套数据都在，互不覆盖
    voices_resp = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/voices").json()
    assert voices_resp["count"] == 2
    ids = {item["variant_id"] for item in voices_resp["voices"]}
    assert ids == {first_variant, second_variant}
    assert all(item["chunks_done"] == 1 for item in voices_resp["voices"])

    # 按 voice 查询：各自返回自己的音色
    st_a = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/status", params={"voice": first_variant}
    ).json()
    assert st_a["voice_id"] == voice_a["voice_id"]
    assert st_a["variant_id"] == first_variant
    st_b = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/status", params={"voice": voice_b["voice_id"]}
    ).json()
    assert st_b["voice_id"] == voice_b["voice_id"]
    # 不传 voice 时用最近生成的版本
    assert client.get(f"/api/v1/reader/books/{MULTI_BOOK}/status").json()["variant_id"] == second_variant

    # 同一章、不同版本 → 各自的块音频与时间轴
    manifest_a = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/chapters/0/chunks/0/manifest",
        params={"voice": first_variant},
    ).json()
    manifest_b = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/chapters/0/chunks/0/manifest",
        params={"voice": second_variant},
    ).json()
    assert manifest_a["variant_id"] == first_variant
    assert manifest_b["variant_id"] == second_variant
    assert len(manifest_a["segments"]) == len(manifest_b["segments"]) == 3

    audio_a = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/chapters/0/chunks/0/audio",
        params={"voice": first_variant},
    )
    audio_b = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/chapters/0/chunks/0/audio",
        params={"voice": second_variant},
    )
    assert audio_a.status_code == audio_b.status_code == 200
    assert audio_a.content != audio_b.content

    # 任务状态也按版本区分
    assert client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/job", params={"voice": first_variant}
    ).json()["status"] == "done"


@needs_ffmpeg
def test_export_downloads_one_voice(client: TestClient) -> None:
    status, voices, _voice_a, voice_b, variant = _setup_two_voices(client)
    assert status["variant_id"] == variant

    resp = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/export", params={"voice": variant})
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "application/zip"
    assert "attachment" in resp.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        root = names[0].split("/", 1)[0]
        assert root.endswith(".readaloud")
        assert f"{root}/manifest.json" in names
        assert f"{root}/index.json" in names
        assert f"{root}/chapters/000000-000.json" in names
        audio_names = [n for n in names if n.startswith(f"{root}/chapters/") and not n.endswith(".json")]
        assert len(audio_names) == 1
        manifest = json.loads(zf.read(f"{root}/manifest.json"))
        assert manifest["variant"]["variant_id"] == variant
        assert manifest["variant"]["voice_id"] == voice_b["voice_id"]
        assert manifest["chapters"][0]["ready"] is True
        assert len(manifest["chapters"][0]["chunks"]) == 1
        index = json.loads(zf.read(f"{root}/index.json"))
        assert index["variant_id"] == variant
        assert index["chapters"][0]["chunks"][0]["file"].startswith("chapters/")
        assert zf.read(f"{root}/chapters/000000-000.json")

    # 不存在的声音版本：400
    bad = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/export", params={"voice": "no-such-voice"}
    )
    assert bad.status_code == 400


@needs_ffmpeg
def test_delete_one_voice_keeps_the_others(client: TestClient) -> None:
    _status, _voices, voice_a, _voice_b, _variant = _setup_two_voices(client)
    before = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/voices").json()
    target = _variant_of(before, voice_a["voice_id"])["variant_id"]

    assert (
        client.delete(f"/api/v1/reader/books/{MULTI_BOOK}/voices/{target}").status_code == 200
    )
    after = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/voices").json()
    assert after["count"] == before["count"] - 1
    assert target not in {item["variant_id"] for item in after["voices"]}
    assert client.delete(f"/api/v1/reader/books/{MULTI_BOOK}/voices/{target}").status_code == 404

    # 剩下的版本仍然可听、可下载
    rest = after["voices"][0]
    status = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/status", params={"voice": rest["variant_id"]}
    ).json()
    assert status["done_chapters"] == 1
    assert status["chapters"][0]["ready"] is True
    export = client.get(
        f"/api/v1/reader/books/{MULTI_BOOK}/export", params={"voice": rest["variant_id"]}
    )
    assert export.status_code == 200


@needs_ffmpeg
def test_legacy_layout_is_migrated_on_first_access(client: TestClient) -> None:
    """旧版没有 voices/ 分层的数据：第一次访问原地迁移，进度不丢。"""
    voices = _active_voices(client)
    status, _all_voices, voice_a, _voice_b, _variant_b = _setup_two_voices(client)
    book_dir = Path(status["storage_dir"])
    variant = status["variant_id"]
    variant_dir = book_dir / "voices" / variant
    assert (variant_dir / "chapters").is_dir()
    # 只留一套数据，方便检查迁移结果
    other = _variant_of(status, voices[0]["voice_id"])["variant_id"]
    client.delete(f"/api/v1/reader/books/{MULTI_BOOK}/voices/{other}")

    # 把目录形状改回旧版：chapters/ 在书根上，job.json 也在根上，没有 voices.json
    shutil.move(str(variant_dir / "chapters"), str(book_dir / "chapters"))
    job_file = variant_dir / "job.json"
    if job_file.exists():
        shutil.move(str(job_file), str(book_dir / "job.json"))
    shutil.rmtree(book_dir / "voices")
    (book_dir / "voices.json").unlink(missing_ok=True)
    book = json.loads((book_dir / "book.json").read_text(encoding="utf-8"))
    voice = next(item for item in voices if item["voice_id"] == book.get("voice_id"))
    book["voice_id"] = voice["voice_id"]
    book["voice_name"] = voice["name"]
    book["speed"] = 1.0
    (book_dir / "book.json").write_text(
        json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    migrated = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/status").json()
    assert migrated["done_chapters"] == 1
    assert not (book_dir / "chapters").exists()
    assert (book_dir / "voices" / migrated["variant_id"] / "chapters").is_dir()
    assert migrated["voice_id"] == voice["voice_id"]
    assert len(migrated["voices"]) == 1

    # 迁移后照样能按音色继续生成/下载
    again = client.post(
        f"/api/v1/reader/books/{MULTI_BOOK}/job",
        json={"voice_id": voice_a["voice_id"], "speed": 1.0, "engine": "mock"},
    )
    assert again.status_code == 200, again.text
    _wait_multi(client)
    listing = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/voices").json()
    assert listing["count"] == 2
    client.delete(f"/api/v1/reader/books/{MULTI_BOOK}")


def _wait_multi(client: TestClient, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{MULTI_BOOK}/status").json()
        job = status.get("job") or {}
        last = job
        if job.get("status") not in {"running", "queued"}:
            return status
        time.sleep(0.15)
    raise AssertionError(f"任务超时: {last}")


# --------------------------------------------------------------------------- #
# md5 内容指纹：电子书 / 章节 / 句子，按 md5 关联语料并下载
# --------------------------------------------------------------------------- #
MD5_BOOK = "bk_pytest_md5"
MD5_BOOK_ALIAS = "bk_pytest_md5_alias"
MD5_CHAPTERS = [
    {"index": 0, "title": "第一章", "sentences": ["第一句。", "第二句。", "第三句。"]}
]


def _setup_md5_books(client: TestClient) -> dict:
    """确保 md5 测试用书已登记并生成过一套音色（可重复调用）。"""
    voices = _active_voices(client)
    payload = {"name": "pytest md5", "total": 1, "chapters": MD5_CHAPTERS}
    for book_id in (MD5_BOOK, MD5_BOOK_ALIAS):
        if client.get(f"/api/v1/reader/books/{book_id}/status").status_code == 404:
            resp = client.put(f"/api/v1/reader/books/{book_id}", json=payload)
            assert resp.status_code == 200, resp.text
    status = client.get(f"/api/v1/reader/books/{MD5_BOOK}/status").json()
    if not status["chapters"][0]["ready"]:
        _generate(client, MD5_BOOK, voices[0]["voice_id"])
        status = client.get(f"/api/v1/reader/books/{MD5_BOOK}/status").json()
    return status


def test_identity_formulas_are_stable() -> None:
    assert identity.sentence_md5("  你好。 ") == hashlib.md5("你好。".encode()).hexdigest()
    chapters = {"0": {"sentences": ["甲乙。", "丙丁。"]}, "1": {"sentences": ["戊己。"]}}
    assert identity.chapter_md5(["甲乙。", "丙丁。"]) == hashlib.md5(
        "甲乙。\n丙丁。".encode()
    ).hexdigest()
    assert identity.book_md5(chapters) == hashlib.md5(
        "甲乙。\n丙丁。\n\n戊己。".encode()
    ).hexdigest()
    assert identity.text_md5(identity.normalize_text("a\r\nb\r\n")) == hashlib.md5(
        b"a\nb"
    ).hexdigest()
    assert identity.is_md5("0" * 32) and not identity.is_md5("0" * 31)


def test_legacy_manifest_text_is_restored_to_raw_sentence() -> None:
    raw = "中国，1967年。"
    meta_chapter = {"sentences": [raw]}
    legacy = {
        "first": 0,
        "count": 1,
        "segments": [
            {
                "index": 0,
                "text": "中国，一千九百六十七年。",
                "md5": identity.sentence_md5("中国，一千九百六十七年。"),
            }
        ],
    }
    fixed = library._enrich_manifest(legacy, meta_chapter)
    seg = fixed["segments"][0]
    assert seg["text"] == raw
    assert seg["n_text"] == "中国，一千九百六十七年。"
    assert seg["md5"] == identity.sentence_md5(raw)


@needs_ffmpeg
def test_md5_fields_and_book_lookup(client: TestClient) -> None:
    voices = _active_voices(client)
    status = _setup_md5_books(client)
    assert identity.is_md5(status["md5"])
    assert status["md5_version"] == identity.MD5_VERSION
    assert identity.is_md5(status["chapters"][0]["md5"])
    chapter_md5 = status["chapters"][0]["md5"]
    book_md5 = status["md5"]

    after = client.get(f"/api/v1/reader/books/{MD5_BOOK}/status").json()
    assert after["chapters"][0]["ready"] is True
    assert after["chapters"][0]["md5"] == chapter_md5

    # 同样的正文换一个 book_id 再登记：书 md5 完全一致（文件名/路径无关）
    alias = client.get(f"/api/v1/reader/books/{MD5_BOOK_ALIAS}/status").json()
    assert alias["md5"] == book_md5

    found = client.get(f"/api/v1/reader/by-md5/{book_md5}").json()
    assert found["query"]["matched_by"] == ["book_md5"]
    assert {row["book_id"] for row in found["books"]} == {MD5_BOOK, MD5_BOOK_ALIAS}
    # 主书 = 有音频数据的那本
    assert found["book"]["book_id"] == MD5_BOOK
    assert len(found["voices"]) == 1
    assert found["voices"][0]["variant_id"] == _variant_of(after, voices[0]["voice_id"])["variant_id"]
    row = found["chapters"][0]
    assert row["md5"] == chapter_md5
    assert len(row["voices"]) == 1
    cell = row["voices"][0]
    assert cell["ready"] is True
    assert "{chunk}" in cell["audio_url"] and "voice=" in cell["audio_url"]
    assert cell["export_url"].startswith(f"/api/v1/reader/by-md5/{book_md5}/export")

    # 按书 md5 + 指定 book_id 看另一条登记：同一内容换 book_id 会作为别名复用
    # 同一份语料目录，所以章节/音色与主记录一致，且不会多生成一份语料。
    other = client.get(
        f"/api/v1/reader/by-md5/{book_md5}", params={"book_id": MD5_BOOK_ALIAS}
    ).json()
    assert [row["book_id"] for row in other["books"]] == [MD5_BOOK_ALIAS]
    assert other["chapters"][0]["voices"]
    assert other["voices"]

    assert client.get("/api/v1/reader/by-md5/" + "f" * 32).status_code == 404
    assert client.get("/api/v1/reader/by-md5/not-a-md5").status_code == 400


@needs_ffmpeg
def test_chapter_and_sentence_md5_lookup(client: TestClient) -> None:
    status = _setup_md5_books(client)
    book_md5 = status["md5"]
    chapter_md5 = status["chapters"][0]["md5"]

    # 章节 md5 全局查找
    hits = client.get(f"/api/v1/reader/by-chapter-md5/{chapter_md5}").json()
    assert hits["count"] >= 2  # 同一章在两本书里都登记过
    hit = next(item for item in hits["hits"] if item["book_id"] == MD5_BOOK)
    assert hit["chapter_index"] == 0
    assert hit["voices"][0]["chunks_done"] == 1

    # 书内按章节 md5 拿逐句 md5 + 时间轴
    detail = client.get(
        f"/api/v1/reader/by-md5/{book_md5}/chapters/{chapter_md5}"
    ).json()
    assert detail["book"]["book_id"] == MD5_BOOK
    sentence_rows = detail["sentence_md5s"]
    assert [row["text"] for row in sentence_rows] == ["第一句。", "第二句。", "第三句。"]
    assert all(identity.is_md5(row["md5"]) for row in sentence_rows)
    assert [row["start_ms"] for row in sentence_rows] == sorted(
        row["start_ms"] for row in sentence_rows
    )

    # 句子 md5 匹配（文本 / md5 两种入参）
    known = [row["md5"] for row in sentence_rows]
    by_text = client.post(
        f"/api/v1/reader/by-md5/{book_md5}/match",
        json={"sentences": ["第一句。", "第二句。", "完全不存在的一句。"]},
    ).json()
    assert by_text["requested"] == 3 and by_text["matched"] == 2
    assert [item["md5"] for item in by_text["hits"]] == known[:2]
    assert by_text["missing"][0]["text"] == "完全不存在的一句。"

    by_md5 = client.post(
        f"/api/v1/reader/by-md5/{book_md5}/match", json={"md5s": known}
    ).json()
    assert by_md5["matched"] == 3
    assert all(item["chunk"] == 0 for item in by_md5["hits"])

    # 按章节 md5 下载这一章
    export = client.get(f"/api/v1/reader/by-chapter-md5/{chapter_md5}/export")
    assert export.status_code == 200
    assert export.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(export.content)) as zf:
        names = zf.namelist()
        root = names[0].split("/", 1)[0]
        manifest = json.loads(zf.read(f"{root}/manifest.json"))
        assert [row["index"] for row in manifest["chapters"]] == [0]
        assert manifest["chapters"][0]["md5"] == chapter_md5
        assert manifest["book"]["md5"] == book_md5
        chunk_row = manifest["chapters"][0]["chunks"][0]
        assert identity.is_md5(chunk_row["md5"])
        chunk_manifest = json.loads(zf.read(f"{root}/{chunk_row['manifest']}"))
        assert chunk_manifest["md5"] == chunk_row["md5"]
        assert all(identity.is_md5(seg["md5"]) for seg in chunk_manifest["segments"])
        book_payload = json.loads(zf.read(f"{root}/book.json"))
        assert identity.book_md5(book_payload["chapters"]) == book_md5

    # 按书 md5 + 章节 md5 下载
    export2 = client.get(
        f"/api/v1/reader/by-md5/{book_md5}/export",
        params={"chapter_md5s": chapter_md5},
    )
    assert export2.status_code == 200

    client.delete(f"/api/v1/reader/books/{MD5_BOOK}")
    client.delete(f"/api/v1/reader/books/{MD5_BOOK_ALIAS}")


@needs_ffmpeg
def test_source_file_md5_and_text_md5_lookup(client: TestClient, monkeypatch) -> None:
    """有源文件的书额外暴露 file_md5 / text_md5，三种 md5 都能查到同一本。"""
    novels = paths.data_dir() / "novels"
    novels.mkdir(parents=True, exist_ok=True)
    novel = novels / "md5测试.txt"
    raw = "第一章 起\n第一句。\n第二句。\n\n第二章 承\n第三句。\n"
    novel.write_bytes(raw.encode("gbk"))  # GBK：解码后 text_md5 仍稳定
    monkeypatch.setenv("NOVEL_TTS_NOVELS_DIR", str(novels))
    book_id = "bk_pytest_source"
    client.delete(f"/api/v1/reader/books/{book_id}")
    shelf = client.get("/api/v1/reader/shelf").json()
    item = next(entry for entry in shelf["novels"] if entry["path"] == str(novel))
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "md5测试",
            "total": 1,
            "source_novel_id": item["id"],
            "chapters": [
                {"index": 0, "title": "第一章 起", "sentences": ["第一句。", "第二句。"]}
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["file_md5"] == hashlib.md5(novel.read_bytes()).hexdigest()
    expected_text = identity.text_md5(identity.normalize_text(raw))
    assert data["text_md5"] == expected_text, (data["text_md5"], expected_text)

    for value, field in (
        (data["md5"], "book_md5"),
        (data["file_md5"], "file_md5"),
        (data["text_md5"], "text_md5"),
    ):
        found = client.get(f"/api/v1/reader/by-md5/{value}")
        assert found.status_code == 200, (field, found.text)
        assert found.json()["query"]["matched_by"] == [field]
        assert found.json()["book"]["book_id"] == book_id

    client.delete(f"/api/v1/reader/books/{book_id}")
    novel.unlink(missing_ok=True)
    shutil.rmtree(novels, ignore_errors=True)


def _wait_md5_job(client: TestClient, book_md5: str, book_id: str, voice_id: str,
                  timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        job = client.get(
            f"/api/v1/reader/by-md5/{book_md5}/job",
            params={"book_id": book_id, "voice": voice_id},
        ).json()
        last = job
        if job.get("status") not in {"running", "queued"}:
            return job
        time.sleep(0.15)
    raise AssertionError(f"任务超时: {last}")


@needs_ffmpeg
def test_batch_chapter_md5_and_synth_by_book_md5(client: TestClient) -> None:
    """一次查很多章节 md5；只凭书 md5 + 音色就触发合成、轮询、查状态。"""
    voices = _active_voices(client)
    book_id = "bk_pytest_batch_md5"
    client.delete(f"/api/v1/reader/books/{book_id}")
    chapters = [
        {"index": 0, "title": "第一章 起", "sentences": ["甲开门。", "乙关窗。"]},
        {"index": 1, "title": "第二章 承", "sentences": ["丙出门。", "丁回家。"]},
    ]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={"name": "pytest 批量 md5", "total": 2, "chapters": chapters},
    )
    assert resp.status_code == 200, resp.text
    status = resp.json()
    book_md5 = status["md5"]
    chapter_md5s = [row["md5"] for row in status["chapters"]]
    assert len(set(chapter_md5s)) == 2
    unknown = "f" * 32

    # 还没生成音频：批量查询能命中章节 md5，但 voices 为空
    batch = client.post(
        "/api/v1/reader/by-chapter-md5",
        json={"md5s": chapter_md5s + [unknown], "book_id": book_id},
    )
    assert batch.status_code == 200, batch.text
    payload = batch.json()
    assert payload["requested"] == 3 and payload["matched"] == 2
    assert payload["missing"] == [unknown]
    hit = next(row for row in payload["by_md5"][chapter_md5s[1]] if row["book_id"] == book_id)
    assert hit["chapter_index"] == 1 and hit["voices"] == []
    assert client.post("/api/v1/reader/by-chapter-md5", json={"md5s": []}).status_code == 400
    assert client.post(
        "/api/v1/reader/by-chapter-md5", json={"md5s": ["not-a-md5"]}
    ).status_code == 400

    # 按书 md5 触发合成：用章节 md5 选第二章
    started = client.post(
        f"/api/v1/reader/by-md5/{book_md5}/job",
        json={
            "book_id": book_id,
            "voice_id": voices[0]["voice_id"],
            "chapter_md5s": [chapter_md5s[1]],
            "speed": 1.0,
            "engine": "mock",
        },
    )
    assert started.status_code == 200, started.text
    started_data = started.json()
    assert started_data["book_id"] == book_id
    assert started_data["chapter_indices"] == [1]
    variant = started_data["job"]["variant_id"]
    assert started_data["job"]["total"] == 1
    job = _wait_md5_job(client, book_md5, book_id, voices[0]["voice_id"])
    assert job["status"] == "done" and job["done"] == 1

    # 只生成了第二章：状态按书 md5 取，done_chapters = 1
    st = client.get(
        f"/api/v1/reader/by-md5/{book_md5}/status",
        params={"book_id": book_id, "voice": voices[0]["voice_id"]},
    )
    assert st.status_code == 200, st.text
    assert st.json()["done_chapters"] == 1
    assert st.json()["variant_id"] == variant

    # 批量章节 md5 现在能拿到音色单元数据
    batch2 = client.post(
        "/api/v1/reader/by-chapter-md5", json={"md5s": chapter_md5s, "book_id": book_id}
    ).json()
    cell = batch2["by_md5"][chapter_md5s[1]][0]["voices"][0]
    assert cell["variant_id"] == variant and cell["chunks_done"] == 1
    assert batch2["by_md5"][chapter_md5s[0]][0]["voices"] == []

    # 未知 md5 / 未知章节 md5 / 未知音色都给出明确错误
    assert client.post(
        f"/api/v1/reader/by-md5/{unknown}/job", json={"voice_id": voices[0]["voice_id"]}
    ).status_code == 404
    assert client.post(
        f"/api/v1/reader/by-md5/{book_md5}/job",
        json={"book_id": book_id, "voice_id": voices[0]["voice_id"], "chapter_md5s": [unknown]},
    ).status_code == 404
    idle = client.get(
        f"/api/v1/reader/by-md5/{book_md5}/job",
        params={"book_id": book_id, "voice": "v_not_exists"},
    ).json()
    assert idle["status"] == "idle"

    client.delete(f"/api/v1/reader/books/{book_id}")


# --------------------------------------------------------------------------- #
# 生成类型（格式/码率）与历史数据压缩
# --------------------------------------------------------------------------- #
def test_format_catalog_sorted_with_platform_support(client: TestClient) -> None:
    data = client.get("/api/v1/reader/config").json()
    profiles = data["profiles"]
    assert profiles, "应该至少有一个可选生成类型"
    # 按压缩率从高到低（占 PCM 比例从小到大）排序
    percents = [item["percent_of_pcm"] for item in profiles]
    assert percents == sorted(percents)
    by_id = {item["id"]: item for item in profiles}
    assert by_id["opus-16"]["format"] == "opus"
    assert by_id["opus-16"]["supports_windows"] is True
    assert by_id["opus-16"]["supports_macos"] is False
    assert by_id["m4a-48"]["format"] == "m4a"
    assert by_id["m4a-48"]["supports_windows"] is True
    assert by_id["m4a-48"]["supports_macos"] is True
    assert by_id["opus-24"]["default"] is True
    assert by_id["opus-24"]["bytes_per_hour"] < by_id["m4a-48"]["bytes_per_hour"]


@needs_ffmpeg
def test_format_setting_controls_new_chunks(client: TestClient, voice_id: str) -> None:
    try:
        changed = client.put(
            "/api/v1/reader/settings", json={"profile": "m4a-48"}
        )
        assert changed.status_code == 200, changed.text
        settings = changed.json()["settings"]
        assert settings["format"] == "m4a"
        assert settings["bitrate"] == 48000

        client.delete(f"/api/v1/reader/books/{BOOK_ID}")
        _register(client)
        job = client.post(
            f"/api/v1/reader/books/{BOOK_ID}/job",
            json={"voice_id": voice_id, "speed": 1.0, "engine": "mock"},
        )
        assert job.status_code == 200, job.text
        assert job.json()["format"] == "m4a"
        _wait_job(client)

        manifest = client.get(
            f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest"
        ).json()
        assert manifest["format"] == "m4a"
        assert manifest["ext"] == "m4a"
        assert manifest["bitrate"] == 48000
        audio_resp = client.get(
            f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/audio"
        )
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"] == "audio/mp4"
        assert audio_resp.headers["x-audio-format"] == "m4a"

        # 历史体积统计 + 目标压缩预估（只读）
        storage = client.get(
            "/api/v1/reader/storage",
            params={"book_id": BOOK_ID, "profile": "opus-16"},
        )
        assert storage.status_code == 200, storage.text
        data = storage.json()
        assert data["inventory"]["bytes"] > 0
        assert data["target"]["format"] == "opus"
        assert data["would_convert"] >= 1
        assert data["bytes_after_total"] < data["inventory"]["bytes"]

        # 单次任务也可以覆盖预设，而不改全局设置
        client.delete(f"/api/v1/reader/books/{BOOK_ID}")
        _register(client)
        job2 = client.post(
            f"/api/v1/reader/books/{BOOK_ID}/job",
            json={"voice_id": voice_id, "speed": 1.0, "engine": "mock", "profile": "mp3-48"},
        ).json()
        assert job2["format"] == "mp3"
        _wait_job(client)
        manifest2 = client.get(
            f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest"
        ).json()
        assert manifest2["format"] == "mp3"
        assert manifest2["bitrate"] == 48000
        assert "mp3" in manifest2["ext"]
    finally:
        client.put("/api/v1/reader/settings", json={"profile": "opus-24"})


@needs_ffmpeg
def test_storage_compact_job_recompresses_history(client: TestClient, voice_id: str) -> None:
    client.put("/api/v1/reader/settings", json={"profile": "opus-24"})
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")
    _register(client)
    job = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/job",
        json={"voice_id": voice_id, "speed": 1.0, "engine": "mock"},
    )
    assert job.status_code == 200, job.text
    _wait_job(client)
    manifest_before = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest"
    ).json()
    assert manifest_before["bitrate"] == 24000

    started = client.post(
        "/api/v1/reader/storage/compact", json={"profile": "opus-16"}
    )
    assert started.status_code == 200, started.text
    deadline = time.time() + 60.0
    last: dict = {}
    while time.time() < deadline:
        job = client.get("/api/v1/reader/storage/compact").json().get("job") or {}
        last = job
        if job.get("status") not in {"running", None}:
            break
        time.sleep(0.15)
    assert last.get("status") == "done", last
    assert last.get("converted", 0) >= 1
    assert last.get("bytes_after", 0) < last.get("bytes_before", 0)

    manifest_after = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/manifest"
    ).json()
    assert manifest_after["format"] == "opus"
    assert manifest_after["bitrate"] == 16000
    assert manifest_after["bytes"] < manifest_before["bytes"]
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")


def test_resync_chapters_from_source_rebuilds_old_book(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "book.txt"
    source.write_text(
        "第一部\n序言（节选）\n\n    这些文字本来应该叫历史的。\n",
        encoding="utf-8",
    )
    meta = {
        "total": 1,
        "chapters": {
            "0": {
                "index": 0,
                "title": "正文",
                "sentences": ["旧分章。"],
                "hash": "old",
            }
        },
    }
    purged: list[int] = []
    monkeypatch.setattr(
        library, "_purge_chapter_files", lambda book_id, chapter: purged.append(chapter)
    )

    assert library._resync_chapters_from_source("bk_test", meta, source)
    assert list(meta["chapters"]) == ["0"]
    assert meta["chapters"]["0"]["title"] == "序言（节选）"
    assert meta["chapters"]["0"]["sentences"] == ["这些文字本来应该叫历史的。"]
    assert meta["total"] == 1
    assert purged == [0]
