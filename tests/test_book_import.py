from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from novel_tts.platform import audio
from novel_tts.services import book_import

SAMPLE = (
    "第一卷 起\n"
    "第一章 开端\n"
    "他抬头看天，风很大。远处……有人喊了一声！\n"
    "“走吧。”他说。\n"
    "第二章 承接\n"
    "城门在身后缓缓关上。\n"
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_book_parser_matches_reader_identity() -> None:
    parsed = book_import.parse_book(SAMPLE)
    chapters = book_import.chapters_for_register(parsed)
    assert [c["title"] for c in chapters] == ["第一章 开端", "第二章 承接"]
    assert chapters[0]["sentences"] == [
        "他抬头看天，风很大。",
        "远处……",
        "有人喊了一声！",
        "“走吧。”他说。",
    ]
    assert (
        book_import.book_id_for("测试书", parsed["chapters"])
        == "bk_581c0900882b976baef366e451612396"
    )
    assert (
        book_import.book_id_for("另一个书名", parsed["chapters"])
        == "bk_581c0900882b976baef366e451612396"
    )


def test_indented_paragraphs_define_volume_and_chapter() -> None:
    text = (
        "第一部\n"
        "序言（节选）\n"
        "\n"
        "    这些文字本来应该叫历史的，可笔者能依靠的，只有自己的记忆了。\n"
        "    写出来缺乏历史的严谨。\n"
        "\n"
        "第二部\n"
        "后记\n"
        "\n"
        "    另一段正文。\n"
    )
    parsed = book_import.parse_book(text)
    assert [vol["title"] for vol in parsed["volumes"]] == ["第一部", "第二部"]
    assert [ch["title"] for ch in parsed["chapters"]] == ["序言（节选）", "后记"]
    assert [ch["vol"] for ch in parsed["chapters"]] == [0, 1]
    chapters = book_import.chapters_for_register(parsed)
    assert chapters[0]["sentences"] == [
        "这些文字本来应该叫历史的，可笔者能依靠的，只有自己的记忆了。",
        "写出来缺乏历史的严谨。",
    ]


def test_indented_single_heading_is_chapter() -> None:
    parsed = book_import.parse_book("开场白\n\n    第一段。\n    第二段。\n")
    assert [ch["title"] for ch in parsed["chapters"]] == ["开场白"]
    assert parsed["volumes"] == []


def test_indented_short_excerpt_keeps_original_titles() -> None:
    parsed = book_import.parse_book("卷一 起\n序言\n\n    短。\n")
    assert [vol["title"] for vol in parsed["volumes"]] == ["卷一 起"]
    assert [ch["title"] for ch in parsed["chapters"]] == ["序言"]


def test_mostly_unindented_text_keeps_regex_structure() -> None:
    text = (
        "第一章 甲\n"
        "    一句缩进的开头。\n"
        + "普通段落很长" * 80
        + "。\n"
        "第二章 乙\n普通正文。\n"
    )
    parsed = book_import.parse_book(text)
    assert [ch["title"] for ch in parsed["chapters"]] == ["第一章 甲", "第二章 乙"]


def test_indented_structure_keeps_long_unindented_line_as_body() -> None:
    long_line = "这是一行没有缩进的长正文" + "字" * 60 + "。"
    text = (
        "第一章 甲\n"
        + "    " + "正文" * 80 + "。\n"
        + long_line + "\n"
        + "    " + "后续" * 20 + "。\n"
        + "《全书完》\n"
        + "\n"
        + "    后记：收尾\n"
        + "    结尾正文。\n"
    )
    parsed = book_import.parse_book(text)
    assert [ch["title"] for ch in parsed["chapters"]] == ["第一章 甲", "后记：收尾"]
    assert long_line in parsed["chapters"][0]["text"]


def test_import_endpoint_creates_synthesizable_book(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/reader/import",
        params={"filename": "导入测试.txt"},
        content=SAMPLE.encode("utf-8"),
        headers={"content-type": "application/octet-stream"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["imported"] is True
    assert data["name"] == "导入测试"
    assert data["md5"] == "581c0900882b976baef366e451612396"
    assert data["chapters"][0]["md5"] == "96b019b1d825890314d9a678e2425dbc"
    assert Path(data["file"]).is_file()

    # 返回的 book_id 可以直接开始预生成
    status = client.get(f"/api/v1/reader/books/{data['book_id']}/status").json()
    assert status["total_chapters"] == 2
    assert status["md5"] == data["md5"]


def test_import_rejects_empty_body(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/reader/import",
        params={"filename": "空.txt"},
        content=b"",
    )
    assert resp.status_code == 400


def test_import_reuses_existing_book_by_signature(client: TestClient) -> None:
    content = (
        "第一章 签名测试\n"
        "山雨欲来风满楼，路上行人欲断魂。\n"
        "第二章 结尾\n"
        "故事到这里暂时结束。\n"
    ).encode("utf-8")
    first = client.post(
        "/api/v1/reader/import",
        params={"filename": "签名测试原书.txt"},
        content=content,
    )
    assert first.status_code == 200, first.text
    original = first.json()

    second = client.post(
        "/api/v1/reader/import",
        params={"filename": "签名测试副本.txt"},
        content=content,
    )
    assert second.status_code == 200, second.text
    reused = second.json()
    assert reused["imported"] is False
    assert reused["reused"] is True
    assert reused["matched"] is True
    assert reused["matched_by"] == "book_md5"
    assert reused["book_id"] == original["book_id"]
    assert reused["name"] == original["name"]
    assert reused["md5"] == original["md5"]
    assert reused["chapters"][0]["md5"] == original["chapters"][0]["md5"]
    assert "按已收录电子书处理" in reused["message"]

    books = client.get("/api/v1/reader/books").json()["books"]
    assert sum(1 for book in books if book.get("md5") == original["md5"]) == 1


def test_books_list_dedupes_same_content_registered_twice(client: TestClient) -> None:
    """同一本书被外部客户端用两个 book_id 登记时，书列表只显示一本。"""
    chapters = [
        {
            "index": 0,
            "title": "第一章 去重",
            "sentences": ["同一本书不应该在服务端书籍列表里出现两次。"],
        }
    ]
    payload = {"name": "去重测试", "total": 1, "chapters": chapters}
    book_ids = ("bk_dedupe_one", "bk_dedupe_two")
    try:
        md5s = []
        for book_id in book_ids:
            resp = client.put(f"/api/v1/reader/books/{book_id}", json=payload)
            assert resp.status_code == 200, resp.text
            md5s.append(resp.json()["md5"])
        assert md5s[0] == md5s[1]
        books = client.get("/api/v1/reader/books").json()["books"]
        assert sum(1 for book in books if book.get("md5") == md5s[0]) == 1
        # 两个 book_id 本身仍然可以单独访问，只是列表里折叠成一本
        for book_id in book_ids:
            assert client.get(f"/api/v1/reader/books/{book_id}/status").status_code == 200
    finally:
        for book_id in book_ids:
            client.delete(f"/api/v1/reader/books/{book_id}")


def test_md5_book_id_alias_becomes_primary(client: TestClient) -> None:
    legacy_id = "bk_pytest_legacy_id"
    payload = {
        "name": "md5 主 ID 测试",
        "total": 1,
        "chapters": [
            {"index": 0, "title": "第一章", "sentences": ["第一句。", "第二句。"]}
        ],
    }
    client.delete(f"/api/v1/reader/books/{legacy_id}")
    first = client.put(f"/api/v1/reader/books/{legacy_id}", json=payload)
    assert first.status_code == 200, first.text
    md5 = first.json()["md5"]
    new_id = "bk_" + md5
    client.delete(f"/api/v1/reader/books/{new_id}")
    try:
        renamed = dict(payload)
        renamed["name"] = "md5 主 ID 改名测试"
        second = client.put(f"/api/v1/reader/books/{new_id}", json=renamed)
        assert second.status_code == 200, second.text
        assert second.json()["book_id"] == new_id
        assert second.json()["storage_dir"] == first.json()["storage_dir"]

        books = client.get("/api/v1/reader/books").json()["books"]
        matched = [book for book in books if book.get("md5") == md5]
        assert len(matched) == 1
        assert matched[0]["book_id"] == new_id
        # 旧 ID 仍保留为兼容别名
        assert client.get(f"/api/v1/reader/books/{legacy_id}/status").status_code == 200
    finally:
        client.delete(f"/api/v1/reader/books/{new_id}")
        client.delete(f"/api/v1/reader/books/{legacy_id}")


def test_active_job_endpoint_returns_running_job(
    client: TestClient, monkeypatch
) -> None:
    from novel_tts.services import library

    content = (
        "第一章 当前任务\n"
        "当前正在合成的书应当能被批量合成页重新加载。\n"
    ).encode("utf-8")
    imported = client.post(
        "/api/v1/reader/import",
        params={"filename": "当前任务测试.txt"},
        content=content,
    ).json()
    book_id = imported["book_id"]
    monkeypatch.setitem(
        library._JOBS,
        book_id,
        {
            "book_id": book_id,
            "variant_id": "v_active-s0100",
            "status": "running",
            "voice_id": "v_active",
            "voice_name": "当前任务音色",
            "total": 2,
            "done": 1,
            "total_chars": 20,
            "done_chars": 10,
            "updated_at": "2026-01-01T00:00:00+00:00",
        },
    )
    data = client.get("/api/v1/reader/jobs/active").json()
    job = data["job"]
    assert job["book_id"] == book_id
    assert job["book_name"] == imported["name"]
    assert job["status"] == "running"
    assert job["voice_id"] == "v_active"
    assert job["variant_id"] == "v_active-s0100"


def test_config_last_task_defaults_to_latest_job(client: TestClient) -> None:
    from novel_tts.services import library

    content = (
        "第一章 最近任务\n"
        "页面默认选项应来自最近一次合成任务。\n"
    ).encode("utf-8")
    imported = client.post(
        "/api/v1/reader/import",
        params={"filename": "最近任务测试.txt"},
        content=content,
    ).json()
    book_id = imported["book_id"]
    variant = "v_last-s0100"
    directory = library._variant_dir(book_id, variant)
    directory.mkdir(parents=True, exist_ok=True)
    voices = library._load_voices(book_id)
    voices.setdefault("voices", {})[variant] = library._variant_meta(
        "v_last", "最近任务音色", 1.0, "mock", imported.get("chunk_sentences")
    )
    library._save_voices(book_id, voices)
    timestamp = "2099-01-01T00:00:00+00:00"
    job = {
        "book_id": book_id,
        "variant_id": variant,
        "status": "done",
        "voice_id": "v_last",
        "voice_name": "最近任务音色",
        "speed": 1.0,
        "profile": "opus-16",
        "format": "opus",
        "bitrate": 16000,
        "started_at": timestamp,
        "updated_at": timestamp,
    }
    job_file = directory / "job.json"
    job_file.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    try:
        last = client.get("/api/v1/reader/config").json()["last_task"]
        assert last["book_id"] == book_id
        assert last["voice_id"] == "v_last"
        assert last["profile"] == "opus-16"
        assert last["updated_at"] == timestamp

        # 旧任务没有 profile 字段时，用 format + bitrate 反推出语料类型
        job.pop("profile")
        job_file.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        last = client.get("/api/v1/reader/config").json()["last_task"]
        assert last["profile"] == "opus-16"
    finally:
        client.delete(f"/api/v1/reader/books/{book_id}")


def test_server_batch_page_is_available_without_download_stats(
    client: TestClient,
) -> None:
    resp = client.get("/batch")
    assert resp.status_code == 200
    html = resp.text
    assert "批量合成" in html
    assert "开始合成" in html
    assert "每千字耗时" in html
    assert "实时率 RTF" in html
    assert "纯合成耗时 ÷ 合成的语料可播放时长" in html
    assert "合成语料句子" in html
    assert "合成字数" in html
    assert "sentenceLine" in html
    assert "中间态临时数据块" in html
    assert "intermediateStat" in html
    assert "chapterStat" not in html
    assert "本地已有数据" in html
    assert "当前批" in html
    assert "句末停顿" in html
    assert "上传新 TXT" in html
    assert "选择已收录的电子书" in html
    assert "localBook" in html
    assert "/api/v1/reader/jobs/active" in html
    assert "resumeActiveJob" in html
    assert "last_task" in html
    assert html.index("音色与语料类型") < html.index("选择章节（默认全选）")
    assert "已下载块" not in html


@pytest.mark.skipif(not audio.ffmpeg_available(), reason="需要 ffmpeg")
def test_imported_book_can_start_and_poll_selected_voice(client: TestClient) -> None:
    imported = client.post(
        "/api/v1/reader/import",
        params={"filename": "页面合成流程.txt"},
        content=SAMPLE.encode("utf-8"),
    ).json()
    book_id = imported["book_id"]
    voice_id = client.get("/api/v1/voices").json()["voices"][0]["voice_id"]

    before = client.get(
        f"/api/v1/reader/books/{book_id}/status",
        params={"voice": voice_id},
    )
    assert before.status_code == 200

    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={
            "chapters": [0, 1],
            "voice_id": voice_id,
            "speed": 1.0,
            "engine": "mock",
            "profile": "opus-24",
            "overwrite": False,
        },
    )
    assert started.status_code == 200, started.text
    assert started.json()["total"] == 2

    import time

    deadline = time.time() + 30
    final: dict = {}
    while time.time() < deadline:
        status = client.get(
            f"/api/v1/reader/books/{book_id}/status",
            params={"voice": voice_id},
        ).json()
        final = status.get("job") or {}
        if final.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.15)
    assert final.get("status") == "done", final
    assert final.get("done_chapters") == 2
    assert status.get("voice_id") == voice_id

    stats = client.get("/api/v1/reader/synth-stats", params={"limit": 5}).json()
    assert stats["samples"] >= 1
    assert stats["synth_ms"] > 0
    assert stats["audio_ms"] > 0
    assert stats["rtf"] is not None
