"""后台「语料管理」：汇总 / 逐个电子书明细 / 按音色×章节多选删除。"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

BOOK_ID = "bk_pytest_corpus"
CHAPTERS = [
    {"index": 0, "title": "第一章 开端", "sentences": ["第一句。", "第二句。", "第三句。"]},
    {"index": 1, "title": "第二章 承接", "sentences": ["第四句。", "第五句。"]},
    {"index": 2, "title": "第三章 收尾", "sentences": ["第六句。"]},
]


@pytest.fixture(scope="module")
def client() -> TestClient:
    from novel_tts.api.app import app

    with TestClient(app) as test_client:
        yield test_client


def _two_voices(client: TestClient) -> tuple[dict, dict]:
    voices = [
        voice
        for voice in client.get("/api/v1/voices").json()["voices"]
        if voice["status"] != "draft"
    ]
    assert len(voices) >= 2, "语料管理测试需要至少两个音色"
    return voices[0], voices[1]


def _generate(client: TestClient, book_id: str, voice_id: str) -> dict:
    """用 mock 引擎 + WAV（不依赖 ffmpeg）生成整本书。"""
    resp = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={
            "voice_id": voice_id,
            "speed": 1.0,
            "engine": "mock",
            "format": "wav",
        },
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


def _setup(client: TestClient) -> tuple[dict, dict, dict[str, str]]:
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")
    resp = client.put(
        f"/api/v1/reader/books/{BOOK_ID}",
        json={"name": "pytest 语料管理", "total": len(CHAPTERS), "chapters": CHAPTERS},
    )
    assert resp.status_code == 200, resp.text
    voice_a, voice_b = _two_voices(client)
    variants: dict[str, str] = {}
    for voice in (voice_a, voice_b):
        status = _generate(client, BOOK_ID, voice["voice_id"])
        variants[voice["voice_id"]] = status["variant_id"]
    return voice_a, voice_b, variants


def _detail(client: TestClient) -> dict:
    resp = client.get(f"/api/v1/reader/books/{BOOK_ID}/corpus")
    assert resp.status_code == 200, resp.text
    return resp.json()


def _cleanup(client: TestClient) -> None:
    client.delete(f"/api/v1/reader/books/{BOOK_ID}")


def test_corpus_admin_page_and_overview(client: TestClient) -> None:
    page = client.get("/corpus")
    assert page.status_code == 200
    html = page.text
    for text in (
        "语料管理",
        "电子书",
        "章节列表",
        "AI 音色",
        "全选",
        "删除所选语料",
        "试听",
        "逐块播放",
    ):
        assert text in html, text
    assert client.get("/").text.find("/corpus") >= 0
    assert client.get("/batch").text.find("/corpus") >= 0

    voice_a, voice_b, variants = _setup(client)
    overview = client.get("/api/v1/reader/corpus")
    assert overview.status_code == 200, overview.text
    data = overview.json()
    book = next(item for item in data["books"] if item["book_id"] == BOOK_ID)
    assert book["voice_count"] == 2
    assert book["chunks_done"] == 6
    assert book["bytes"] > 0
    assert book["generating"] is False
    assert {voice["variant_id"] for voice in book["voices"]} == set(variants.values())
    assert data["book_count"] >= 1
    assert data["voice_count"] >= 2

    detail = _detail(client)
    assert [chapter["index"] for chapter in detail["chapters"]] == [0, 1, 2]
    assert detail["chapters"][0]["title"] == "第一章 开端"
    assert detail["chapters"][0]["sentences"] == 3
    assert len(detail["voices"]) == 2
    for voice in detail["voices"]:
        assert set(voice["chapters"].keys()) == {"0", "1", "2"}
        assert all(cell["chunks_done"] == 1 for cell in voice["chapters"].values())
        assert voice["chunks_done"] == 3

    # 试听走的是现有章节明细 + 块音频接口：选中的音色下块必须 ready 且可播放
    variant_a = variants[voice_a["voice_id"]]
    chapter = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0",
        params={"voice": variant_a},
    ).json()
    assert chapter["chunks_done"] == 1
    assert chapter["chunks"][0]["ready"] is True
    audio = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/0/chunks/0/audio",
        params={"voice": variant_a},
    )
    assert audio.status_code == 200
    assert audio.content[:4] == b"RIFF"
    _cleanup(client)


def test_delete_corpus_selected_chapter_keeps_others(client: TestClient) -> None:
    voice_a, voice_b, variants = _setup(client)
    variant_a = variants[voice_a["voice_id"]]
    variant_b = variants[voice_b["voice_id"]]
    url = f"/api/v1/reader/books/{BOOK_ID}/corpus/delete"

    resp = client.post(url, json={"voices": [variant_a], "chapters": [1]})
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert result["scope"] == "chapters"
    assert result["deleted_variants"] == []
    assert result["deleted_chapters"] == 1
    assert result["deleted_chunks"] == 1
    assert result["freed_bytes"] > 0

    after = _detail(client)
    voices = {voice["variant_id"]: voice for voice in after["voices"]}
    assert set(voices) == {variant_a, variant_b}
    assert set(voices[variant_a]["chapters"].keys()) == {"0", "2"}
    assert set(voices[variant_b]["chapters"].keys()) == {"0", "1", "2"}
    assert voices[variant_b]["chunks_done"] == 3

    # 删除后该音色该章不能再试听（没有 ready 块）
    chapter = client.get(
        f"/api/v1/reader/books/{BOOK_ID}/chapters/1",
        params={"voice": variant_a},
    ).json()
    assert chapter["chunks_done"] == 0

    # 整本音色（chapters 不传）→ 整套语料删除
    resp2 = client.post(url, json={"voices": [variant_b], "chapters": None})
    assert resp2.status_code == 200, resp2.text
    result2 = resp2.json()
    assert result2["scope"] == "voices"
    assert result2["deleted_variants"] == [variant_b]
    assert result2["deleted_chapters"] == 3
    assert result2["deleted_chunks"] == 3
    after2 = _detail(client)
    assert [voice["variant_id"] for voice in after2["voices"]] == [variant_a]
    _cleanup(client)


def test_delete_corpus_full_chapter_list_deletes_whole_voice(client: TestClient) -> None:
    voice_a, _voice_b, variants = _setup(client)
    variant_a = variants[voice_a["voice_id"]]
    resp = client.post(
        f"/api/v1/reader/books/{BOOK_ID}/corpus/delete",
        json={"voices": [variant_a], "chapters": [2, 0, 1]},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert result["scope"] == "voices"
    assert result["deleted_variants"] == [variant_a]
    assert result["deleted_chapters"] == 3
    after = _detail(client)
    assert variant_a not in {voice["variant_id"] for voice in after["voices"]}
    _cleanup(client)


def test_deleting_all_corpus_keeps_book_in_registered_list(client: TestClient) -> None:
    """语料管理里删除整本语料只删朗读数据，电子书仍留在已收录列表（批量合成页可见）。"""
    _voice_a, _voice_b, variants = _setup(client)
    url = f"/api/v1/reader/books/{BOOK_ID}/corpus/delete"
    for variant in variants.values():
        resp = client.post(url, json={"voices": [variant], "chapters": None})
        assert resp.status_code == 200, resp.text
    assert client.get(f"/api/v1/reader/books/{BOOK_ID}/corpus").json()["voices"] == []

    listed = client.get("/api/v1/reader/books").json()["books"]
    book = next((item for item in listed if item["book_id"] == BOOK_ID), None)
    assert book is not None, "删除语料后电子书不应从已收录列表消失"
    assert book["variants"] == 0
    assert book["total"] == len(CHAPTERS)

    # 批量合成页仍能选到这本书并列出章节
    status = client.get(f"/api/v1/reader/books/{BOOK_ID}/status").json()
    assert len(status["chapters"]) == len(CHAPTERS)
    assert all(chapter["ready"] is False for chapter in status["chapters"])

    # 批量合成页的电子书列表接口返回它
    assert client.get("/batch").text.find("/api/v1/reader/books") >= 0
    _cleanup(client)


def test_corpus_page_bulk_delete_calls_corpus_delete(client: TestClient) -> None:
    """整本删除按钮走语料删除接口，不能删掉电子书登记。"""
    html = client.get("/corpus").text
    assert "/corpus/delete" in html
    assert "保留电子书登记" in html


def test_delete_corpus_validation(client: TestClient) -> None:
    voice_a, _voice_b, variants = _setup(client)
    variant_a = variants[voice_a["voice_id"]]
    url = f"/api/v1/reader/books/{BOOK_ID}/corpus/delete"

    assert client.post(url, json={"voices": [], "chapters": [0]}).status_code == 400
    assert client.post(url, json={"voices": [variant_a], "chapters": []}).status_code == 400
    assert (
        client.post(url, json={"voices": ["no-such-variant"], "chapters": [0]}).status_code
        == 404
    )
    assert client.post(url, json={"voices": [variant_a], "chapters": [99]}).status_code == 404
    assert (
        client.post(
            "/api/v1/reader/books/bk_not_exists/corpus/delete",
            json={"voices": [variant_a], "chapters": [0]},
        ).status_code
        == 404
    )
    assert client.get("/api/v1/reader/books/bk_not_exists/corpus").status_code == 404

    detail = _detail(client)
    assert all(len(voice["chapters"]) == 3 for voice in detail["voices"])
    _cleanup(client)


def test_overview_skips_books_without_corpus(client: TestClient) -> None:
    empty_id = "bk_pytest_corpus_empty"
    client.delete(f"/api/v1/reader/books/{empty_id}")
    resp = client.put(
        f"/api/v1/reader/books/{empty_id}",
        json={"name": "pytest 空语料", "total": 1, "chapters": [CHAPTERS[0]]},
    )
    assert resp.status_code == 200, resp.text
    data = client.get("/api/v1/reader/corpus").json()
    assert all(book["book_id"] != empty_id for book in data["books"])
    client.delete(f"/api/v1/reader/books/{empty_id}")


def test_job_exposes_batch_progress_while_synthesizing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跨块合并的长批次合成中，任务要能给出批内进度（页面不再看起来卡死）。"""
    import numpy as np

    from novel_tts.services import synth as synth_service

    book_id = "bk_pytest_corpus_progress"
    client.delete(f"/api/v1/reader/books/{book_id}")
    sentences = ["进度测试第一句。", "进度测试第二句。", "进度测试第三句。", "进度测试第四句。", "进度测试第五句。"]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "pytest 批内进度",
            "total": 1,
            "chapters": [{"index": 0, "title": "第一章", "sentences": sentences}],
        },
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]

    def fake_streaming(
        groups,
        voice_arg,
        speed=1.0,
        engine_name=None,
        sample_rate=24000,
        sampling=None,
        auto_markup=True,
        progress=None,
        on_group=None,
        should_stop=None,
        **kwargs,
    ):
        total = sum(len(group) for group in groups)
        if progress is not None:
            progress(2, total)
        time.sleep(0.8)
        results = []
        for group in groups:
            segments = [
                synth_service.SegmentInfo(
                    text=text,
                    start_ms=i * 100,
                    duration_ms=100,
                    pause_after_ms=0,
                    index=i,
                )
                for i, text in enumerate(group)
            ]
            results.append(
                synth_service.SynthResult(
                    audio=np.full(int(sample_rate * 0.1) * len(group), 0.05, dtype=np.float32),
                    sample_rate=sample_rate,
                    cache_key="",
                    cached=False,
                    engine="mock",
                    elapsed_ms=1,
                    segments=segments,
                )
            )
        for idx, result in enumerate(results):
            if on_group is not None:
                on_group(idx, result)
        return {"stopped": False, "parts": total, "groups": len(groups)}

    monkeypatch.setattr(synth_service, "synthesize_groups_streaming", fake_streaming)
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "engine": "mock", "format": "wav"},
    )
    assert started.status_code == 200, started.text

    batch = None
    deadline = time.time() + 10.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("batch"):
            batch = job["batch"]
            break
        if job.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.05)
    assert batch is not None, "运行中应能读到 job.batch 批内进度"
    assert batch == {"done": 2, "total": 5, "chunks": 1}

    job = {}
    deadline = time.time() + 10.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.05)
    assert job.get("status") == "done", job
    assert job.get("batch") is None
    assert job.get("done_chars") == sum(len(sentence) for sentence in sentences)
    client.delete(f"/api/v1/reader/books/{book_id}")


def test_reader_pool_spanning_chapters_is_synthesized_together(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """批量预生成不需要首块优先：跨章节的块直接合并成一个句池。"""
    import numpy as np

    from novel_tts.services import synth as synth_service

    book_id = "bk_pytest_corpus_first"
    client.delete(f"/api/v1/reader/books/{book_id}")
    chapters = [
        {"index": i, "title": f"第 {i + 1} 章", "sentences": [f"第 {i + 1} 章唯一一句。"]}
        for i in range(3)
    ]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={"name": "pytest 首块", "total": 3, "chapters": chapters},
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]
    calls: list[list[int]] = []

    def fake_streaming(groups, *args, on_group=None, progress=None, should_stop=None, **kwargs):
        calls.append([len(group) for group in groups])
        results = _fake_group_results(groups)
        for idx, result in enumerate(results):
            if on_group is not None:
                on_group(idx, result)
        return {"stopped": False, "parts": sum(len(g) for g in groups), "groups": len(groups)}

    monkeypatch.setattr(synth_service, "synthesize_groups_streaming", fake_streaming)
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "engine": "mock", "format": "wav"},
    )
    assert started.status_code == 200, started.text
    job = {}
    deadline = time.time() + 10.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.05)
    assert job.get("status") == "done", job
    # 3 个章节的 3 个块合并在一个句池里合成
    assert calls == [[1, 1, 1]]
    client.delete(f"/api/v1/reader/books/{book_id}")


def test_reader_pool_default_matches_documented_batch_multiple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """句池默认应为文档中的 batch×6（批 32 → 192 句），且允许环境变量覆盖。"""
    from types import SimpleNamespace

    from novel_tts.services import library as library_service

    monkeypatch.delenv("NOVEL_TTS_READER_GROUP_SENTENCES", raising=False)
    monkeypatch.setattr(library_service, "settings", SimpleNamespace(batch_size=32))
    assert library_service._reader_group_sentences() == 192

    monkeypatch.setattr(library_service, "settings", SimpleNamespace(batch_size=6))
    assert library_service._reader_group_sentences() == 36

    monkeypatch.setenv("NOVEL_TTS_READER_GROUP_SENTENCES", "500")
    assert library_service._reader_group_sentences() == 500


def test_reader_window_chars_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from novel_tts.services import library as library_service

    monkeypatch.delenv("NOVEL_TTS_READER_WINDOW_CHARS", raising=False)
    monkeypatch.setattr(library_service, "settings", SimpleNamespace(batch_size=32))
    assert library_service._reader_window_chars() == 0
    monkeypatch.setenv("NOVEL_TTS_READER_WINDOW_CHARS", "200000")
    assert library_service._reader_window_chars() == 200_000
    monkeypatch.setenv("NOVEL_TTS_READER_WINDOW_CHARS", "0")
    assert library_service._reader_window_chars() == 0


def test_public_job_progress_uses_intermediate_synthesis_stats() -> None:
    from novel_tts.services import library as library_service

    job = {
        "status": "running",
        "started_at_ts": time.time() - 10,
        "total": 10,
        "done": 0,
        "skipped": 0,
        "total_chars": 1000,
        "done_chars": 700,
        "pending_chars": 500,
        "pending_sentences": 10,
        "total_sentences": 10,
        "done_sentences": 7,
        "synth_done": 3,
        "task_chars_done": 200,
        "task_sentences_done": 7,
        "saved_chars": 0,
        "saved_sentences": 0,
        "rtf_synth_ms": 2000,
        "rtf_audio_ms": 40000,
        "batch": {"done": 4, "total": 8},
    }
    out = library_service._public_job(job)
    assert out["chunks_total"] == 10
    assert out["chunks_done"] == 3
    assert out["task_chars_total"] == 500
    assert out["task_chars_done"] == 200
    assert out["intermediate_chunks"] == 3
    assert out["intermediate_chars"] == 200
    assert out["intermediate_sentences"] == 7
    assert out["rtf"] == 0.05
    # 已有 500 字、本次已合成 200 字、剩余待合成 300 字 → 约 15 秒
    assert out["eta_sec"] == pytest.approx(15, abs=1)


def test_public_job_intermediate_chunks_counts_partial_chunks() -> None:
    """中间态块数按已有 .part 的块统计，不要求整块片段凑齐或已组装。"""
    from novel_tts.services import library as library_service

    job = {
        "status": "running",
        "started_at_ts": time.time() - 5,
        "total": 10,
        "done": 0,
        "synth_done": 0,
        "partial_chunks": 4,
        "pending_chars": 1000,
        "pending_sentences": 20,
        "task_chars_done": 30,
        "task_sentences_done": 0,
        "saved_chars": 0,
        "saved_sentences": 0,
        "rtf_synth_ms": 100,
        "rtf_audio_ms": 10000,
    }
    out = library_service._public_job(job)
    assert out["intermediate_chunks"] == 4
    assert out["intermediate_chars"] == 30
    assert out["intermediate_sentences"] == 0

    # 真实合成路径：直接采用 .part 中间文件累计的字数/句子数/块数。
    job.update(
        {
            "partial_parts_seen": True,
            "partial_chunks": 6,
            "partial_chars": 456,
            "partial_sentences": 3,
        }
    )
    out = library_service._public_job(job)
    assert out["intermediate_chunks"] == 6
    assert out["intermediate_chars"] == 456
    assert out["intermediate_sentences"] == 3


def test_public_job_eta_uses_calibration_and_live_rtf(monkeypatch) -> None:
    """ETA 用校准音频时长 × 当前任务 RTF，不再用早期 done_chars 外推。"""
    from novel_tts.services import library as library_service

    monkeypatch.setattr(
        library_service.estimate_service,
        "predict",
        lambda *args, **kwargs: {"estimated_ms": 100_000, "estimated_audio_ms": 200_000},
    )
    job = {
        "status": "running",
        "started_at_ts": time.time() - 10,
        "voice_id": "v_pytest_eta",
        "engine": "qwen3tts",
        "speed": 1.0,
        "total": 10,
        "done": 0,
        "pending_chars": 1000,
        "pending_sentences": 10,
        "task_chars_done": 100,
        "task_sentences_done": 1,
        "saved_chars": 0,
        "saved_sentences": 0,
        # 当前任务实测 RTF = 400 / 10000 = 0.04
        "rtf_synth_ms": 400,
        "rtf_audio_ms": 10000,
    }
    out = library_service._public_job(job)
    # 剩余 900 字对应校准音频 200s（predict 桩固定返回），× 0.04 = 8s
    assert out["eta_sec"] == pytest.approx(8.0, abs=0.1)


def test_streaming_job_cleans_partial_files_after_saving(client: TestClient) -> None:
    from novel_tts.services import library as library_service

    book_id = "bk_pytest_partial_clean"
    client.delete(f"/api/v1/reader/books/{book_id}")
    sentences = [f"第 {i + 1} 条测试句子。" for i in range(12)]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "pytest 中间片段清理",
            "total": 1,
            "chapters": [{"index": 0, "title": "第一章", "sentences": sentences}],
        },
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "engine": "mock", "format": "wav"},
    )
    assert started.status_code == 200, started.text
    variant = started.json().get("variant_id")
    assert variant
    job = {}
    deadline = time.time() + 15.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.05)
    assert job.get("status") == "done", job
    assert job.get("done_sentences") == len(sentences)
    assert job.get("done_chars") == sum(len(sentence) for sentence in sentences)
    assert job.get("synth_batches_total", 0) > 0
    assert job.get("synth_batches_done") == job.get("synth_batches_total")
    partial_dir = library_service._variant_dir(book_id, variant) / "partial"
    assert not partial_dir.exists() or not list(partial_dir.glob("*.part"))
    client.delete(f"/api/v1/reader/books/{book_id}")


def test_resume_adopts_historical_params_from_partial_header(client: TestClient) -> None:
    from novel_tts.services import library as library_service
    from novel_tts.services import partials
    from novel_tts.services.sampling import SamplingParams

    book_id = "bk_pytest_partial_params"
    client.delete(f"/api/v1/reader/books/{book_id}")
    sentence = "历史参数测试句子。"
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "pytest 中间态参数",
            "total": 1,
            "chapters": [{"index": 0, "title": "第一章", "sentences": [sentence]}],
        },
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]
    variant = library_service.variant_id_for(voice["voice_id"], 1.0)
    partial_dir = library_service._variant_dir(book_id, variant) / "partial"
    sampling = SamplingParams.defaults().canonical()
    sampling["temperature"] = 0.3
    sampling["seed"] = 123
    params = {
        "engine": "mock",
        "engine_version": "1",
        "voice_id": voice["voice_id"],
        "voice_content_hash": str(voice.get("content_hash") or ""),
        "ref_text": "",
        "design": voice.get("design") or {},
        "attributes": voice.get("attributes") or {},
        "speed": 1.0,
        "sample_rate": 16000,
        "sampling": sampling,
        "auto_markup": False,
        "markup_version": 0,
        "pipeline_version": 0,
    }
    handle, _parts = partials.open_for_resume(
        partials.part_path(partial_dir, 0, 0),
        library_service._hash_sentences([sentence]),
        "historical-config",
        params,
    )
    handle.close()
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "speed": 1.0, "format": "wav"},
    )
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["resume_partial_chunks"] == 1
    assert job["sampling"]["temperature"] == 0.3
    assert job["sampling"]["seed"] == 123
    assert job["auto_markup"] is False
    assert job["sample_rate"] == 16000
    assert job["engine"] == "mock"
    deadline = time.time() + 15.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        current = status.get("job") or {}
        if current.get("status") not in {"running", "queued"}:
            assert current.get("status") == "done", current
            break
        time.sleep(0.05)
    client.delete(f"/api/v1/reader/books/{book_id}")


def test_corpus_detail_and_delete_partials(client: TestClient) -> None:
    from novel_tts.services import library as library_service
    from novel_tts.services import partials

    book_id = "bk_pytest_partial_delete"
    client.delete(f"/api/v1/reader/books/{book_id}")
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "pytest 中间数据删除",
            "total": 1,
            "chapters": [{"index": 0, "title": "第一章", "sentences": ["中间数据。"]}],
        },
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]
    variant = library_service.variant_id_for(voice["voice_id"], 1.0)
    partial_dir = library_service._variant_dir(book_id, variant) / "partial"
    path = partials.part_path(partial_dir, 0, 0)
    handle, _parts = partials.open_for_resume(
        path, "old-hash", "old-config", {"engine": "mock"}
    )
    handle.write(b"partial-audio-bytes")
    handle.close()
    expected_bytes = path.stat().st_size

    detail = client.get(f"/api/v1/reader/books/{book_id}/corpus").json()
    assert detail["partial_files"] == 1
    assert detail["partial_bytes"] == expected_bytes

    deleted = client.post(f"/api/v1/reader/books/{book_id}/corpus/partials/delete")
    assert deleted.status_code == 200, deleted.text
    payload = deleted.json()
    assert payload["deleted_files"] == 1
    assert payload["freed_bytes"] == expected_bytes
    assert not path.exists()
    assert client.get(f"/api/v1/reader/books/{book_id}/corpus").json()["partial_files"] == 0
    client.delete(f"/api/v1/reader/books/{book_id}")


def _fake_group_results(groups, sample_rate: int = 24000):
    import numpy as np

    from novel_tts.services import synth as synth_service

    results = []
    for group in groups:
        segments = [
            synth_service.SegmentInfo(
                text=text,
                start_ms=i * 100,
                duration_ms=100,
                pause_after_ms=0,
                index=i,
            )
            for i, text in enumerate(group)
        ]
        results.append(
            synth_service.SynthResult(
                audio=np.full(2400, 0.05, dtype=np.float32),
                sample_rate=sample_rate,
                cache_key="",
                cached=False,
                engine="mock",
                elapsed_ms=1,
                segments=segments,
            )
        )
    return results


def test_encoding_and_writing_overlaps_next_batch_synthesis(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """写盘线程与下一批合成并行；任务要等块全部写完才算完成。"""
    from novel_tts.services import library as library_service
    from novel_tts.services import synth as synth_service

    book_id = "bk_pytest_corpus_pipeline"
    client.delete(f"/api/v1/reader/books/{book_id}")
    chapters = [
        {"index": i, "title": f"第 {i + 1} 章", "sentences": [f"管线测试第 {i + 1} 句。"]}
        for i in range(3)
    ]
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={"name": "pytest 写盘管线", "total": 3, "chapters": chapters},
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]
    events: list[tuple[float, str, object]] = []
    save_delays = 0

    def fake_streaming(groups, *args, on_group=None, progress=None, should_stop=None, **kwargs):
        events.append((time.perf_counter(), "synth_start", [len(g) for g in groups]))
        time.sleep(0.08)
        total = sum(len(g) for g in groups)
        if progress is not None:
            progress(total, total)
        results = _fake_group_results(groups)
        for idx, result in enumerate(results):
            if on_group is not None:
                on_group(idx, result)
            if idx == 0:
                # 第一块已交给写盘线程，这里模拟继续合成后面的块
                events.append((time.perf_counter(), "synth_next", None))
                time.sleep(0.08)
        return {"stopped": False, "parts": total, "groups": len(groups)}

    def fake_save(book_id_arg, variant, meta, chapter, chunk, first, sentences, result, *args, **kwargs):
        nonlocal save_delays
        save_delays += 1
        events.append((time.perf_counter(), "save_start", chunk))
        time.sleep(0.3)
        events.append((time.perf_counter(), "save_end", chunk))
        return {"chapter": chapter, "chunk": chunk}

    monkeypatch.setattr(synth_service, "synthesize_groups_streaming", fake_streaming)
    monkeypatch.setattr(library_service, "_save_chunk", fake_save)
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "engine": "mock", "format": "wav"},
    )
    assert started.status_code == 200, started.text
    job = {}
    done_at = 0.0
    deadline = time.time() + 15.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("status") not in {"running", "queued"}:
            done_at = time.perf_counter()
            break
        time.sleep(0.03)
    assert job.get("status") == "done", job
    assert job.get("done") == 3
    assert job.get("done_chars") == sum(len(c["sentences"][0]) for c in chapters)
    assert job.get("saving") is None

    synths = [ev for ev in events if ev[1] == "synth_start"]
    assert [ev[2] for ev in synths] == [[1, 1, 1]]
    assert save_delays == 3
    second_synth_start = next(ev[0] for ev in events if ev[1] == "synth_next")
    first_save_end = next(ev[0] for ev in events if ev[1] == "save_end")
    # 第一批的块还在写盘时，第二批合成已经开始了（真正并行，不是串行等待）
    assert second_synth_start < first_save_end, events
    # 任务状态要等最后一个块写完才变成 done
    last_save_end = max(ev[0] for ev in events if ev[1] == "save_end")
    assert done_at >= last_save_end - 0.05, (done_at, last_save_end)
    client.delete(f"/api/v1/reader/books/{book_id}")


def test_write_failure_marks_job_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """写盘线程失败要反映到任务状态上，不能静默标成完成。"""
    from novel_tts.services import library as library_service
    from novel_tts.services import synth as synth_service

    book_id = "bk_pytest_corpus_diskfail"
    client.delete(f"/api/v1/reader/books/{book_id}")
    resp = client.put(
        f"/api/v1/reader/books/{book_id}",
        json={
            "name": "pytest 写盘失败",
            "total": 1,
            "chapters": [{"index": 0, "title": "第一章", "sentences": ["磁盘写满测试。"]}],
        },
    )
    assert resp.status_code == 200, resp.text
    voice = _two_voices(client)[0]

    def fake_groups(groups, *args, **kwargs):
        return _fake_group_results(groups)

    def fake_save(*args, **kwargs):
        raise OSError("disk full (pytest)")

    monkeypatch.setattr(synth_service, "synthesize_groups", fake_groups)
    monkeypatch.setattr(library_service, "_save_chunk", fake_save)
    started = client.post(
        f"/api/v1/reader/books/{book_id}/job",
        json={"voice_id": voice["voice_id"], "engine": "mock", "format": "wav"},
    )
    assert started.status_code == 200, started.text
    job = {}
    deadline = time.time() + 10.0
    while time.time() < deadline:
        status = client.get(f"/api/v1/reader/books/{book_id}/status").json()
        job = status.get("job") or {}
        if job.get("status") not in {"running", "queued"}:
            break
        time.sleep(0.03)
    assert job.get("status") == "error", job
    assert "disk full" in (job.get("message") or "")
    assert job.get("done") == 0
    client.delete(f"/api/v1/reader/books/{book_id}")
