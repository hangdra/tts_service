"""CUDA Graph 解码模块的纯逻辑测试（不加载模型、不需要 GPU）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from novel_tts.engines import qwen3tts_graph as qg  # noqa: E402


def test_sample_greedy_shape_and_argmax():
    logits = torch.zeros(2, 1, 5)
    logits[0, 0, 3] = 10.0
    logits[1, 0, 1] = 7.0
    out = qg._sample(logits, do_sample=False, top_k=None, top_p=None, temperature=None)
    assert tuple(out.shape) == (2, 1)
    assert out[0, 0].item() == 3
    assert out[1, 0].item() == 1


def test_sample_accepts_2d_logits():
    logits = torch.zeros(3, 4)
    logits[:, 2] = 5.0
    out = qg._sample(logits, do_sample=False, top_k=None, top_p=None, temperature=None)
    assert tuple(out.shape) == (3, 1)
    assert out[:, 0].tolist() == [2, 2, 2]


def test_sample_sampling_respects_top1_when_masked():
    # 只有一个候选在 top_k=1 内，必须被选中
    logits = torch.zeros(1, 1, 6)
    logits[0, 0, 4] = 3.0
    out = qg._sample(logits, do_sample=True, top_k=1, top_p=1.0, temperature=0.9)
    assert tuple(out.shape) == (1, 1)
    assert out[0, 0].item() == 4


def test_bucket_selection():
    g = qg.GraphTalker.__new__(qg.GraphTalker)   # 不触发 __init__ 里的模型依赖
    g.max_cache_len = 2048
    g.max_frames_total = 6000                    # 固定预算，避免结果随测试机显存变化
    assert g._bucket(10) == 128
    assert g._bucket(128) == 128
    assert g._bucket(129) == 192
    assert g._bucket(2000) == 2048
    assert g._bucket(2049) == 0                  # 超上限 → 不值得走图
    assert g._bucket(1024, batch=8) == 0         # 批×帧 超预算 → 回退官方路径
    assert g._bucket(512, batch=6) == 512


def test_max_frames_env_override(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_GRAPH_MAX_FRAMES", "12345")
    assert qg.default_max_frames_total() == 12345


def test_max_graphs_env_override(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_GRAPH_MAX_GRAPHS", "6")
    assert qg.default_max_graphs() == 6


def test_max_graph_bytes_env_override(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_GRAPH_MAX_BYTES", str(1024**3))
    assert qg.default_max_graph_bytes() == 1024**3
    monkeypatch.setenv("NOVEL_TTS_GRAPH_MAX_BYTES", "not-a-number")
    assert qg.default_max_graph_bytes() > 0


def _bare_runner(graphs, sub_graphs=None):
    runner = qg.GraphTalker.__new__(qg.GraphTalker)
    runner.max_cache_len = 2048
    runner.max_frames_total = 16000
    runner.max_graphs = 8
    runner.kv_bytes_per_frame = 112 * 1024
    runner.max_graph_bytes = 1024**3
    runner._talker_graphs = dict(graphs)
    runner._sub_graphs = dict(sub_graphs or {})
    runner._last_used = {key: i for i, key in enumerate(graphs)}
    runner._use_tick = len(graphs)
    runner._disabled = False
    return runner


def test_graph_bytes_accounts_for_kv():
    runner = _bare_runner({})
    one = runner.graph_bytes(batch=10, max_len=768)
    assert one == 10 * 768 * 112 * 1024 + 192 * 1024**2


def test_forget_releases_subtalker_only_with_last_batch_graph():
    class FakeGraph:
        def __init__(self, batch, max_len):
            self.batch = batch
            self.max_len = max_len

    runner = _bare_runner(
        {(10, 768): FakeGraph(10, 768), (10, 384): FakeGraph(10, 384)},
        {10: object()},
    )
    runner._forget((10, 768))
    assert 10 in runner._sub_graphs
    runner._forget((10, 384))
    assert 10 not in runner._sub_graphs


def test_evict_raises_when_free_memory_is_too_low(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (64 * 1024**2, 16 * 1024**3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = _bare_runner({})
    with pytest.raises(qg.GraphBudgetExceeded):
        runner._evict_until_room(10, 768)


def test_can_run_false_when_disabled():
    runner = _bare_runner({})
    runner._disabled = True
    assert runner.can_run(torch.zeros(1, 8), 64) is False


def test_install_noop_without_cuda(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_GPU_GRAPH", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert qg.graph_enabled() is False
    assert qg.install(object()) is None


def test_graph_disabled_by_env(monkeypatch):
    monkeypatch.setenv("NOVEL_TTS_GPU_GRAPH", "0")
    assert qg.graph_enabled() is False
