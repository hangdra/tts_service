from __future__ import annotations

from pathlib import Path

import pytest

from novel_tts.assets.model import VoiceAsset
from novel_tts.engines.mock import MockEngine
from novel_tts.frontend import markup
from novel_tts.services import synth


REQUIRED_TAGS = {
    "happy",
    "sad",
    "excited",
    "angry",
    "calm",
    "dramatic",
    "news",
    "proud",
    "gloomy",
}


def test_all_required_emotion_tags_are_registered() -> None:
    assert REQUIRED_TAGS <= set(markup.emotion_ids())
    data = markup.markup_spec_data()
    assert REQUIRED_TAGS <= set(data["required_tags"])
    assert "[excited]" not in markup.strip_inline_markup(" [excited] hello")


def test_parse_reference_example_keeps_narration_plain() -> None:
    text = (
        "I couldn't believe it. [excited] We actually won! "
        "[sad] But it meant leaving everyone behind"
    )
    parsed = markup.parse_inline_markup(text)
    assert "[excited]" not in parsed.plain_text
    assert "[sad]" not in parsed.plain_text
    assert parsed.tags == ["excited", "sad"]
    styled = [(part.text, part.emotion) for part in parsed.parts if part.emotion]
    assert (" We actually won!", "excited") in styled
    assert (" But it meant leaving everyone behind", "sad") in styled
    assert parsed.parts[0].text == "I couldn't believe it. "
    assert parsed.parts[0].emotion is None


def test_tag_inside_quote_is_scoped_to_the_quote() -> None:
    parsed = markup.parse_inline_markup("“[happy] 你好。”他冷冷地说。")
    assert parsed.plain_text == "“ 你好。”他冷冷地说。"
    dialogue = "".join(part.text for part in parsed.parts if part.emotion == "happy")
    assert "你好" in dialogue
    narration = "".join(part.text for part in parsed.parts if part.emotion is None)
    assert "冷冷地说" in narration
    assert "你好" not in narration


def test_unknown_bracket_text_is_not_treated_as_markup() -> None:
    text = "他写下 [备注] 两个字，又说：[madeup] 算了。"
    parsed = markup.parse_inline_markup(text)
    assert "[备注]" in parsed.plain_text
    assert "[madeup]" in parsed.plain_text
    assert parsed.tags == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("他攥紧拳头，怒吼道：“滚出去！”", "angry"),
        ("她低下头，眼泪滑落：“对不起，我要走了。”", "sad"),
        ("“我们赢了！”他兴奋地跳了起来。", "excited"),
        ("他平静地说：“没关系，慢慢来。”", "calm"),
        ("据报道，发言人宣布：“新政策将于下月实施。”", "news"),
        ("他骄傲地抬起头：“这是我应得的。”", "proud"),
    ],
)
def test_dialogue_context_emotion_annotation(text: str, expected: str) -> None:
    result = markup.annotate_inline_markup(text)
    assert f"[{expected}]" in result.annotated_text
    assert result.to_dict()["annotated_text"] == result.annotated_text
    assert result.to_dict()["plain_text"] == markup.strip_inline_markup(result.annotated_text)


def test_narration_is_not_annotated_and_annotation_is_idempotent() -> None:
    text = "夜色沉了下来，冷风穿过空荡的走廊，没有一个人说话。"
    result = markup.annotate_inline_markup(text)
    assert result.annotated_text == text
    assert markup.parse_inline_markup(text).tags == []

    once = markup.annotate_inline_markup("他怒吼道：“滚出去！”")
    twice = markup.annotate_inline_markup(once.annotated_text)
    assert once.annotated_text == "他怒吼道：“[angry] 滚出去！”"
    assert twice.annotated_text == once.annotated_text


def test_previous_and_next_sentences_are_used_as_context() -> None:
    # 单独看对白没有足够线索；前后句的“哭”/“眼泪”把它定为悲伤。
    data = markup.analyze_sentence_emotion(
        "“我没事。”",
        previous="她哭着说不出话来。",
        next_text="眼泪落在信纸上。",
    )
    assert data["kind"] == "dialogue"
    assert data["emotion"] == "sad"


def test_markdown_spec_contains_all_tags_and_example(tmp_path: Path) -> None:
    body = markup.markup_spec_markdown()
    for tag in REQUIRED_TAGS:
        assert f"[{tag}]" in body
    assert "I couldn't believe it." in body
    assert "内联标记" in body
    target = markup.write_markup_spec_markdown(tmp_path / "spec.md")
    assert target.read_text(encoding="utf-8") == body


class _SpyEngine(MockEngine):
    name = "spy"
    version = "test"

    def __init__(self) -> None:
        self.jobs: list[tuple[str, str, str]] = []

    def _record(self, text: str, voice: VoiceAsset) -> None:
        design = voice.design or {}
        self.jobs.append(
            (text, str(design.get("instruct") or ""), str(design.get("emotion") or ""))
        )

    def synthesize(self, text, voice, speed=1.0, sample_rate=24000, sampling=None):
        self._record(text, voice)
        return super().synthesize(text, voice, speed=speed, sample_rate=sample_rate, sampling=sampling)

    def synthesize_batch(self, jobs, speed=1.0, sample_rate=24000, sampling=None):
        for text, voice in jobs:
            self._record(text, voice)
        return [
            super().synthesize(text, voice, speed=speed, sample_rate=sample_rate, sampling=sampling)
            for text, voice in jobs
        ]


def test_synthesis_uses_stripped_marked_text_and_emotion_instruction(monkeypatch) -> None:
    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_markup_test",
        name="标记测试音色",
        source="preset",
        engine_hint="mock",
        design={"speaker": "Serena", "instruct": "Speak naturally."},
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)

    result = synth.synthesize(
        "他怒吼道：“[angry] 滚出去！”",
        voice,
        use_cache=False,
        auto_markup=False,
    )
    assert result.segments
    assert all("[angry]" not in text for text, _instruct, _emotion in engine.jobs)
    assert any(
        "滚出去！" in text and emotion == "angry" and "forceful" in instruct
        for text, instruct, emotion in engine.jobs
    )
    assert all("Speak naturally." in instruct for _text, instruct, _emotion in engine.jobs if instruct)


def test_outer_tag_scope_covers_tts_comma_clauses(monkeypatch) -> None:
    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_markup_scope",
        name="作用域测试",
        source="preset",
        engine_hint="mock",
        design={"speaker": "Serena"},
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    result = synth.synthesize(
        "[sad] 他低下头，眼泪滑落。",
        voice,
        use_cache=False,
        auto_markup=False,
    )
    assert len(result.segments) == 1
    assert [emotion for _text, _instruct, emotion in engine.jobs] == ["sad"]
    assert all("[sad]" not in text for text, _instruct, _emotion in engine.jobs)


def test_markup_changes_cache_key_but_plain_text_does_not(monkeypatch) -> None:
    voice = VoiceAsset(
        voice_id="v_markup_cache",
        name="缓存测试音色",
        source="preset",
        engine_hint="mock",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: MockEngine())
    plain = synth.voice_cache_config(voice, engine_name="mock", text="他低声说：“别怕。”", auto_markup=False)
    marked = synth.voice_cache_config(
        voice,
        engine_name="mock",
        text="他低声说：“[calm] 别怕。”",
        auto_markup=False,
    )
    assert plain["extra"].get("inline_markup") is None
    assert marked["extra"]["inline_markup"]["emotions"] == ["calm"]
    assert synth.tts_cache.key_for_text("他低声说：“别怕。”", plain)["cache_key"] != synth.tts_cache.key_for_text(
        "他低声说：“别怕。”", marked
    )["cache_key"]


def test_auto_markup_does_not_change_pure_narration() -> None:
    voice = VoiceAsset(
        voice_id="v_plain",
        name="旁白",
        source="preset",
        engine_hint="mock",
    )
    result = synth.synthesize("他推开门，雨还在下。", voice, use_cache=False, auto_markup=True)
    assert [seg.text for seg in result.segments]
    assert result.markup == {}
