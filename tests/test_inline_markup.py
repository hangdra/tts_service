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


def test_quoted_term_is_not_treated_as_dialogue_or_split(monkeypatch) -> None:
    sentence = (
        "原来龙入海为“南天三奇”之首，另二奇姬落红、莫细雨早年丧于萧千绝之手，"
        "他今日一死，“南天三奇”自此除名了。"
    )
    result = markup.annotate_inline_markup(sentence)
    assert result.annotated_text == sentence
    assert result.tags == []
    assert result.sentences[0].kind == "narration"
    assert result.sentences[0].dialogues == []

    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_quoted_term",
        name="引用专名测试",
        source="preset",
        engine_hint="mock",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    synth_result = synth.synthesize(
        sentence, voice, use_cache=False, auto_markup=True
    )
    assert len(synth_result.segments) == 1
    assert engine.jobs == [(sentence, "", "")]


def test_quoted_dialogue_is_sent_as_one_complete_span() -> None:
    parsed = markup.parse_inline_markup("他怒吼道：“[angry] 滚出去！”说完转身就走。")
    assert [(part.text, part.emotion) for part in parsed.parts] == [
        ("他怒吼道：", None),
        ("“ 滚出去！”", "angry"),
        ("说完转身就走。", None),
    ]
    unit = synth._unit_from_marked_sentence("他怒吼道：“[angry] 滚出去！”说完转身就走。")
    assert unit is not None
    assert unit.text == "".join(part.text for part in unit.parts)
    assert all(
        not ("“" in part.text and "”" not in part.text)
        and not ("”" in part.text and "“" not in part.text)
        for part in unit.parts
    )


def test_mid_quote_tag_keeps_text_and_no_punctuation_only_part() -> None:
    unit = synth._unit_from_marked_sentence("“前面[angry] 后面”他转身。")
    assert unit is not None
    assert unit.text == "".join(part.text for part in unit.parts)
    assert all(synth._has_speakable(part.text) for part in unit.parts)
    assert [part.emotion for part in unit.parts] == [None, "angry", None]


def test_disabled_engine_skips_tone_processing_but_strips_tags(monkeypatch) -> None:
    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_no_instruct",
        name="无 instruct 引擎",
        source="preset",
        engine_hint="mock",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    monkeypatch.setattr(synth.markup_config, "enabled", lambda _name: False)

    result = synth.synthesize(
        "他怒吼道：“[angry] 滚出去！”",
        voice,
        use_cache=False,
        auto_markup=True,
    )
    assert len(result.segments) == 1
    assert result.markup == {}
    assert sorted(engine.jobs) == sorted(
        [("他怒吼道：", "", ""), ("“ 滚出去！”", "", "")]
    )
    assert [(part.text, part.kind) for part in result.segments[0].parts] == [
        ("他怒吼道：", "narration"),
        ("“ 滚出去！”", "dialogue"),
    ]

    plain = synth.voice_cache_config(
        voice, engine_name="mock", text="他怒吼道：“[angry] 滚出去！”", auto_markup=False
    )
    assert plain["extra"].get("inline_markup") is None


def test_groups_and_streaming_skip_tone_processing_when_disabled(monkeypatch) -> None:
    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_groups_no_instruct",
        name="批量无 instruct 引擎",
        source="preset",
        engine_hint="mock",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    monkeypatch.setattr(synth.markup_config, "enabled", lambda _name: False)
    groups = [["他怒吼道：“[angry] 滚出去！”"]]

    results = synth.synthesize_groups(
        groups, voice, use_cache=False, auto_markup=True
    )
    assert results[0].segments[0].text == "他怒吼道：“ 滚出去！”"
    expected = sorted([("他怒吼道：", "", ""), ("“ 滚出去！”", "", "")])
    assert sorted(engine.jobs) == expected

    engine.jobs.clear()
    streamed = synth.synthesize_groups_streaming(
        groups, voice, auto_markup=True
    )
    assert streamed["groups"] == 1
    assert streamed["parts"] == 2
    assert sorted(engine.jobs) == expected


def test_default_qwen3tts_config_skips_markup(monkeypatch) -> None:
    from novel_tts.services import markup_config

    assert markup_config.enabled("qwen3tts") is False
    engine = _SpyEngine()
    engine.name = "qwen3tts"
    voice = VoiceAsset(
        voice_id="v_qwen_no_instruct",
        name="qwen3tts 默认关闭",
        source="preset",
        engine_hint="qwen3tts",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    result = synth.synthesize(
        "他怒吼道：“[angry] 滚出去！”",
        voice,
        use_cache=False,
        auto_markup=True,
    )
    assert len(result.segments) == 1
    assert sorted(engine.jobs) == sorted(
        [("他怒吼道：", "", ""), ("“ 滚出去！”", "", "")]
    )


def test_dialogue_parts_do_not_split_quoted_terms() -> None:
    text = (
        "原来龙入海为“南天三奇”之首，另二奇姬落红、莫细雨早年丧于萧千绝之手，"
        "他今日一死，“南天三奇”自此除名了。"
    )
    parts = markup.split_dialogue_parts(text)
    assert [part.kind for part in parts] == ["narration"]
    assert "".join(part.text for part in parts) == text


def test_mingjiao_quoted_terms_are_not_treated_as_dialogue() -> None:
    """“名叫”里的“叫”不是说话动词，不能把引号专名拆成对白/旁白碎片。"""
    text = "梁萧这屈曲掌力却是出自“星罗散手”，名叫“天弧掌力”，意即天上之弧。"
    parts = markup.split_dialogue_parts(text)
    assert [part.kind for part in parts] == ["narration"]
    assert "".join(part.text for part in parts) == text
    unit = synth._unit_from_marked_sentence(
        text, split_markup=True, split_dialogue=True
    )
    assert unit is not None
    assert [part.text for part in unit.parts] == [text]


def test_tiny_narration_fragment_merges_into_neighbor() -> None:
    """孤立的两字旁白片段（如“，笑道：”）并入相邻片段，避免单独合成拖长。"""
    parts = markup.split_dialogue_parts("，笑道：“他叫梁萧么？”")
    assert len(parts) == 1
    assert parts[0].text == "，笑道：“他叫梁萧么？”"


def test_punctuation_after_dialogue_follows_previous_part() -> None:
    """引号后的逗号并入前一对白片段，不能成为下一旁白片段的开头。"""
    text = "他说道：“滚出去”，然后转身离开。"
    parts = markup.split_dialogue_parts(text)
    assert [part.kind for part in parts] == ["narration", "dialogue", "narration"]
    assert parts[1].text == "“滚出去”，"
    assert parts[2].text == "然后转身离开。"
    assert "".join(part.text for part in parts) == text


def test_raw_part_texts_restore_original_digits_and_quotes() -> None:
    from novel_tts.frontend import normalize

    raw = "他喊道：“1967年！”"
    normalized = normalize.normalize_for_speech(raw)
    unit = synth._unit_from_marked_sentence(
        normalized, split_markup=True, split_dialogue=True
    )
    assert unit is not None and len(unit.parts) == 2
    raw_parts = synth.raw_part_texts(raw, unit.parts)
    assert "".join(raw_parts) == raw
    assert any("1967" in part for part in raw_parts)


def test_dialogue_parts_keep_quotes_whole_and_mark_kinds() -> None:
    text = (
        "龙入海呆了呆，暗道：“虽不知此人身份，但他有此将才，今日若不死，势必后患无穷！”"
        "奋力一挣，却听身后风声响动，一人喃喃念道：“细雨初歇，云收雾散，今生今世，再不相见。”"
        "语声渐微，终于寂然。"
    )
    parts = markup.split_dialogue_parts(text)
    assert [part.kind for part in parts] == [
        "narration",
        "dialogue",
        "narration",
        "dialogue",
        "narration",
    ]
    assert "".join(part.text for part in parts) == text
    assert parts[1].text.startswith("“") and parts[1].text.endswith("！”")
    assert parts[3].text.startswith("“") and parts[3].text.endswith("。”")


def test_quote_aware_off_keeps_old_whole_sentence(monkeypatch) -> None:
    engine = _SpyEngine()
    voice = VoiceAsset(
        voice_id="v_no_quote_aware",
        name="不支持对白识别",
        source="preset",
        engine_hint="mock",
    )
    monkeypatch.setattr(synth, "_engine_for", lambda _voice, _name: engine)
    monkeypatch.setattr(synth.markup_config, "enabled", lambda _name: False)
    monkeypatch.setattr(synth.markup_config, "quote_aware", lambda _name: False)

    result = synth.synthesize(
        "他怒吼道：“[angry] 滚出去！”",
        voice,
        use_cache=False,
        auto_markup=True,
    )
    assert len(result.segments) == 1
    assert [part.text for part in result.segments[0].parts] == [
        "他怒吼道：“ 滚出去！”"
    ]
    assert engine.jobs == [("他怒吼道：“ 滚出去！”", "", "")]
