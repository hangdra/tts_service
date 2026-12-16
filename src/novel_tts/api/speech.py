"""OpenAI 兼容 /v1/audio/speech + 自定义 /api/v1/tts。"""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..assets import store
from ..config import settings
from ..platform import audio
from ..services import synth as synth_service
from ..services import voices as voice_service

router = APIRouter(tags=["speech"])


class OpenAISpeechRequest(BaseModel):
    model: str = "novel-tts"
    input: str
    voice: str | None = None
    response_format: str = Field(default="wav", pattern="^(wav|pcm|mp3|opus|flac|aac)$")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


class TTSRequest(BaseModel):
    text: str
    voice_id: str | None = None
    voice: str | None = None
    engine: str | None = None
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    format: str = Field(default="wav", pattern="^(wav|pcm)$")
    # 调试/基准用：False 时既不读也不写缓存，保证每次都真合成
    cache: bool = True


def _check_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input/text 不能为空")
    if len(text) > settings.max_chars:
        raise HTTPException(status_code=413, detail=f"文本超过 {settings.max_chars} 字，请分段请求")
    return text


def _audio_response(
    result: synth_service.SynthResult,
    voice_id: str,
    fmt: str,
    elapsed_ms: int = 0,
    started: float | None = None,
) -> Response:
    t_encode = time.perf_counter()
    try:
        body, media = audio.encode_bytes(result.audio, result.sample_rate, fmt)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    timing = dict(result.timing or {})
    timing["encode_ms"] = int(round((time.perf_counter() - t_encode) * 1000))
    if started is not None:
        timing["http_ms"] = int(round((time.perf_counter() - started) * 1000))
    headers = {
        "x-tts-engine": result.engine,
        "x-tts-voice": voice_id,
        "x-tts-cache": "HIT" if result.cached else "MISS",
        "x-tts-duration": f"{result.duration_sec:.3f}",
        "x-tts-elapsed-ms": str(max(0, elapsed_ms)),
        "x-tts-timing": json.dumps(timing, ensure_ascii=False, separators=(",", ":")),
        "x-audio-sample-rate": str(result.sample_rate),
        "x-audio-channels": "1",
        "x-ai-generated": "true",
        "cache-control": "no-store",
    }
    return Response(content=body, media_type=media, headers=headers)


@router.post("/v1/audio/speech")
async def openai_speech(req: OpenAISpeechRequest) -> Response:
    started = time.perf_counter()
    text = _check_text(req.input)
    try:
        voice = voice_service.resolve(req.voice)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    result = await run_in_threadpool(
        synth_service.synthesize,
        text,
        voice,
        req.speed,
        None,
        settings.sample_rate,
        True,
    )
    store.touch(voice.voice_id)
    return _audio_response(result, voice.voice_id, req.response_format, result.elapsed_ms, started)


@router.post("/api/v1/tts")
async def tts(req: TTSRequest) -> Response:
    started = time.perf_counter()
    text = _check_text(req.text)
    ref = req.voice_id or req.voice
    try:
        voice = voice_service.resolve(ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    engine_name = req.engine or voice.engine_hint
    result = await run_in_threadpool(
        synth_service.synthesize,
        text,
        voice,
        req.speed,
        engine_name,
        settings.sample_rate,
        req.cache,
    )
    store.touch(voice.voice_id)
    return _audio_response(result, voice.voice_id, req.format, result.elapsed_ms, started)
