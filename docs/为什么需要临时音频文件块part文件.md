# 为什么需要临时音频文件块part文件

Session file:

```text
C:\Users\liuha\.dsh\sessions\--F-code-voice_project--\session-18a15812-81a7-4733-b9ee-fec1211c512b\session.v4.jsonl.zstd
```

> 临时 .part 文件按“输出块”划分，即默认 10 句一个文件，文件名为 partial/<章号>-<块号>.part
> 既然临时 .part 文件 我们已经直到了精确的 章号和块号，为什么不直接落盘相应的音频文件，还要保留临时文件后面再改名字呢？是因为后面有合成吗？但这部已经是一个块了？

<details><summary>2 previous messages</summary>

**Tool: `grep`**

```json
{
  "pattern": "def save_encoded|def normalize_peak|def concat",
  "path": "F:\\code\\voice_project\\src\\novel_tts\\platform\\audio.py"
}
```

**Result**

```
Found 3 matches

src\novel_tts\platform\audio.py
Line 431: def save_encoded(
Line 552: def concat(chunks: list[np.ndarray]) -> np.ndarray:
Line 566: def normalize_peak(data: np.ndarray, target_dbfs: float = -3.0) -> np.ndarray:
```

**Tool: `read`**

```json
{
  "file_path": "F:\\code\\voice_project\\src\\novel_tts\\platform\\audio.py",
  "offset": 360,
  "limit": 100
}
```

**Result**

```
<path>F:\code\voice_project\src\novel_tts\platform\audio.py</path>
<type>file</type>
<content>
360:     return np.asarray(data, dtype=np.float32), int(sr)
361: 
362: 
363: def save_wav(path: Path, data: np.ndarray, sample_rate: int = TARGET_SR) -> Path:
364:     import soundfile as sf  # noqa: PLC0415
365: 
366:     path.parent.mkdir(parents=True, exist_ok=True)
367:     sf.write(str(path), np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0), sample_rate, subtype="PCM_16")
368:     return path
369: 
370: 
371: def trim_wav(src: Path, dst: Path, start_sec: float, end_sec: float) -> Path:
372:     data, sr = load_wav(src)
373:     start = max(0, int(round(start_sec * sr)))
374:     end = min(len(data), int(round(end_sec * sr)))
375:     if end <= start:
376:         raise ValueError(f"非法切片: {start_sec} ~ {end_sec}")
377:     return save_wav(dst, data[start:end], sr)
378: 
379: 
380: def to_wav_bytes(data: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
381:     import soundfile as sf  # noqa: PLC0415
382: 
383:     buf = BytesIO()
384:     sf.write(buf, np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
385:     return buf.getvalue()
386: 
387: 
388: def to_pcm16_bytes(data: np.ndarray) -> bytes:
389:     clipped = np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0)
390:     return (clipped * 32767.0).astype("<i2").tobytes()
391: 
392: 
393: def _require_ffmpeg(fmt: str) -> str:
394:     ff = find_ffmpeg()
395:     if not ff:
396:         raise RuntimeError(f"编码 {fmt} 需要 ffmpeg：请安装或设置 NOVEL_TTS_FFMPEG")
397:     return ff
398: 
399: 
400: def encode_bytes(
401:     data: np.ndarray, sample_rate: int, fmt: str, bitrate: int | None = None
402: ) -> tuple[bytes, str]:
403:     """按请求格式编码；返回 (bytes, media_type)。除 wav/pcm 外都用 ffmpeg。"""
404:     raw = (fmt or "wav").strip().lower()
405:     if raw == "wav":
406:         return to_wav_bytes(data, sample_rate), MEDIA_TYPES["wav"]
407:     if raw == "pcm":
408:         return to_pcm16_bytes(data), MEDIA_TYPES["pcm"]
409:     fmt = normalize_format(raw)
410:     ff = _require_ffmpeg(fmt)
411:     from . import paths  # noqa: PLC0415  (避免循环导入)
412: 
413:     paths.tmp_dir().mkdir(parents=True, exist_ok=True)
414:     with tempfile.TemporaryDirectory(dir=str(paths.tmp_dir())) as td:
415:         src = Path(td) / "in.wav"
416:         dst = Path(td) / f"out.{FORMAT_EXT[fmt]}"
417:         save_wav(src, data, sample_rate)
418:         proc = subprocess.run(
419:             [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
420:              *encode_args(fmt, bitrate), str(dst)],
421:             capture_output=True,
422:             text=True,
423:             encoding="utf-8",
424:             errors="replace",
425:         )
426:         if proc.returncode != 0 or not dst.exists():
427:             raise RuntimeError(f"ffmpeg 编码 {fmt} 失败：{proc.stderr.strip()[:300]}")
428:         return dst.read_bytes(), MEDIA_TYPES[fmt]
429: 
430: 
431: def save_encoded(
432:     path: Path,
433:     data: np.ndarray,
434:     sample_rate: int = TARGET_SR,
435:     fmt: str = "opus",
436:     bitrate: int | None = None,
437: ) -> Path:
438:     """按格式落盘（opus/mp3/m4a/flac/wav），先写临时文件再原子替换。
439: 
440:     临时目录建在目标同级，保证 `os.replace` 不跨盘；中途崩溃不会留下半个文件。
441:     """
442:     fmt = normalize_format(fmt)
443:     if fmt == "wav":
444:         return save_wav(path, data, sample_rate)
445:     ff = _require_ffmpeg(fmt)
446:     path = Path(path)
447:     path.parent.mkdir(parents=True, exist_ok=True)
448:     with tempfile.TemporaryDirectory(dir=str(path.parent)) as td:
449:         src = Path(td) / "in.wav"
450:         dst = Path(td) / f"out.{FORMAT_EXT[fmt]}"
451:         save_wav(src, data, sample_rate)
452:         proc = subprocess.run(
453:             [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
454:              *encode_args(fmt, bitrate), str(dst)],
455:             capture_output=True,
456:             text=True,
457:             encoding="utf-8",
458:             errors="replace",
459:         )

(Showing lines 360-459 of 582. Use offset=460 to continue.)
</content>
```

</details>

这里的 `.part` **不是“成品音频改名前暂存”**，它保存的是**合成过程中的最小片段缓存**。最后从 `.part` 到正式块音频之间，流程并不只是改文件名，而是下面这些步骤：

1. **一个块内的句子的合成时机并不连续**  
   当前默认对所有待合成片段做**全局按句长排序**（多书任务跨书、跨章节）。引擎一批取 32 个片段，可能来自不同章节、不同输出块。  
   例如默认 10 句一块，块 A 的第 1、3 句可能和第 B 块的句子在同一批，块 A 的第 2 句可能落在很后面的批。  
   所以 `.part` 虽然是按“章-块”命名，但里面的片段到达顺序并不等于块内顺序。

2. **一个原句可能对应多个 SpeechPart**  
   如果一句话带有多个内联情绪片段，它会被拆成多个最小合成片段分别送入引擎。完整音频要按 `(句下标, 片段下标)` 重新拼回原句顺序，再拼成整块。  
   `.part` 里保存的记录大致是 `(句下标, 片段下标, 采样数) + int16 PCM`，专门服务这种乱序到达和续跑。

3. **最终音频是整块级编码，并非片段简单首尾相接**  
   `_save_chunk()` 要等这一块的句子全部到齐后：
   - 按原句顺序读取各片段；
   - 拼成整块 PCM，并做整块的峰值归一化（`normalize_peak`）；
   - 按目标格式编码整块音频（Opus、M4A、MP3、FLAC、WAV）；
   - 写入块 manifest（时间轴、句下标、md5、时长）和章节 summary。

   Opus/MP3 这类编码不能把每句单独编码后再直接拼接成最终文件；整块编码和峰值归一化都必须等整块 PCM 完整后才能做。所以 `.part` 是“整块 PCM 的碎片”，最终文件是“整块编码后的成品”。

4. **保证成品文件永远完整，也保证可以续跑**  
   正式块文件只在整块凑齐后才写出：`save_encoded()` 先写临时文件再原子替换。消费者不会读到只写了一半的正式音频。  
   而 `.part` 第一行记录块文本 hash + 合成配置指纹；中断后重新启动时，只复用能对上的片段，补齐缺失部分。如果直接写正式文件，就没有“这一块里哪些片段已完成”的索引，也没法校验/续跑。

所以 `.part` 命名为 `章-块`，只是因为它是**为某个输出块服务的中间数据容器**，并不表示“这个块已经合成完毕、只差改名”。真正决定它能不能变成正式文件的是：这个块的所有句子、所有片段是否都已合成完成。只有在一种很理想的情况下才能省掉它：某一块严格按顺序、一次性完整合成、且输出无需整块编码或续跑；而当前全局句长排序 + 多书合池 + 多格式编码 + 断点续跑的组合，让 `.part` 的基本中间态作用仍然成立。
