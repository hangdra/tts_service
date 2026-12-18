# 合成分块、句长排序与 CUDA Graph 关系说明

> 日期：2026-12-17
>
> 本文说明当前项目的预生成语料合成分块逻辑，重点回答：
>
> - “块”到底按什么划分，为什么会出现 32 条和 14 条的块？
> - 同一批内的“句子”是按 token 长度、原句字符长度，还是 CUDA Graph 后的结果分组？
> - 排序用的“句子”具体是什么，和磁盘上的临时块是什么关系？
> - CUDA Graph 是否先把所有句子映射成固定长度张量，再走 template / tokenize？

默认配置说明：显存自动选档下，16 GB 显卡默认 `batch_size=32`；输出块默认 `chunk_sentences=10`。下文的“32 条一批”均以此为前提，实际值以当前环境的 `NOVEL_TTS_BATCH_SIZE` / `NOVEL_TTS_READER_CHUNK_SENTENCES` 为准。

## 一、结论

当前流程**不是按句长阈值分块**。准确描述是：

> 先把整个任务拆成最小合成片段，按**字符长度升序**排序，再每 `batch_size`（默认 32）条切一个合成批。
> 单书任务的范围是整本书；`/batch` 多书批量任务会把所有所选书的片段放在同一个句池里全局排序切批（不是逐本串行）。

因此：

- **32 条是满批**，**14 条通常是全任务最后一个尾批的余数**。
- 排序是升序，所以余数尾批往往反而是**最长**的那批片段，不是最短的一批。
- 排序键是 `len(part_text)`，即**归一化、去标记后的片段字符数**；不是 tokenize 后的 token 数，也不是 CUDA Graph 捕获后的结果。
- 排序发生在 template / tokenize **之前**；CUDA Graph 在 template、tokenize、embedding、prefill **之后**，只接管 talker 逐帧解码。
- CUDA Graph 确实使用固定形状，但固定的是**批大小和 KV cache 容量**，不是把所有文本统一成固定 token 长度。
- 排序后的“句子”是**引擎最小合成片段 `SpeechPart`**，不是原始句，也不是输出块。普通句子通常 1 句 = 1 个片段；带情绪标记的句子可能 1 句拆成多个片段，并分别参与排序。
- 磁盘上的 `.part` 临时文件属于**输出块**（默认连续 10 句），只保存片段音频，不保存排序后的文本，也不按长度重排。

## 二、先区分四种“块/句子”

| 名称 | 是什么 | 数量规则 | 是否落盘 |
|---|---|---|---|
| 输出块 chunk | 连续句子组成的落盘单元，对应一个音频文件和一个 manifest | 默认连续 10 句；章节最后一块可不足 10 句 | 是 |
| 合成批 / 页面“合成块” | 一次送给引擎的片段集合 | 全任务片段按字符长度排序后，每 `batch_size` 条切一批 | 否 |
| 最小合成片段 SpeechPart | 引擎实际接收的一条文本，带情绪配置 | 一个原句可拆成 1～N 个片段 | 音频写入 .part |
| .part 临时文件 | 某个输出块的片段音频暂存文件 | 每个输出块一个 | 是，输出块落盘后删除 |

最容易混淆的是：

- 页面上的“合成块”是**合成批**，不是输出块；
- `.part` 临时文件是**输出块粒度**，不是 32 条一批的粒度；
- 排序列表里的元素是 **SpeechPart**，不是章节句子数组中的原始句子。

## 三、完整流程

```text
全文
 → clean / normalize / 分句
 → 保存为章节句子数组
 → 连续 chunk_sentences 句组成“输出块”（默认 10 句；章节尾块可少于 10 句）
 → 每句经过自动标注 / 内联情绪标记解析，拆成若干最小合成片段 SpeechPart
 → 把整个任务所有输出块的片段摊平成 part_texts
 → 按 len(part_text) 升序排序
 → 每 batch_size（默认档位 32）条切一个“合成批/合成块”
 → 送给引擎
 → 引擎内部才做 template、tokenize、批内 padding、生成 embedding、prefill
 → talker 逐帧解码由 CUDA Graph 接管
 → 片段音频写回它所属输出块的 .part 临时文件
 → 输出块所有片段齐了，再按原始句序拼音频并落盘
```

### 3.1 输出块：固定句数，不按长度

输出块按固定句数切分：每 `chunk_sentences` 句一块，默认 10 句。

- 第 `c` 块句子区间是 `[c * chunk_sentences, min((c+1) * chunk_sentences, 总句数))`。
- 只有章节最后一块可能不足 `chunk_sentences` 句。
- 因此默认配置下输出块只可能是 1～10 句，不会出现 32 句或 14 句的输出块。
- 只有把 `NOVEL_TTS_READER_CHUNK_SENTENCES` 设成 32 时，章节最后一块才可能出现 14 句。

参考：[library.py](../src/novel_tts/services/library.py) 中 `_run_contexts()` 输出块窗口构造与 `_chunk_sentences_default()`。

### 3.2 最小合成片段：排序列表里的“句子”

进入排序列表之前，每个原始句子会经过：

1. `strip()` 去首尾空白；
2. `clean.clean_text()`；
3. `normalize.normalize_for_speech()`；
4. 自动情绪标注 `annotate_sentences()`，可在对白中插入内联情绪标记；
5. 解析内联标记，按情绪拆成多个 `SpeechPart`，去掉标记本身并归一化空白后得到 `part.text`。

因此：

- 普通句子通常 1 句对应 1 个 `SpeechPart`，排序长度接近归一化后的原句字符数。
- 带情绪标记的句子可能拆成多个片段；这些片段会**分别、独立参与排序**，可能被分到不同合成批，最后再按所属输出块拼回原句时间轴。
- 被过滤掉的无发音符号文本不会进入排序列表。

参考：[synth.py](../src/novel_tts/services/synth.py) 中 `_prepared_sentences()`、`_unit_from_marked_sentence()`、`synthesize_groups_streaming()` 的 `part_texts` 构造。

### 3.3 排序与切批：长度决定顺序，条数决定边界

当前默认预生成路径使用 `synthesize_groups_streaming()`：

- 先准备整个任务的句子组；
- 生成 `part_texts` 列表；
- 以 `len(part_texts[i])` 为键做升序排序；
- 以 `settings.batch_size` 为步长，从排序结果中切片，每片一个合成批。

关键点：

- 长度只影响排序位置，不决定一批装多少条，也不按“短句组/长句组”做阈值桶。
- 因此准确说法是“**按长度排序后按固定条数切批**”，而不是“按长短分块”。
- 排序结果中相邻片段长度接近，可以降低批内 padding 与批内最长片段带来的等待。
- 因为升序排列，最后一个尾批拥有全局最长的若干片段，可能条数最少但单条耗时最长。
- 任务级排序是默认行为；`NOVEL_TTS_READER_WINDOW_CHARS` 设为正数时只按字符窗口排序，否则整个任务一个窗口。多书批量任务时“整个任务”指全部所选电子书的合集，窗口内跨书交错排序。
- 已复用的中间片段仍占据它原来的批次槽位，所以一批的槽位数可能是 32，但本次实际需要合成为缺失片段，可能只有 14 条。

参考：[synth.py](../src/novel_tts/services/synth.py) 中 `synthesize_groups_streaming()` 排序与切批循环。

### 3.4 引擎内部：template / tokenize / padding 在排序之后

排序切批完成后，引擎才收到文本列表，然后：

1. 按官方 Qwen3-TTS 规则套文本模板（如 `_build_assistant_text()`）；
2. tokenize 每条文本；
3. 构建每条的 prompt embedding；
4. 批内按最长 prompt 做左 padding；
5. 构造 talker 输入 embedding 和 attention mask；
6. 进入 talker 解码。

所以：

- 分组时没有做 tokenize，排序键不是 token 长度。
- 同一批的 token padding 长度取决于该批最长一条，不是全局固定值。
- 分组时没有 CUDA Graph 的参与，也不存在“先用 CUDA Graph 把句子变成固定长度张量再 tokenize”的顺序。

参考：官方包 `qwen_tts/inference/qwen3_tts_model.py` 中 `_build_assistant_text()`、`_tokenize_texts()`；`qwen_tts/core/models/modeling_qwen3_tts.py` 中批内左 padding 与 `talker.generate()` 调用。

### 3.5 CUDA Graph 的作用范围

CUDA Graph 只接管 `talker.generate()` 中的逐帧解码：

- 先用官方前向完成 prefill，把 prompt 写入静态 KV cache；
- 后续每一帧用预先捕获的图 replay；
- 静态 cache 的形状按 `(batch, cache 档位)` 固定；
- 图在首次遇到某个 `(batch, 档位)` 时捕获，之后复用。

在 CUDA Graph 激活时，批形状确实会被固定：

- 批大小会以 `settings.batch_size` 为目标；
- 对于 2～31 条的小批（例如 14 条），引擎会把最后一条复制补到 `batch_size`（32 条）再调用，结束后只取回前 14 条结果；
- 只有单条任务会直接走单句路径。

但这属于：

- **批维度的补齐**，不是把每条文本映射成固定 token 长度；
- **解码阶段的固定形状**，不是模板/tokenize 阶段的预处理；
- **不会反向影响排序和分组**。

另外，图容量不足、显存预算不足或源文本超长时，会回退官方解码路径，此时批大小也可能再次拆分，但排序分组本身不变。

参考：[qwen3tts.py](../src/novel_tts/engines/qwen3tts.py) 中 `_run_chunked_batches()`；[qwen3tts_graph.py](../src/novel_tts/engines/qwen3tts_graph.py) 中 `GraphTalker._stable_bucket()`、`GraphTalker.generate()`。

## 四、为什么看到“一个块 32 条，一个块只有 14 条”

可能的来源按优先级排列：

1. **合成批的满批与尾批**
   - 总片段数按 32 切，最后一组只剩 14 条。
   - 因为升序排序，这 14 条通常是整任务里最长的 14 条。
2. **复用中间片段后只差 14 条**
   - 批槽位仍是 32 条，但其中 18 条已经由 `.part` 文件复用，本次只合成缺失的 14 条。
3. **输出块环境变量被改过**
   - 如果 `NOVEL_TTS_READER_CHUNK_SENTENCES=32`，章节最后一个输出块可能只剩 14 句。
   - 默认 10 句时不会出现输出块为 14 或 32 句的情况。
4. **一个 10 句输出块拆出了更多片段**
   - 情绪标记可能让 10 个原句变成 14 个、甚至 32 个最小合成片段。
   - 这些片段会进入全局排序与分批，不再按原输出块成组；所以看到的“条”是片段数，不一定是原句数。

## 五、临时 .part 文件与“排序后的句子”是什么关系

`.part` 文件位于：

```text
voices/<variant>/partial/<章号>-<块号>.part
```

它是**输出块**的临时音频文件，内容包括：

- 第一行 JSON 头：版本、块文本 hash、合成配置指纹；
- 后续记录：`(句下标, 片段下标, 采样数) + int16 PCM`。

特性：

- 一个输出块一个文件；
- 文件只追加、不重排；
- 不保存排序后的文本列表；
- 输出块的所有片段齐了以后，按 `(句下标, 片段下标)` 找回音频，**按原始句序**拼成块音频；
- 最终块落盘成功后删除对应 `.part`。

因此不存在“把排序后的句子保存成临时块”这一步。排序只存在于内存中的 `part_texts` 列表；临时块保存的是输出块粒度的片段音频，排序只影响合成顺序和批次，不影响输出块内容与顺序。

参考：[partials.py](../src/novel_tts/services/partials.py)。

## 六、常见误解对照

| 误解 | 实际情况 |
|---|---|
| 按句子长度阈值分块 | 不是。固定每 32 条切刀，长度只用于排序 |
| 32 条和 14 条是两种长度档位 | 不是。32 是满批，14 是尾批余数或复用后的缺失数 |
| 按 tokenize 后的 token 数分组 | 不是。分组时还没 tokenize，排序键是片段字符数 |
| 按原始句子的长度分组 | 不完全是。排序对象是归一化、去标记后的最小合成片段 |
| CUDA Graph 先把文本变固定长度再做 template/tokenize | 不是。template/tokenize/padding 在 graph 之前，graph 只接管解码 |
| 同一句的各片段一定在同一批 | 不一定。每个片段独立排序，可落在不同批 |
| 排序后的句子被保存成临时块 | 没有。排序仅在内存中，.part 保存输出块粒度的音频 |
| 输出块是 32 或 14 句 | 默认输出块固定 10 句，仅章节尾块更短；32/14 通常是合成批 |

## 七、相关代码位置

| 文件 | 关键位置 | 作用 |
|---|---|---|
| `src/novel_tts/services/library.py` | `_chunk_sentences_default()`、`_run_contexts()` | 输出块 10 句划分、多书/单书任务窗口与合池调用 |
| `src/novel_tts/services/synth.py` | `_prepared_sentences()`、`_unit_from_marked_sentence()`、`synthesize_groups_streaming()` | 句子归一化、片段拆分、按字符长度排序、按 `batch_size` 切批 |
| `src/novel_tts/engines/qwen3tts.py` | `synthesize_batch()`、`_run_chunked_batches()` | 引擎批处理、图路径批补齐、模板/tokenize 调用入口 |
| `src/novel_tts/engines/qwen3tts_graph.py` | `_stable_bucket()`、`GraphTalker.generate()` | CUDA Graph 捕获、静态 KV cache 与逐帧解码 |
| `src/novel_tts/services/partials.py` | `open_for_resume()`、`append_part()` | 输出块级别的临时片段音频文件 |
| `web/batch.html` | “合成块”统计 | 展示排序后的合成批进度 |

## 八、一句话总结

> 当前项目是“**按字符长度对所有最小合成片段升序排序，再每 32 条切一批**”，不是按长度阈值分块；32 是满批，14 是尾批余数（且通常是最长那批）；排序依据与 CUDA Graph 无关，CUDA Graph 只在 template、tokenize 和 embedding 之后接管逐帧解码，并固定批形状和 KV cache 容量，而不会固定文本 token 长度。
