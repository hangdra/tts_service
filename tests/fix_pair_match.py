#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
括号/引号匹配修复脚本（优化版 v2.1）

修复策略：
1. 先尝试跨行合并（上一行未闭合开符号 + 下一行首括号恰为对应闭符号）。
2. 行内修复分两模式：
   - 符号数为双数 → “替换优先”模式：不匹配时按优先级把现有符号统一成同一对，
     不新增符号；行尾剩余开符号也优先两两配对替换，落单才补闭符号。
   - 符号数为单数 → “补符号”模式（沿用原逻辑：词/段首补开符号、行尾补闭符号）。
3. 对称性保护：同档正常匹配时，若内容贴中文且开闭符号不一致（半角/全角混用），
   两侧一起归一到全角，绝不只改一侧。

优先级（高→低，可调 TIER_CANON）：
  （） > 《》 > “” > ‘’ > 「」 > 『』 > 【】 > 〔〕 > 〈〉 > [] > {}
同一档内半角 ( ) [ ] { } 视为与全角同级，冲突时全角胜出。
"""

import os
import sys
from collections import defaultdict

PAIRS = [
    ('“', '”'),
    ('‘', '’'),
    ('「', '」'),
    ('『', '』'),
    ('《', '》'),
    ('〈', '〉'),
    ('（', '）'),
    ('(', ')'),
    ('[', ']'),
    ('{', '}'),
    ('【', '】'),
    ('〔', '〕'),
]

OPEN_TO_ID = {o: i for i, (o, c) in enumerate(PAIRS)}
CLOSE_TO_ID = {c: i for i, (o, c) in enumerate(PAIRS)}
ID_TO_OPEN = {i: o for i, (o, c) in enumerate(PAIRS)}
ID_TO_CLOSE = {i: c for i, (o, c) in enumerate(PAIRS)}

# ---- 优先级档位（高→低）；半角 () [] {} 归入对应档 ----
TIER_CANON = [6, 4, 0, 1, 2, 3, 10, 11, 5, 8, 9]
PID_TO_TIER = {}
for _t, _pid in enumerate(TIER_CANON):
    PID_TO_TIER[_pid] = _t
PID_TO_TIER[7] = PID_TO_TIER[6]   # 半角 () 与全角（）同档
HALF_PIDS = {7, 8, 9}


def tier_key(pid):
    """数值越小优先级越高；同档全角优先于半角。"""
    return (PID_TO_TIER[pid], 1 if pid in HALF_PIDS else 0)


def pick_pair(pid_a, pid_b):
    """两个符号冲突时，返回应统一成的那一对（未归一）。"""
    return pid_a if tier_key(pid_a) <= tier_key(pid_b) else pid_b


def canonical(pid):
    """归一到该优先级档的全角规范对。"""
    return TIER_CANON[PID_TO_TIER[pid]]


def is_chinese(ch: str) -> bool:
    return '\u4e00' <= ch <= '\u9fff'


def count_bracket_chars(line: str) -> int:
    return sum(1 for ch in line if ch in OPEN_TO_ID or ch in CLOSE_TO_ID)


def get_unclosed_stack(line: str):
    stack = []
    for ch in line:
        if ch in OPEN_TO_ID:
            stack.append((OPEN_TO_ID[ch], ch))
        elif ch in CLOSE_TO_ID:
            pid = CLOSE_TO_ID[ch]
            if stack and stack[-1][0] == pid:
                stack.pop()
    return stack


def first_bracket_char(line: str):
    for ch in line:
        if ch in OPEN_TO_ID or ch in CLOSE_TO_ID:
            return ch
    return None


def merge_cross_lines(lines):
    """跨行合并：上一行末尾有未闭合开符号，且下一行遇到的第一个括号类
    符号正好是栈顶对应的闭符号，才合并。"""
    if not lines:
        return [], 0

    merged = []
    current = lines[0]
    stack = get_unclosed_stack(current)
    merge_count = 0

    for line in lines[1:]:
        merged_flag = False
        if stack:
            top_close = ID_TO_CLOSE[stack[-1][0]]
            first = first_bracket_char(line)
            if first == top_close:
                current = current.rstrip() + line.lstrip()
                merge_count += 1
                stack = get_unclosed_stack(current)
                merged_flag = True
        if not merged_flag:
            merged.append(current)
            current = line
            stack = get_unclosed_stack(current)

    merged.append(current)
    return merged, merge_count


def find_open_insert_pos(line: str, close_pos: int) -> int:
    """从闭符号向左找当前词/片段开头。遇到空白、标点或括号类符号就停止。"""
    j = close_pos - 1
    while j >= 0:
        ch = line[j]
        if ch in OPEN_TO_ID or ch in CLOSE_TO_ID:
            return j + 1
        if ch.isspace():
            return j + 1
        if not (is_chinese(ch) or ch.isalnum() or ch == '_'):
            return j + 1
        j -= 1
    return 0


def unify_quotes(line: str) -> str:
    """本行只要出现双引号，就把单引号统一成双引号。"""
    if ('“' in line) or ('”' in line):
        line = line.replace('‘', '“').replace('’', '”')
    return line


def apply_insertions(line: str, insertions):
    if not insertions:
        return line
    groups = defaultdict(list)
    for pos, ch in insertions:
        groups[pos].append(ch)
    result = []
    for i, ch in enumerate(line):
        if i in groups:
            result.extend(groups[i])
        result.append(ch)
    if len(line) in groups:
        result.extend(groups[len(line)])
    return ''.join(result)


def fix_line_substitute(line: str) -> str:
    """符号数为双数：替换优先。不匹配时按优先级把现有符号统一成同一对，
    不新增符号；行尾剩余开符号也两两配对替换，落单才补闭符号。"""
    chars = list(line)
    stack = []          # [(pair_id, pos)]
    insertions = []     # 仅兜底用
    segment_start = 0

    for i, ch in enumerate(line):
        if ch in OPEN_TO_ID:
            stack.append((OPEN_TO_ID[ch], i))
            continue

        if ch in CLOSE_TO_ID:
            pid = CLOSE_TO_ID[ch]

            if not stack:
                insertions.append((segment_start, ID_TO_OPEN[pid]))
                segment_start = i + 1
                continue

            top_pid, top_pos = stack[-1]

            if PID_TO_TIER[top_pid] == PID_TO_TIER[pid]:
                # 同档正常匹配：内容贴中文且开闭不一致（半角/全角混用）时，
                # 两侧一起归一到全角，保持对称，绝不只改一侧。
                canon = canonical(pid)
                prev_c = line[i - 1] if i > 0 else ''
                next_c = line[top_pos + 1] if top_pos + 1 < len(line) else ''
                mixed = (chars[top_pos] != ID_TO_OPEN[canon]) \
                        or (ch != ID_TO_CLOSE[canon])
                if mixed and (is_chinese(prev_c) or is_chinese(next_c)):
                    chars[top_pos] = ID_TO_OPEN[canon]
                    chars[i] = ID_TO_CLOSE[canon]
                stack.pop()
                if not stack:
                    segment_start = i + 1
                continue

            # 不同档冲突：按优先级替换为同一对（归一到全角规范对）
            win = canonical(pick_pair(top_pid, pid))
            chars[top_pos] = ID_TO_OPEN[win]
            chars[i] = ID_TO_CLOSE[win]
            stack.pop()
            if not stack:
                segment_start = i + 1

    # 行尾剩余开符号：优先两两配对替换，落单才补闭符号
    while len(stack) >= 2:
        pid_a, pos_a = stack[-2]
        pid_b, pos_b = stack[-1]
        win = canonical(pick_pair(pid_a, pid_b))
        chars[pos_a] = ID_TO_OPEN[win]
        chars[pos_b] = ID_TO_CLOSE[win]
        stack.pop()
        stack.pop()
    for pid, pos in stack:
        insertions.append((len(line), ID_TO_CLOSE[pid]))

    return unify_quotes(apply_insertions(''.join(chars), insertions))


def fix_line_insert(line: str) -> str:
    """符号数为单数：补符号模式（原逻辑）。"""
    stack = []          # [(pair_id, open_char, pos)]
    insertions = []
    segment_start = 0
    chars = list(line)

    for i, ch in enumerate(line):
        if ch in OPEN_TO_ID:
            pid = OPEN_TO_ID[ch]
            if not stack:
                segment_start = i
            stack.append((pid, ch, i))
            continue

        if ch in CLOSE_TO_ID:
            pid = CLOSE_TO_ID[ch]

            if not stack:
                insertions.append((segment_start, ID_TO_OPEN[pid]))
                segment_start = i + 1
                continue

            top_pid, top_ch, top_pos = stack[-1]

            if top_pid == pid:
                stack.pop()
                if not stack:
                    segment_start = i + 1
                continue

            match_index = None
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == pid:
                    match_index = k
                    break

            if match_index is not None:
                for k in range(len(stack) - 1, match_index, -1):
                    insertions.append((i, ID_TO_CLOSE[stack[k][0]]))
                del stack[match_index:]
                if not stack:
                    segment_start = i + 1
            else:
                use_full = (ch == ')' and i > 0 and is_chinese(line[i - 1]))
                if use_full:
                    chars[i] = '）'
                    open_char = '（'
                else:
                    open_char = ID_TO_OPEN[pid]
                insertions.append((find_open_insert_pos(line, i), open_char))

    for pid, open_ch, pos in reversed(stack):
        insertions.append((len(line), ID_TO_CLOSE[pid]))

    return unify_quotes(apply_insertions(''.join(chars), insertions))


def fix_line(line: str) -> str:
    """按行内符号个数的奇偶选模式：双数替换优先，单数补符号。"""
    if count_bracket_chars(line) % 2 == 0:
        return fix_line_substitute(line)
    return fix_line_insert(line)


def make_output_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    return f"{base}_2{ext}"


def main():
    if len(sys.argv) != 2:
        print("用法: python fix_brackets.py <文件路径>", file=sys.stderr)
        sys.exit(2)

    src_path = sys.argv[1]
    dst_path = make_output_path(src_path)

    try:
        with open(src_path, 'r', encoding='utf-8-sig') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"文件不存在: {src_path}", file=sys.stderr)
        sys.exit(1)
    except UnicodeDecodeError as e:
        print(f"文件编码不是 UTF-8 或无法解码: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"读取文件失败: {e}", file=sys.stderr)
        sys.exit(1)

    lines = content.splitlines()
    merged_lines, merge_count = merge_cross_lines(lines)

    fixed_lines = []
    fix_count = 0
    for line in merged_lines:
        fixed = fix_line(line)
        if fixed != line:
            fix_count += 1
        fixed_lines.append(fixed)

    try:
        with open(dst_path, 'w', encoding='utf-8', newline='') as f:
            for line in fixed_lines:
                f.write(line + '\n')
    except OSError as e:
        print(f"写入文件失败: {e}", file=sys.stderr)
        sys.exit(1)

    total_modified = merge_count + fix_count
    print(f"已生成: {dst_path}")
    print(f"跨行合并: {merge_count} 处")
    print(f"行内修复: {fix_count} 行")
    print(f"共修改: {total_modified} 行数据")


if __name__ == '__main__':
    main()