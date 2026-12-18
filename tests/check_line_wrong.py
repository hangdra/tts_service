#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 整合：括号配对错误检查 + 行首符号检查
# 逐条输出：行号 错误类型 ： 行内容
# 最后汇总：文件名 错误类型 错误个数

import sys
import os
import unicodedata

# ---------- 括号配对检查 ----------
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

# 行首符号检查的例外开符号
EXCEPTIONS = set("\"“‘「『《〈（([{【〔")


ERROR_ORDER = ["情形1", "情形2/交叉", "情形3", "符号开头"]


def check_line_brackets(line: str):
    """返回错误列表：(列号, 错误类型, 错误说明)"""
    stack = []
    errors = []

    for col, ch in enumerate(line, start=1):
        if ch in OPEN_TO_ID:
            stack.append((OPEN_TO_ID[ch], ch, col))
            continue

        if ch in CLOSE_TO_ID:
            idx = CLOSE_TO_ID[ch]

            if not stack:
                errors.append((col, "情形3",
                    f"先出现闭符号“{ch}”，没有可匹配的开符号“{PAIRS[idx][0]}”"))
                continue

            top_idx, top_ch, top_col = stack[-1]

            if top_idx == idx:
                stack.pop()
                continue

            match_pos = None
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0] == idx:
                    match_pos = i
                    break

            if match_pos is not None:
                match_ch = stack[match_pos][1]
                match_col = stack[match_pos][2]
                errors.append((col, "情形2/交叉",
                    f"闭符号“{ch}”对应第{match_col}列开符号“{match_ch}”，"
                    f"但栈顶第{top_col}列“{top_ch}”尚未闭合，属于交叉嵌套"))
                del stack[match_pos:]
            else:
                errors.append((col, "情形3",
                    f"闭符号“{ch}”没有对应的未闭合开符号“{PAIRS[idx][0]}”"))

    for idx, ch, col in stack:
        errors.append((col, "情形1",
            f"开符号“{ch}”未匹配对应闭符号“{PAIRS[idx][1]}”"))

    return errors


def is_symbol(ch: str) -> bool:
    """判断字符是否为标点/符号（不含字母、数字、汉字）。"""
    cat = unicodedata.category(ch)
    return cat[0] in ('P', 'S')


def process_file(path: str, summary: dict):
    with open(path, "r", encoding="utf-8-sig") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\n\r")

            # 1. 括号配对检查
            for col, kind, msg in check_line_brackets(line):
                print(f"{lineno} {kind} ： {line}")
                key = (path, kind)
                summary[key] = summary.get(key, 0) + 1

            # 2. 行首符号检查
            s = line.strip()
            if s:
                first = s[0]
                if first not in EXCEPTIONS and is_symbol(first):
                    print(f"{lineno} 符号开头 ： {line}")
                    key = (path, "符号开头")
                    summary[key] = summary.get(key, 0) + 1


def main():
    if len(sys.argv) < 2:
        print("用法: python check_all.py <文件路径> [文件路径 ...]", file=sys.stderr)
        sys.exit(2)

    files = sys.argv[1:]
    summary = {}

    for path in files:
        try:
            process_file(path, summary)
        except FileNotFoundError:
            print(f"文件不存在: {path}", file=sys.stderr)
        except UnicodeDecodeError as e:
            print(f"文件编码不是 UTF-8 或无法解码: {path}: {e}", file=sys.stderr)
        except OSError as e:
            print(f"读取文件失败: {path}: {e}", file=sys.stderr)

    print("\n汇总（文件名，错误类型，错误个数）：")
    print("文件名\t错误类型\t错误个数")

    has_error = False
    for path in files:
        name = os.path.basename(path)
        for kind in ERROR_ORDER:
            cnt = summary.get((path, kind), 0)
            if cnt:
                print(f"{name}\t{kind}\t{cnt}")
                has_error = True

    if not has_error:
        print("无错误")


if __name__ == "__main__":
    main()