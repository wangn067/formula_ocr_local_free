# -*- coding: utf-8 -*-
"""
数学试卷结构化解析模块。

目标：把清洗后的 Markdown 拆成"题号 + 题干 + 选项"。
核心约束（验收要求）：
1. 不强制对 A/B/C/D 排序，保留 OCR 原始顺序。
2. 不把题号 0 的碎片合并到第一题。
3. 独立公式中的 array 环境若包含 A/B/C/D 标记，应拆为选项。
4. 题干与选项分离；缺失选项时给出警告。
5. 绝不把 [公式需校对] 写入任何输出文本。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from latex_normalizer import split_markdown


@dataclass
class MathBlock:
    type: str  # 'text' | 'inline_math' | 'display_math'
    content: str


@dataclass
class Option:
    label: str
    content: str


@dataclass
class Question:
    number: int
    stem_blocks: list[MathBlock]
    options: list[Option]
    options_same_line: bool = False
    warnings: list[str] = field(default_factory=list)
    needs_review: bool = False  # 是否有公式需要校对（仅用于网页标记）

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "stem_blocks": [{"type": b.type, "content": b.content} for b in self.stem_blocks],
            "options": [{"label": o.label, "content": o.content} for o in self.options],
            "options_same_line": self.options_same_line,
            "warnings": self.warnings,
            "needs_review": self.needs_review,
        }


_OPTION_RE = re.compile(r"^\s*([A-D])\s*[.．、]\s*(.*)$", re.DOTALL)
_OPTION_INLINE_RE = re.compile(r"([A-D])\s*[.．、]\s*")
_QUESTION_START_RE = re.compile(r"^\s*(?:#+\s*)?(\d+)\.[\s\t]*")


def _strip_display_delimiters(text: str) -> str:
    text = text.strip()
    if text.startswith("$$") and text.endswith("$$"):
        return text[2:-2].strip()
    return text


def _mask_math_for_option_scan(line: str) -> str:
    """把行内/独立公式替换为等长空格，避免选项标记误匹配到公式内部。"""
    masked = re.sub(r"\$\$.*?\$\$", lambda m: " " * len(m.group(0)), line, flags=re.S)
    masked = re.sub(r"\$[^$\n]+\$", lambda m: " " * len(m.group(0)), masked)
    return masked


def _parse_blocks(text: str) -> list[MathBlock]:
    """把一段文字拆成普通文字 / 行内公式 / 独立公式块。"""
    blocks: list[MathBlock] = []
    for seg in split_markdown(text):
        if seg.kind == "inline_math":
            inner = seg.content[1:-1] if seg.content.startswith("$") and seg.content.endswith("$") else seg.content
            blocks.append(MathBlock("inline_math", inner.strip()))
        elif seg.kind == "display_math":
            inner = _strip_display_delimiters(seg.content)
            blocks.append(MathBlock("display_math", inner))
        else:
            blocks.append(MathBlock("text", seg.content))
    return blocks


_ARRAY_COLSPEC_RE = re.compile(r"^[clr|\s@p\.]+$", re.I)


def _split_array_options(latex: str) -> list[Option] | None:
    """
    尝试从 array 环境中拆出 A/B/C/D 选项。
    例如：\\begin{array}{...} {5} & {B .-5} & {C . 6} & {D .-6} \\ \\end{array}
    先显式移除列格式说明 {c c c c}，再按 & / \\ 拆分 cell；
    若第一个 cell 没有选项标记，则默认作为 A 选项内容（A. 往往在 array 外）。
    """
    if "array" not in latex:
        return None
    m = re.search(r"\\begin\{array\}(?:\s*\{[^{}]*\})?\s*(.*?)\\end\{array\}", latex, re.S)
    if not m:
        return None
    body = m.group(1)
    cells = re.split(r"(?:&|\\\\)", body)
    options: list[Option] = []
    for cell in cells:
        cell = cell.strip().strip("{}").strip()
        if not cell:
            continue
        cell = re.sub(r"^\{(.+)\}$", r"\1", cell).strip()
        mm = _OPTION_RE.match(cell)
        if mm:
            label = mm.group(1)
            content = mm.group(2).strip()
            options.append(Option(label, content))
        else:
            if not options:
                options.append(Option("A", cell))
            else:
                options[-1].content += " " + cell
    return options if options else None


def _extract_options(lines: list[str]) -> tuple[list[Option], bool, list[str]]:
    """
    从若干行文本中提取 A/B/C/D 选项。
    返回 (选项列表, 是否原本在同一行, 剩余非选项文本行)。
    """
    options: list[Option] = []
    remaining: list[str] = []
    same_line_count = 0
    pending_empty_option: Option | None = None

    def _flush_pending() -> None:
        nonlocal pending_empty_option
        if pending_empty_option is not None:
            options.append(pending_empty_option)
            pending_empty_option = None

    for raw_line in lines:
        line_stripped = raw_line.rstrip()
        if not line_stripped:
            remaining.append(raw_line)
            continue

        line_blocks = _parse_blocks(line_stripped)
        array_opts: list[Option] | None = None
        for blk in line_blocks:
            if blk.type == "display_math":
                array_opts = _split_array_options(blk.content)
                if array_opts:
                    break
        if array_opts:
            same_line_count += 1
            if pending_empty_option is not None and array_opts:
                if array_opts[0].label == pending_empty_option.label:
                    pending_empty_option.content = array_opts[0].content
                    options.append(pending_empty_option)
                    array_opts = array_opts[1:]
                else:
                    options.append(pending_empty_option)
                pending_empty_option = None
            options.extend(array_opts)
            continue

        masked = _mask_math_for_option_scan(line_stripped)
        markers = list(_OPTION_INLINE_RE.finditer(masked))
        if len(markers) > 1:
            _flush_pending()
            same_line_count += 1
            for idx, m in enumerate(markers):
                label = m.group(1)
                start = m.end()
                end = markers[idx + 1].start() if idx + 1 < len(markers) else len(line_stripped)
                content = line_stripped[start:end].strip()
                content = re.sub(r"^[.．、\s]+", "", content)
                options.append(Option(label, content))
            continue

        if len(markers) == 1 and markers[0].start() == 0:
            m = markers[0]
            label = m.group(1)
            content = line_stripped[m.end():].strip()
            content = re.sub(r"^[.．、\s]+", "", content)
            _flush_pending()
            if not content:
                pending_empty_option = Option(label, "")
            else:
                options.append(Option(label, content))
            continue

        if pending_empty_option is not None:
            text_without_math = re.sub(r"\$+.*?\$+", "", line_stripped).strip()
            if text_without_math:
                pending_empty_option.content = line_stripped.strip()
                options.append(pending_empty_option)
                pending_empty_option = None
                continue
            else:
                options.append(pending_empty_option)
                pending_empty_option = None
        remaining.append(raw_line)

    _flush_pending()
    options_same_line = same_line_count > 0 and len(options) > 1
    return options, options_same_line, remaining


def _strip_section_headers(text: str) -> str:
    """去掉试卷级标题，避免干扰题号解析。"""
    lines = text.splitlines()
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#") and any(k in s for k in ("卷", "题", "选择", "填空", "解答")):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _deduplicate_question_numbers(text: str) -> tuple[str, list[str]]:
    """Pix2Text 有时会重复输出同一道题。检测重复题号，保留第一次出现。"""
    warnings: list[str] = []
    seen: set[int] = set()
    lines = text.splitlines()
    out: list[str] = []
    for line in lines:
        m = _QUESTION_START_RE.match(line)
        if m:
            num = int(m.group(1))
            if num in seen:
                warnings.append(f"题号 {num} 出现重复，已忽略重复段落")
                continue
            seen.add(num)
        out.append(line)
    return "\n".join(out), warnings


def _split_by_questions(text: str) -> list[tuple[int | None, str]]:
    """按题号把文本切分为若干段。无题号的头部作为 (None, text)。"""
    pattern = re.compile(r"^\s*(?:#+\s*)?(\d+)\.[\s\t]*", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        return [(None, text)]

    chunks: list[tuple[int | None, str]] = []
    start = 0
    for i, m in enumerate(matches):
        if m.start() > start:
            chunks.append((None, text[start:m.start()]))
        num = int(m.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append((num, text[m.start():end]))
        start = end
    return chunks


def parse_questions(text: str) -> list[Question]:
    """
    把清洗后的 Markdown 解析为 Question 列表。

    规则：
    1. 题号格式：行首 "1. " / "## 1. " 等。
    2. 从当前题号到下一个题号之间属于同一道题。
    3. A/B/C/D 选项保留原始顺序，不强制排序。
    4. 题干与选项分离；缺失选项时警告。
    5. 题号 0 仅作为前导碎片保留，不合并到第一题。
    """
    text = _strip_section_headers(text)
    text, dup_warnings = _deduplicate_question_numbers(text)

    chunks = _split_by_questions(text)
    questions: list[Question] = []
    orphan_texts: list[str] = []

    for num, chunk in chunks:
        if num is None:
            orphan_texts.append(chunk.strip())
            continue

        lines = chunk.splitlines()
        body_lines = list(lines)
        for idx, line in enumerate(body_lines):
            if line.strip():
                body_lines[idx] = re.sub(r"^\s*(?:#+\s*)?\d+\.[\s\t]*", "", line)
                break

        opts, same_line, leftover = _extract_options(body_lines)
        stem_text = "\n".join(leftover).strip()
        stem_blocks = _parse_blocks(stem_text)

        warns: list[str] = []
        labels = [o.label for o in opts]
        unique_labels = set(labels)
        if labels and unique_labels != {"A", "B", "C", "D"}:
            warns.append(f"选项不全，当前仅有 {labels}")
        if len(labels) != len(unique_labels):
            dup = [l for l in labels if labels.count(l) > 1]
            warns.append(f"存在重复选项标签：{dup}")

        q = Question(
            number=num,
            stem_blocks=stem_blocks,
            options=opts,
            options_same_line=same_line,
            warnings=warns,
        )
        questions.append(q)

    if orphan_texts:
        combined = "\n\n".join(orphan_texts)
        opts, same_line, leftover = _extract_options(combined.splitlines())
        stem_text = "\n".join(leftover).strip()
        q0 = Question(
            number=0,
            stem_blocks=_parse_blocks(stem_text),
            options=opts,
            options_same_line=same_line,
            warnings=["此段无题号，作为前导碎片保留"],
        )
        questions.insert(0, q0)

    if dup_warnings:
        if questions:
            questions[0].warnings.extend(dup_warnings)

    return questions


def stem_blocks_to_text(blocks: list[dict[str, Any]]) -> str:
    """把 stem_blocks 列表转为可读的文本（公式用 $...$ 包裹）。"""
    return "".join(
        f"${b['content']}$" if b.get("type") in ("inline_math", "display_math") else b.get("content", "")
        for b in blocks
    )


def _wrap_math(content: str, kind: str) -> str:
    """把公式内容包裹为 Markdown 数学分隔符。绝不附加 [公式需校对] 标记。"""
    if kind == "display_math":
        return f"\n\n$${content}$$\n\n"
    else:
        return f"${content}$"


def questions_to_markdown(questions: list[Question]) -> str:
    """把结构化题目重新组装为 Markdown，保证题号、题干、选项顺序。绝不写入 [公式需校对]。
    题目之间保持一个空行，不在选项之后添加多余空行。"""
    _num_prefix_re = re.compile(r"^\s*\d+\s*[.．、]\s*")
    parts: list[str] = []
    for q in questions:
        stem_text = ""
        for b in q.stem_blocks:
            seg = ""
            if b.type in ("inline_math", "display_math"):
                seg = _wrap_math(b.content, b.type)
            else:
                seg = b.content
            # 避免相邻行内公式产生 $$ 被 Pandoc 误判为 display math
            if seg.startswith("$") and stem_text.endswith("$"):
                stem_text += " "
            stem_text += seg
        stem_text = re.sub(r"\n{2,}", "\n\n", stem_text).strip()
        # 去掉题干中可能残留的题号前缀（避免双题号）
        stem_text = _num_prefix_re.sub("", stem_text, count=1).strip()
        line = f"{q.number}. {stem_text}" if q.number and q.number > 0 else stem_text
        parts.append(line)

        if q.options:
            opts = [f"{o.label}. {o.content}" for o in q.options]
            # 计算是否可在单行放下（粗略按字符数，中文字符占 2）
            def _visual_width(s: str) -> int:
                return sum(2 if ord(ch) > 127 else 1 for ch in s)
            total_width = sum(_visual_width(o) for o in opts) + 6 * (len(opts) - 1)
            force_same_line = q.options_same_line or len(opts) == 4
            if force_same_line and total_width <= 80:
                parts.append("    ".join(opts))
            elif len(opts) == 4:
                parts.append(f"{opts[0]}    {opts[1]}")
                parts.append(f"{opts[2]}    {opts[3]}")
            else:
                parts.extend(opts)

    # 题目之间用一个空行分隔，不使用连续空行
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    sample = """1. 设集合 $A=\\{0,-a\\}$，$B=\\{1,a-2,2a-2\\}$，若 $A\\subseteq B$，则 $a=(\\quad)$。

A. 1    B. 2    C. 3    D. 4

2. 若 $x^2-3x+2=0$，则 $x=$。

A. 1
B. 2
C. 3
D. 4
"""
    qs = parse_questions(sample)
    for q in qs:
        print(q.to_dict())
    print("--- reconstructed ---")
    print(questions_to_markdown(qs))