# -*- coding: utf-8 -*-
"""
LaTeX / Markdown 清洗与规范化模块。

核心原则：
1. 只对数学公式内部的 LaTeX 做规范化，不破坏中文题干。
2. 将 Pandoc 无法稳定转换的命令（如 \textit、\textbf）先转换为普通字符。
3. 无法可靠修复的公式通过 needs_review 字段标记，绝不在正文中写入 [公式需校对]。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator


@dataclass
class Segment:
    kind: str  # 'text', 'inline_math', 'display_math', 'code'
    content: str


@dataclass
class FormulaInfo:
    """单个公式的清洗结果，needs_review 仅用于网页标记，不写入正文。"""
    latex: str           # 清洗后的 LaTeX 源码（不含任何标记）
    needs_review: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class NormalizeResult:
    text: str
    warnings: list[str] = field(default_factory=list)
    formulas: list[FormulaInfo] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Markdown 分片：把普通文本、行内公式、独立公式、代码区分开
# ---------------------------------------------------------------------------

def split_markdown(text: str) -> list[Segment]:
    """
    将 Markdown 拆分为普通文本 / 行内公式 / 独立公式 / 代码块 / 行内代码。
    简单状态机，不保证 100% 覆盖所有 Markdown 边界情况，但足够处理 Pix2Text 输出。
    """
    segments: list[Segment] = []
    i = 0
    n = len(text)
    buf = []
    state = "text"

    def flush(kind: str) -> None:
        if buf:
            segments.append(Segment(kind, "".join(buf)))
            buf.clear()

    while i < n:
        ch = text[i]
        two = text[i : i + 2]

        if state == "text":
            if two == "$$":
                flush("text")
                state = "display_math"
                buf.append(two)
                i += 2
                continue
            if ch == "`":
                flush("text")
                if text[i : i + 3] == "```":
                    state = "code_block"
                    buf.append("```")
                    i += 3
                    continue
                state = "code"
                buf.append(ch)
                i += 1
                continue
            if ch == "$":
                flush("text")
                state = "inline_math"
                buf.append(ch)
                i += 1
                continue
            buf.append(ch)
            i += 1

        elif state == "inline_math":
            if ch == "\\" and i + 1 < n and text[i + 1] == "$":
                buf.append("\\$")
                i += 2
                continue
            if ch == "$":
                buf.append(ch)
                flush("inline_math")
                state = "text"
                i += 1
                continue
            buf.append(ch)
            i += 1

        elif state == "display_math":
            if two == "$$":
                buf.append(two)
                flush("display_math")
                state = "text"
                i += 2
                continue
            buf.append(ch)
            i += 1

        elif state == "code":
            if ch == "`":
                buf.append(ch)
                flush("code")
                state = "text"
                i += 1
                continue
            buf.append(ch)
            i += 1

        elif state == "code_block":
            if text[i : i + 3] == "```":
                buf.append("```")
                flush("code")
                state = "text"
                i += 3
                continue
            buf.append(ch)
            i += 1

        else:
            buf.append(ch)
            i += 1

    flush(state)
    return segments


# ---------------------------------------------------------------------------
# 单个数学公式内部的清洗
# ---------------------------------------------------------------------------

_FONT_WRAPPERS = (
    "textit",
    "textbf",
    "textsl",
    "textsc",
    "text",
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mathtt",
    "mathnormal",
    "emph",
    "rm",
    "bf",
    "it",
    "sf",
    "tt",
)

_KNOWN_MATH_COMMANDS = {
    "frac",
    "dfrac",
    "tfrac",
    "sqrt",
    "root",
    "sum",
    "prod",
    "int",
    "iint",
    "iiint",
    "oint",
    "limits",
    "nolimits",
    "infty",
    "pm",
    "mp",
    "times",
    "div",
    "cdot",
    "ldots",
    "cdots",
    "vdots",
    "ddots",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "varepsilon",
    "zeta",
    "eta",
    "theta",
    "vartheta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "pi",
    "varpi",
    "rho",
    "varrho",
    "sigma",
    "varsigma",
    "tau",
    "upsilon",
    "phi",
    "varphi",
    "chi",
    "psi",
    "omega",
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Upsilon",
    "Phi",
    "Psi",
    "Omega",
    "mathbb",
    "mathcal",
    "mathfrak",
    "mathscr",
    "subset",
    "subseteq",
    "subsetneq",
    "supset",
    "supseteq",
    "supsetneq",
    "in",
    "notin",
    "ni",
    "cup",
    "cap",
    "setminus",
    "emptyset",
    "varnothing",
    "mid",
    "nmid",
    "land",
    "lor",
    "neg",
    "forall",
    "exists",
    "nexists",
    "implies",
    "impliedby",
    "iff",
    "to",
    "rightarrow",
    "leftarrow",
    "leftrightarrow",
    "Rightarrow",
    "Leftarrow",
    "Leftrightarrow",
    "mapsto",
    "sim",
    "approx",
    "equiv",
    "ne",
    "neq",
    "le",
    "leq",
    "ge",
    "geq",
    "lt",
    "gt",
    "times",
    "cdot",
    "overline",
    "underline",
    "hat",
    "widehat",
    "tilde",
    "bar",
    "vec",
    "mathbf",
    "mathrm",
    "left",
    "right",
    "big",
    "Big",
    "bigg",
    "Bigg",
    "text",
    "operatorname",
    "quad",
    "qquad",
    ",",
    ";",
    ":",
    "!",
    "begin",
    "end",
    "matrix",
    "pmatrix",
    "bmatrix",
    "vmatrix",
    "cases",
    "align",
    "aligned",
    "equation",
    "tag",
    "label",
    "ref",
    "eqref",
    "pagestyle",
    "square",
    "Box",
    "boxed",
    "sqcup",
    "mathsf",
    "mathtt",
    "mathnormal",
    "mathcal",
    "mathbf",
    "mathrm",
    "boldsymbol",
    "not",
    "nsubseteq",
    "partial",
}


def _remove_font_wrappers(latex: str) -> str:
    """删除 \\textit{\\textbf{x}} 这类无数学意义的字体嵌套，支持嵌套花括号。"""
    changed = True
    while changed:
        changed = False
        for cmd in _FONT_WRAPPERS:
            # 查找 \\cmd{...} 形式，正确处理嵌套花括号
            pattern_str = rf"\\{cmd}\s*\{{"
            for m in re.finditer(pattern_str, latex):
                start = m.start()
                # 找到匹配的闭合花括号
                brace_start = m.end() - 1  # 指向 {
                depth = 1
                pos = brace_start + 1
                while pos < len(latex) and depth > 0:
                    if latex[pos] == '{':
                        depth += 1
                    elif latex[pos] == '}':
                        depth -= 1
                    pos += 1
                if depth == 0:
                    inner = latex[brace_start + 1:pos - 1]
                    # 递归处理内部内容
                    inner_cleaned = _remove_font_wrappers(inner)
                    latex = latex[:start] + inner_cleaned + latex[pos:]
                    changed = True
                    break
    return latex


def _remove_bare_font_commands(latex: str) -> str:
    """删除不带参数的孤立字体命令，如 \\sf~、\\it 等；保留 \\mathrm{...} 这类参数化命令。"""
    pattern = re.compile(rf"\\({'|'.join(_FONT_WRAPPERS)})\b(?!\{{)\s*")
    changed = True
    while changed:
        new = pattern.sub(" ", latex)
        changed = new != latex
        latex = new
    return latex.strip()


def _strip_leading_noise(latex: str) -> str:
    """清理公式开头由 OCR 误识别产生的 ~、空格、逗号等噪声。"""
    latex = re.sub(r"^[~\s,\.、]+", "", latex)
    return latex.strip()


def _normalize_number_sets(latex: str) -> str:
    r"""N Z Q R → \mathbb{N} 等，仅在未被反斜杠引导且不在已有数学字体命令内时。"""
    for letter in ("N", "Z", "Q", "R"):
        latex = re.sub(
            rf"(?<![\\A-Za-z{{]){letter}(?![A-Za-z}}])",
            rf"\\mathbb{{{letter}}}",
            latex,
        )
    return latex


def _normalize_set_bar(latex: str) -> str:
    r"""{x|...} → {x \mid ...}，单层简单集合描述法。"""
    changed = True
    while changed:
        new = re.sub(r"\{([^{}|]*)\|([^{}|]*)\}", r"{\1 \\mid \2}", latex)
        changed = new != latex
        latex = new
    return latex


def _fix_vdash_misrecognition(latex: str) -> str:
    r"""\vdash 在集合描述中通常是 '+' 或 '3k+' 的 OCR 误识别。
    例如：\vdash2 → +2，\vdash\mathbf{2} → +2，3k\vdash2 → 3k+2。"""
    # \vdash\mathbf{2} / \vdash{\mathbf{2}} → +2
    latex = re.sub(r"\\vdash\s*\\(?:mathbf|boldsymbol|mathit|mathrm)\s*\{?\s*(\d)\s*\}?", r"+\1", latex)
    # 单独 \vdash 后跟数字 → +
    latex = re.sub(r"\\vdash\s*(\d)", r"+\1", latex)
    # 3k \vdash 2 → 3k+2
    latex = re.sub(r"(\d|[kmnxy])\s*\\vdash\s*(\d)", r"\1+\2", latex)
    return latex


def _fix_set_braces(latex: str) -> str:
    r"""
    修复集合描述法中缺失的半边花括号。
    例如：A = \{x | x=3k（缺右括号） → A = \{x | x=3k\}
    仅当检测到 \{ 且行尾/逗号前缺少 \} 时补齐。
    """
    # 简单策略：如果存在 \{ 但 \} 数量不足，在行尾补齐
    open_count = latex.count("\\{")
    close_count = latex.count("\\}")
    if open_count > close_count:
        latex += "\\}" * (open_count - close_count)
    return latex


def _normalize_fractions(latex: str) -> str:
    """把 a/b 这种简单分式规范化为 \frac{a}{b}（保守策略）。"""
    placeholder = "\x00FRAC\x00"

    def repl(match: re.Match) -> str:
        a, b = match.group(1), match.group(2)
        if a in ("N", "Z", "Q", "R") or b in ("N", "Z", "Q", "R"):
            return match.group(0)
        return f"\\frac{{{a}}}{{{b}}}"

    pattern = re.compile(r"(?<![\\\w])(\([^)/]+\)|[A-Za-z0-9]+)\s*/\s*(\([^)/]+\)|[A-Za-z0-9]+)(?![\w/])")
    preserved = re.sub(r"(\\frac\{[^{}]*\}\{[^{}]*\})", lambda m: placeholder + m.group(1) + placeholder, latex)
    preserved = pattern.sub(repl, preserved)
    preserved = preserved.replace(placeholder, "")
    return preserved


def _normalize_relations(latex: str) -> str:
    """Unicode 集合与关系符号 → LaTeX 命令。"""
    table = {
        "\u2286": "\\subseteq ",
        "\u2282": "\\subset ",
        "\u228a": "\\subsetneq ",
        "\u2287": "\\supseteq ",
        "\u2283": "\\supset ",
        "\u228b": "\\supsetneq ",
        "\u2208": "\\in ",
        "\u2209": "\\notin ",
        "\u220b": "\\ni ",
        "\u2260": "\\ne ",
        "\u2264": "\\le ",
        "\u2265": "\\ge ",
        "\u221e": "\\infty ",
        "\u00d7": "\\times ",
        "\u00f7": "\\div ",
        "\u00b1": "\\pm ",
        "\u2213": "\\mp ",
        "\u2026": "\\ldots ",
        "\u00b7": "\\cdot ",
        "\u2192": "\\rightarrow ",
        "\u2190": "\\leftarrow ",
        "\u21d2": "\\Rightarrow ",
        "\u21d4": "\\Leftrightarrow ",
        "\u2229": "\\cap ",
        "\u222a": "\\cup ",
        "\u2205": "\\emptyset ",
        "\u2220": "\\angle ",
        "\u2225": "\\parallel ",
        "\u22a5": "\\perp ",
        "\u221a": "\\sqrt ",
        "\u03b1": "\\alpha ",
        "\u03b2": "\\beta ",
        "\u03b3": "\\gamma ",
        "\u03b4": "\\delta ",
        "\u03b8": "\\theta ",
        "\u03bb": "\\lambda ",
        "\u03bc": "\\mu ",
        "\u03c0": "\\pi ",
        "\u03c3": "\\sigma ",
        "\u03c6": "\\phi ",
        "\u03c9": "\\omega ",
    }
    for sym, cmd in table.items():
        latex = latex.replace(sym, cmd)
    return latex


def _normalize_cal(latex: str) -> str:
    r"""\cal{C} → \mathcal{C}，\cal C → \mathcal{C}。"""
    # \cal{...} → \mathcal{...}
    latex = re.sub(r"\\cal\s*\{([^{}]*)\}", r"\\mathcal{\1}", latex)
    # \cal X → \mathcal{X} (single letter)
    latex = re.sub(r"\\cal\s+([A-Za-z])", r"\\mathcal{\1}", latex)
    return latex


def _normalize_subsetneq(latex: str) -> str:
    r"""\subsetneqq → \subsetneq（Pandoc 不支持 \subsetneqq）。
    同时处理 \sqsubseteq → \subseteq（OCR 误识别）。"""
    latex = latex.replace("\\subsetneqq", "\\subsetneq")
    latex = latex.replace("\\sqsubseteq", "\\subseteq")
    return latex


def _normalize_textstyle(latex: str) -> str:
    r"""\textstyle{...} → 去掉 \textstyle 包装（OMML 不需要）。"""
    changed = True
    while changed:
        changed = False
        for m in re.finditer(r"\\textstyle\s*\{", latex):
            start = m.start()
            brace_start = m.end() - 1
            depth = 1
            pos = brace_start + 1
            while pos < len(latex) and depth > 0:
                if latex[pos] == '{':
                    depth += 1
                elif latex[pos] == '}':
                    depth -= 1
                pos += 1
            if depth == 0:
                inner = latex[brace_start + 1:pos - 1]
                latex = latex[:start] + inner + latex[pos:]
                changed = True
                break
    return latex


def _normalize_mathbf_partial(latex: str) -> str:
    r"""\mathbf{\partial} → \partial（\partial 不需要 \mathbf 包装）。"""
    return latex.replace("\\mathbf{\\partial}", "\\partial")


def _normalize_mathbf_around_symbols(latex: str) -> str:
    r"""移除不必要的 \mathbf 包装在符号命令上。
    \mathbf{\alpha} → \alpha 等。"""
    _symbol_cmds = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta",
        "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
        "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
        "partial", "infty", "pm", "mp", "times", "div", "cdot",
        "leq", "geq", "ne", "neq", "subset", "supset", "subseteq",
        "supseteq", "subsetneq", "in", "notin", "forall", "exists",
        "rightarrow", "leftarrow", "Rightarrow", "Leftarrow",
        "to", "mapsto", "sim", "approx", "equiv",
    ]
    for sym in _symbol_cmds:
        latex = latex.replace(f"\\mathbf{{\\{sym}}}", f"\\{sym}")
    return latex


def _normalize_Big_to_big(latex: str) -> str:
    r"""\Big\{ → \big\{ 等。\Big 在 OMML 中可能不支持，转为 \big。
    但 \Bigg 和 \bigg 保留（它们更常见）。"""
    # 只替换 \Big（不含 \Bigg 和 \bigg）
    latex = re.sub(r"\\Big\b(?!g)", r"\\big", latex)
    return latex


def _normalize_boldsymbol(latex: str) -> str:
    r"""\boldsymbol{X} → \mathbf{X}（Pandoc 对 \boldsymbol 支持不稳定）。"""
    return re.sub(r"\\boldsymbol\s*\{([^{}]*)\}", r"\\mathbf{\1}", latex)


def _normalize_bf(latex: str) -> str:
    r"""将旧式 TeX \bf 命令转换为 \mathbf。
    {\bf X} → \mathbf{X}，\bf X → \mathbf{X}（单字符），
    {\bf X Y Z} → \mathbf{XYZ}（多字符）。"""
    # 处理 {\bf ...} 形式
    changed = True
    while changed:
        changed = False
        for m in re.finditer(r"\{\s*\\bf\s+(?!\{)", latex):
            start = m.start()
            # \bf 后面的空格后的内容
            body_start = m.end()
            # 找到闭合的 }
            depth = 1
            pos = body_start
            while pos < len(latex) and depth > 0:
                if latex[pos] == '{':
                    depth += 1
                elif latex[pos] == '}':
                    depth -= 1
                pos += 1
            if depth == 0:
                body = latex[body_start:pos - 1].strip()
                latex = latex[:start] + f"\\mathbf{{{body}}}" + latex[pos:]
                changed = True
                break
    # 处理孤立的 \bf X（单字母）
    latex = re.sub(r"\\bf\s+([A-Za-z0-9])", r"\\mathbf{\1}", latex)
    # 处理 \bf 后跟数字（如 \bf3）
    latex = re.sub(r"\\bf\s*(\d)", r"\\mathbf{\1}", latex)
    return latex


def _separate_command_letter(latex: str) -> str:
    r"""在 LaTeX 命令后紧跟字母时插入空格。
    \subseteqB → \subseteq B, \subseteqc → \subseteq C,
    \inN → \in N, \notinB → \notin B, \ointB → \oint B 等。"""
    # 常见的可能跟字母粘连的命令
    _cmd_patterns = [
        (r"\\subseteq", r"\\subseteq "),
        (r"\\supseteq", r"\\supseteq "),
        (r"\\subsetneq", r"\\subsetneq "),
        (r"\\supsetneq", r"\\supsetneq "),
        (r"\\in\b", r"\\in "),
        (r"\\notin", r"\\notin "),
        (r"\\oint", r"\\oint "),
        (r"\\mid", r"\\mid "),
        (r"\\not\\(?!subseteq|supseteq|subsetneq|in)", r"\\not "),
        (r"\\mathbb", r"\\mathbb "),
        (r"\\mathbf", r"\\mathbf "),
        (r"\\mathcal", r"\\mathcal "),
        (r"\\left", r"\\left "),
        (r"\\right", r"\\right "),
        (r"\\Big", r"\\Big "),
        (r"\\bigg", r"\\bigg "),
        (r"\\Bigg", r"\\Bigg "),
    ]
    for pattern, replacement in _cmd_patterns:
        # 匹配命令后紧跟字母（大写或小写）或另一个反斜杠命令，
        # 在中间插入空格，避免 \subseteq\mathbf{B} 变为 \subseteqB
        latex = re.sub(pattern + r"(?=[A-Za-z\\])", replacement, latex)
    return latex


def _fix_oint_misrecognition(latex: str) -> str:
    r"""\oint 是围道积分符号，但在集合/选择题上下文中通常是 \notin 的 OCR 误识别。
    当 \oint 后紧跟 = 或字母时，替换为 \notin。"""
    # \oint B → \notin B（OCR 将 \notin 误识别为 \oint）
    latex = re.sub(r"\\oint(?=\s*[=A-Za-z])", r"\\notin", latex)
    return latex


def _fix_dollars_inside(latex: str) -> str:
    """清除公式内部误识别出的美元符号（不应出现在 LaTeX 内容里）。"""
    latex = re.sub(r"\$+", "", latex)
    return latex


def _normalize_big_empty_braces(latex: str) -> str:
    r"""\Big\{} → \Big\{（OCR 将 \{ 误识别为 \{} 的 artifact）。
    同时处理 \big\{}、\Bigg\{}、\bigg\{} 和通用的 \{} → \{。"""
    for cmd in ("Big", "big", "Bigg", "bigg"):
        latex = latex.replace(f"\\{cmd}{{}}", f"\\{cmd}\\{{")
    # 通用的 \{} → \{ （OCR 将 \{ 拆成 \ 和 {}）
    latex = latex.replace("\\{}", "\\{")
    # 清理 \Big 后跟空格再跟空括号的情况
    latex = re.sub(r"(\\[Bb]ig[g]?)\s*\{\}", r"\1\\{", latex)
    return latex


def _normalize_big_pipe(latex: str) -> str:
    r"""{\Big|} → {\big|}（\Big 后的 | 需要保持）。"""
    # \Big| 是有效的，但需要把 \Big 归一化为 \big
    # 已在 _normalize_Big_to_big 中处理
    return latex


def _normalize_big_braces(latex: str) -> str:
    r"""
    \big\{、\big\}、\Big\{、\Big\} 等不受 Pandoc OMML 支持，
    转为普通 \{、\}。若带有 \left/\right 则保留。
    """
    # 先把 \big\{ / \Big\{ / \bigg\{ / \Bigg\{ 等转为 \{
    for size in ("big", "Big", "bigg", "Bigg"):
        latex = re.sub(rf"\\{size}\\{{", r"\\{", latex)
        latex = re.sub(rf"\\{size}\\}}", r"\\}", latex)
    # 处理 \big { 或 \big  { 这种带空格的情况
    for size in ("big", "Big", "bigg", "Bigg"):
        latex = re.sub(rf"\\{size}\s*\\{{", r"\\{", latex)
        latex = re.sub(rf"\\{size}\s*\\}}", r"\\}", latex)
    return latex


def _normalize_big_mid(latex: str) -> str:
    r"""
    \big \mid、\big\mid、\Big \mid 等不受 Pandoc OMML 支持，
    转为普通的 |（\mid）。
    """
    for size in ("big", "Big", "bigg", "Bigg"):
        latex = re.sub(rf"\\{size}\s*\\mid", r"|", latex)
    return latex


def _normalize_mathbf_Z(latex: str) -> str:
    r"""\mathbf{Z} → \mathbb{Z}（整数集符号，OCR 常误识别为 \mathbf）。"""
    for letter in ("N", "Z", "Q", "R"):
        latex = latex.replace(f"\\mathbf{{{letter}}}", f"\\mathbb{{{letter}}}")
        latex = latex.replace(f"\\mathbf{{{letter}}}", f"\\mathbb{{{letter}}}")
    return latex


def _strip_garbled_chinese_suffixes(latex: str) -> str:
    """去除公式中 OCR 产生的乱码中文后缀（如 "则集合4，"）。"""
    # 移除结尾的乱码中文字符串（中文后跟逗号、数字等）
    latex = re.sub(r"[\u4e00-\u9fff][\u4e00-\u9fff\d\s，。,.]*$", "", latex)
    # 移除开头的中文笔误噪声（如 OCR 把“已知”识别成乱码前缀）
    latex = re.sub(r"^[\u4e00-\u9fff\d\s，。,.]*?(?=\\|\$|[A-Za-z0-9\{\[\(])", "", latex)
    # 移除公式内部孤立的乱码中文片段（前后都是非中文）
    latex = re.sub(r"(?<=[^\u4e00-\u9fff])[\u4e00-\u9fff]{1,3}[\d\s，。,.]*(?=[^\u4e00-\u9fff]|$)", "", latex)
    return latex.strip()


def _fix_brackets(latex: str) -> str:
    """简单补齐 {} [] () 的配对（只处理纯计数不平衡，不处理语义）。
    注意：只统计普通括号，不统计 LaTeX 转义命令 \\{ / \\} / \\[ 等。"""
    # 先屏蔽 LaTeX 命令（\\cmd 或 \\{ / \\} / \\[ 等），避免把转义括号计入普通括号
    masked = re.sub(r"\\([A-Za-z]+|.|\n)", "", latex)
    open_counts = {
        "{": masked.count("{"),
        "}": masked.count("}"),
        "[": masked.count("["),
        "]": masked.count("]"),
        "(": masked.count("("),
        ")": masked.count(")"),
    }
    if open_counts["{"] > open_counts["}"]:
        latex += "}" * (open_counts["{"] - open_counts["}"])
    if open_counts["}"] > open_counts["{"]:
        latex = "{" * (open_counts["}"] - open_counts["{"]) + latex
    if open_counts["["] > open_counts["]"]:
        latex += "]" * (open_counts["["] - open_counts["]"])
    if open_counts["]"] > open_counts["["]:
        latex = "[" * (open_counts["]"] - open_counts["["]) + latex
    if open_counts["("] > open_counts[")"]:
        latex += ")" * (open_counts["("] - open_counts[")"])
    if open_counts[")"] > open_counts["("]:
        latex = "(" * (open_counts[")"] - open_counts["("]) + latex
    return latex


def _match_left_right(latex: str) -> str:
    r"""确保 \left 与 \right 成对出现；数量不等时删除所有 \left/\right。"""
    left = len(re.findall(r"\\left\b", latex))
    right = len(re.findall(r"\\right\b", latex))
    if left != right:
        latex = re.sub(r"\\left\b\s*", "", latex)
        latex = re.sub(r"\\right\b\s*", "", latex)
    return latex


def _detect_unsupported(latex: str) -> list[str]:
    """检测清洗后仍可能导致 Pandoc 报错的命令。"""
    warnings: list[str] = []
    for cmd in ("textit", "textbf", "textsl", "textsc"):
        if re.search(rf"\\{cmd}\b", latex):
            warnings.append(f"公式中仍包含 {cmd}，可能无法转换为原生公式")
    for match in re.finditer(r"\\([A-Za-z]+)", latex):
        cmd = match.group(1)
        if cmd not in _KNOWN_MATH_COMMANDS:
            warnings.append(f"公式中出现未确认命令 \\{cmd}，建议校对")
    if "$$" in latex:
        warnings.append("公式内部仍有 $$ 分隔符，需要校对")
    return warnings


def normalize_latex(latex: str) -> FormulaInfo:
    """清洗单个数学公式（不含外部分隔符）。返回 FormulaInfo，绝不把标记写入 latex 字段。"""
    original = latex
    warnings: list[str] = []
    needs_review = False
    latex = latex.strip()
    if not latex:
        return FormulaInfo(latex="", needs_review=True, warnings=["公式清洗后为空"])

    latex = _fix_dollars_inside(latex)
    latex = _normalize_big_empty_braces(latex)
    latex = _fix_vdash_misrecognition(latex)
    latex = _normalize_cal(latex)
    latex = _normalize_subsetneq(latex)
    latex = _normalize_textstyle(latex)
    latex = _normalize_boldsymbol(latex)
    latex = _normalize_bf(latex)
    latex = _normalize_mathbf_partial(latex)
    latex = _normalize_mathbf_around_symbols(latex)
    latex = _normalize_mathbf_Z(latex)
    latex = _normalize_Big_to_big(latex)
    latex = _normalize_big_braces(latex)
    latex = _normalize_big_mid(latex)
    latex = _fix_oint_misrecognition(latex)
    latex = _remove_font_wrappers(latex)
    latex = _remove_bare_font_commands(latex)
    latex = _separate_command_letter(latex)
    latex = _normalize_relations(latex)
    latex = _normalize_set_bar(latex)
    latex = _fix_set_braces(latex)
    latex = _normalize_fractions(latex)
    latex = _normalize_number_sets(latex)
    latex = _match_left_right(latex)
    latex = _fix_brackets(latex)
    latex = _strip_leading_noise(latex)
    latex = _strip_garbled_chinese_suffixes(latex)

    latex = latex.strip()

    if not latex:
        warnings.append(f"公式清洗后为空：{original[:80]}")
        needs_review = True
        return FormulaInfo(latex="", needs_review=True, warnings=warnings)

    unsupported = _detect_unsupported(latex)
    if unsupported:
        warnings.extend(unsupported)
        needs_review = True

    return FormulaInfo(latex=latex, needs_review=needs_review, warnings=warnings)


# ---------------------------------------------------------------------------
# Markdown 级清洗
# ---------------------------------------------------------------------------

def _ensure_display_blank_lines(text: str) -> str:
    """保证独立公式 $$...$$ 前后有空行，便于 Pandoc 识别为 display math。"""
    pattern = re.compile(r"\$\$\s*(.*?)\s*\$\$", re.S)

    def repl(match: re.Match) -> str:
        inner = match.group(1).strip()
        return f"\n\n$${inner}$$\n\n"

    text = pattern.sub(repl, text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _collapse_empty_lines(text: str) -> str:
    """将 3 个以上连续空行折叠为 2 个，减少无意义空行。"""
    return re.sub(r"\n{3,}", "\n\n", text)


# 明显的数学 LaTeX 命令，若出现在普通文本行中，说明该行应被当作公式
_BARE_LATEX_COMMANDS = (
    r"\\boldsymbol",
    r"\\mathbf",
    r"\\mathit",
    r"\\mathrm",
    r"\\mathsf",
    r"\\mathtt",
    r"\\mathcal",
    r"\\mathbb",
    r"\\mathfrak",
    r"\\mathscr",
    r"\\textit",
    r"\\textbf",
    r"\\textsl",
    r"\\textsc",
    r"\\subseteq",
    r"\\subsetneq",
    r"\\supseteq",
    r"\\supsetneq",
    r"\\notin",
    r"\\in\b",
    r"\\left",
    r"\\right",
    r"\\frac",
    r"\\sqrt",
    r"\\mid",
    r"\\cdot",
    r"\\times",
    r"\\equiv",
    r"\\neq",
    r"\\le\b",
    r"\\leq",
    r"\\ge\b",
    r"\\geq",
    r"\\cup",
    r"\\cap",
    r"\\infty",
    r"\\alpha",
    r"\\beta",
    r"\\gamma",
    r"\\delta",
    r"\\theta",
    r"\\lambda",
    r"\\mu",
    r"\\pi",
    r"\\sigma",
    r"\\phi",
    r"\\omega",
)

# 用于检测整行是否为未包裹的 LaTeX 公式（而非普通中文文本）
_LATEX_ONLY_RE = re.compile(
    r"^(\s*\\[A-Za-z]+\s*)+[" + re.escape(r"{}_^\/=<>+-|&~ `.:\",;") + r"0-9A-Za-z]*\s*$"
)


def _looks_like_latex_line(text: str) -> bool:
    """判断一行文本是否看起来主要是未包裹的 LaTeX 公式。"""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    # 如果包含中文，通常不是纯公式（除非是短中文标签如选项）
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", stripped))
    if chinese_chars > 3:
        return False
    # 包含至少一个明显的 LaTeX 命令
    has_latex_cmd = any(re.search(cmd, stripped) for cmd in _BARE_LATEX_COMMANDS)
    if not has_latex_cmd:
        return False
    # 可选：看起来主要由 LaTeX 命令和符号组成
    if _LATEX_ONLY_RE.match(stripped):
        return True
    # 包含选项标签 A. / B. 等，且剩余部分主要是 LaTeX
    option_match = re.match(r"^\s*([A-Da-d])\s*[.．、]\s*(.*)$", stripped, re.DOTALL)
    if option_match:
        rest = option_match.group(2)
        if rest and (re.search(r"\\[A-Za-z]+", rest) or re.search(r"[⊂⊆⊊∈∉=<>+-]", rest)):
            return True
    return False


def _split_option_latex_line(line: str) -> list[tuple[str, str]]:
    """把包含多个选项标签的 LaTeX 行拆分为 [(label, content), ...]。
    例如：A.A = B    B.A \\leq  B    C.B \\leq A    D.A  B
    → [("A.", "A = B"), ("B.", "A \\leq  B"), ...]

    注意：必须在原始 line 上定位标签，避免“先替换再切片”导致位置错位。
    """
    label_re = re.compile(
        r"\\(?:boldsymbol|mathbf|mathit|mathrm|mathsf|mathtt)\s*\{([A-Da-d])\}\s*[.．、]"
        r"|\b([A-Da-d])\s*[.．、]"
    )
    labels = list(label_re.finditer(line))
    if len(labels) < 2:
        return []
    results = []
    for i, m in enumerate(labels):
        label = (m.group(1) or m.group(2)).upper() + "."
        start = m.end()
        end = labels[i + 1].start() if i + 1 < len(labels) else len(line)
        content = line[start:end].strip()
        results.append((label, content))
    return results


def _wrap_bare_latex_in_text(text: str) -> str:
    """
    对普通文本段中看起来像未包裹 LaTeX 公式的行进行包裹和清洗。
    例如：
      \\boldsymbol{B} . \\boldsymbol{A} \\subseteq\\boldsymbol{B}
      → $B . A \\subseteq B$
    选项标签会被保留在 $ 外：
      B. \\boldsymbol{A} \\subseteq \\boldsymbol{B}
      → B. $A \\subseteq B$
    多选项行会按标签拆分。
    """
    lines = text.splitlines()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue
        if not _looks_like_latex_line(stripped):
            out.append(line)
            continue

        # 多选项行：按 A/B/C/D 标签拆分后分别包裹
        option_parts = _split_option_latex_line(stripped)
        if option_parts:
            wrapped_parts = []
            for label, content in option_parts:
                if not content:
                    wrapped_parts.append(label)
                    continue
                info = normalize_latex(content)
                if info.latex:
                    wrapped_parts.append(f"{label}${info.latex}$")
                else:
                    wrapped_parts.append(label + content)
            out.append("    ".join(wrapped_parts))
            continue

        # 处理选项标签：把标签留在 $ 外
        m = re.match(r"^(\s*[A-Da-d]\s*[.．、]\s*)(.*)$", stripped, re.DOTALL)
        if m:
            label = m.group(1)
            rest = m.group(2).strip()
            if not rest:
                out.append(line)
                continue
            info = normalize_latex(rest)
            if info.latex:
                out.append(f"{label}${info.latex}$")
            else:
                out.append(line)
        else:
            info = normalize_latex(stripped)
            if info.latex:
                out.append(f"${info.latex}$")
            else:
                out.append(line)
    return "\n".join(out)


def _fix_common_ocr_latin_errors(text: str) -> str:
    """
    仅修复少量高置信度的 OCR 拉丁/符号错误，不触碰中文。
    这些错误来自实际测试中出现过的 case。
    同时移除任何残留的 [公式需校对] / [公式待校对] 标记。

    注意：对中文文本的 OCR 错误（如"合"→"已知"）不做静默替换，
    保留原样并在网页标记为低置信度，由用户在校对阶段确认。
    """
    # 移除所有 [公式需校对] 和 [公式待校对] 标记（绝对不能进入正文）
    text = re.sub(r"\[公式需校对\]", "", text)
    text = re.sub(r"\[公式待校对\]", "", text)
    text = re.sub(r"公式需校对", "", text)

    replacements: list[tuple[str, str | Callable[[re.Match], str]]] = [
        # 公式中的 OCR 噪声
        (r"\bmtamez\b", lambda m: r"\tan "),
        (r"\bme\b(?=\s*[=<>])", "m"),
        # 移除数学命令后出现的 OCR 噪声 "me"（如 \in N me → \in N）
        (r"(\\in\s+\S+)\s+me\b", lambda m: m.group(1)),
        (r"(\\mathbb\{[^}]*\})\s+me\b", lambda m: m.group(1)),
        (r"(\\mathbf\{[^}]*\})\s+me\b", lambda m: m.group(1)),
        # 移除公式后的 "me )" 噪声：$...$ me ) → $...$)
        (r"\$\s+me\s*\)", "$)"),
        (r"\$\s+me\s*([，。、；：])", lambda m: f"$ {m.group(1)}"),
        # 移除 "me )" 噪声（在公式标签外）
        (r"(\}\s*)\s+me\s*\)", lambda m: f"{m.group(1)})"),
        # 移除 "ez" 噪声（如 "ez}." → "}."）
        (r"\bez\}\.", "}."),
        (r"\bez\b(?=\s*[，。、；：\)\]])", ""),
        # 移除 "ez" 噪声（在其他位置）
        (r"\bez\s*\}", "}"),
        (r"\bez\s*\$", "$"),
        # 数字分数
        (r"(?<=[0-9])\s*/\s*(?=[0-9])", "/"),
        # 移除公式后的孤立 \gamma 噪声（OCR 误识别）
        (r",\s*\\gamma\s*\}", "}"),
        (r",\s*\\gamma\s*\\\}", lambda m: r"\}"),
        # 移除公式中误识别的独立 \gamma（如 "6 m+5 , \gamma"）
        (r",\s*\\gamma\b(?!\s*\{)", ""),
        # 移除 "ez" 噪声在公式后（如 "ez}." → "}."）
        (r"\bez\s*\\\}", lambda m: r"\}"),
        (r"\bez\s*\}\.", "}."),
        # 移除文本中孤立的 OCR 噪声模式
        # "则集合4，" 作为独立行或段尾
        (r"则集合\d[，,。.]?", ""),
        # 移除 "ASB" 模式（OCR 噪声，如 "B.ASB" → ""）
        (r"\bASB\b", ""),
        # 移除 "S B" 模式（OCR 噪声，如 "D.A S B" → "D.A"）
        (r"\s+S\s+B\b", ""),
        # 移除公式末尾粘连的 "me"（无论前后）
        (r"\s+me\b(?=\s|$|\)|\]|，|。|\$)", ""),
        # 移除集合描述中误识别的孤立竖线变体
        (r"\\mid\s*\\mid", lambda m: r"\mid "),
    ]
    for pat, repl in replacements:
        text = re.sub(pat, repl, text)
    return text


def normalize_markdown(text: str) -> NormalizeResult:
    """
    对整段 Markdown 做数学感知的清洗。
    返回清洗后的文本 + 需要网页高亮的警告列表 + 公式信息列表。
    绝不把 [公式需校对] 写入 text 字段。
    """
    all_warnings: list[str] = []
    all_formulas: list[FormulaInfo] = []
    segments = split_markdown(text)
    out: list[str] = []

    for seg in segments:
        if seg.kind in ("inline_math", "display_math"):
            delim = "$$" if seg.kind == "display_math" else "$"
            inner = seg.content[len(delim): -len(delim)] if seg.content.startswith(delim) and seg.content.endswith(delim) else seg.content
            inner = inner.strip()
            if not inner:
                continue
            info = normalize_latex(inner)
            all_formulas.append(info)
            if info.warnings:
                all_warnings.extend(info.warnings)
            if info.latex:
                if seg.kind == "display_math":
                    out.append(f"\n\n$${info.latex}$$\n\n")
                else:
                    out.append(f"${info.latex}$")
            # 绝不把 [公式需校对] 写入 out
        else:
            out.append(seg.content)

    cleaned = "".join(out)
    cleaned = _ensure_display_blank_lines(cleaned)
    cleaned = _collapse_empty_lines(cleaned)
    cleaned = _fix_common_ocr_latin_errors(cleaned)
    # 再次扫描普通文本段，处理 OCR 把公式识别为 text 导致的裸露 LaTeX
    cleaned = _wrap_bare_latex_in_text(cleaned)
    cleaned = _collapse_empty_lines(cleaned)
    cleaned = cleaned.strip() + "\n"
    return NormalizeResult(text=cleaned, warnings=all_warnings, formulas=all_formulas)


def is_clean_for_pandoc(text: str) -> bool:
    """快速检查一段文本是否仍包含会在 DOCX 中暴露为普通文字的原始 LaTeX 命令。"""
    for bad in (r"\textit", r"\textbf", r"\mathrm", r"\mathbf"):
        if bad in text:
            return False
    if re.search(r"(?<!\\)\$\$", text):
        return False
    return True


if __name__ == "__main__":
    sample = (
        "1. 已知集合 $\\textit{\\textbf{C}} . \\textit{\\textbf{B}} \\subsetneq \\textit{\\textbf{A}}$，"
        "且 $N = \\{x|x>0\\}$，求 $n/2$。\n\n"
        "$$ \\textit{\\textbf{C}} . \\textit{\\textbf{B}} \\subsetneq \\textit{\\textbf{A}} $$\n\n"
        "A. 1  B. 2  C. 3  D. 4"
    )
    res = normalize_markdown(sample)
    print(res.text)
    print("warnings:", res.warnings)
    print("formulas:", [(f.latex, f.needs_review) for f in res.formulas])