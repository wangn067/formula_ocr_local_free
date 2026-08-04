# -*- coding: utf-8 -*-
"""
DOCX 后处理与预览生成工具。
"""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


def _ensure_ns(xml: str, prefix: str, uri: str) -> str:
    """在根元素上补全命名空间声明（如果不存在）。"""
    attr1 = 'xmlns:%s="' % prefix
    attr2 = "xmlns:%s='" % prefix
    if attr1 not in xml and attr2 not in xml:
        xml = xml.replace(">", ' xmlns:%s="%s">' % (prefix, uri), 1)
    return xml


def patch_docx_for_wps(docx_path: Path) -> None:
    """
    修复 Pandoc 生成 DOCX 在 WPS 中提示缺失字体的问题。

    主要修改：
    1. 在 word/settings.xml 中把默认数学字体指定为 Times New Roman（Windows/WPS 普遍自带），
       避免 WPS 因为找不到 Cambria Math 而弹窗。
    2. 在 word/styles.xml 的 docDefaults 中把正文字体显式设为 Times New Roman + 宋体。
    3. 确保 fontTable.xml 包含 Times New Roman 与 宋体。
    """
    tmp = docx_path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        names = set(zin.namelist())
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/settings.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "m", "http://schemas.openxmlformats.org/officeDocument/2006/math")
                if "<m:mathPr>" not in xml:
                    xml = xml.replace(
                        "</w:settings>",
                        "<m:mathPr><m:mathFont m:val=\"Times New Roman\" /></m:mathPr></w:settings>",
                    )
                else:
                    xml = re.sub(
                        r"<m:mathFont[^>]*/>",
                        '<m:mathFont m:val="Times New Roman" />',
                        xml,
                    )
                data = xml.encode("utf-8")

            elif item.filename == "word/styles.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
                xml = re.sub(
                    r"(<w:rPrDefault>\s*<w:rPr>)(\s*<w:rFonts[^>]*/>)?",
                    r'\1<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体" w:cs="Times New Roman" />',
                    xml,
                    count=1,
                )
                data = xml.encode("utf-8")

            elif item.filename == "word/fontTable.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
                needed = {
                    "Times New Roman": (
                        '<w:font w:name="Times New Roman"><w:panose1 w:val="02020603050405020304"/>'
                        '<w:charset w:val="00"/><w:family w:val="roman"/><w:pitch w:val="variable"/></w:font>'
                    ),
                    "宋体": (
                        '<w:font w:name="宋体"><w:altName w:val="SimSun"/>'
                        '<w:panose1 w:val="02010600030101010101"/><w:charset w:val="86"/>'
                        '<w:family w:val="auto"/><w:pitch w:val="variable"/></w:font>'
                    ),
                }
                for name, entry in needed.items():
                    if f'w:name="{name}"' not in xml:
                        xml = xml.replace("</w:fonts>", f"{entry}</w:fonts>", 1)
                data = xml.encode("utf-8")

            zout.writestr(item, data)

    shutil.move(str(tmp), str(docx_path))


def docx_contains_omml(docx_path: Path) -> bool:
    """检查 DOCX 的 document.xml 中是否包含 OMML 公式节点。"""
    with zipfile.ZipFile(docx_path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    return "<m:oMath" in xml or "<m:oMathPara" in xml


# LaTeX 残留检测关键词：这些命令如果出现在普通文本节点中，说明公式转换失败
# 注意：$ 单独检测需要更精确，避免误匹配
_LATEX_RESIDUE_PATTERNS = [
    "$$",
    r"\frac",
    r"\sqrt",
    r"\subset",
    r"\mathcal",
    r"\cal",
    r"\textit",
    r"\textbf",
    r"\begin{",
    r"\end{",
    r"\subseteq",
    r"\subsetneq",
    r"\supseteq",
    r"\supsetneq",
    r"\mathbb",
    r"\int",
    r"\sum",
    r"\prod",
    r"\left",
    r"\right",
    r"\alpha",
    r"\beta",
    r"\gamma",
    r"\delta",
    r"\theta",
    r"\lambda",
    r"\mu",
    r"\pi",
    r"\sigma",
    r"\phi",
    r"\omega",
    r"\infty",
    r"\pm",
    r"\times",
    r"\cdot",
    r"\neq",
    r"\leq",
    r"\geq",
    r"\in",
    r"\notin",
    r"\not\subseteq",
    r"\emptyset",
    r"\cup",
    r"\cap",
    "公式需校对",
    "[公式需校对]",
    r"\mathbf",
    r"\mathrm",
    r"\mathsf",
    r"\mathtt",
    r"\boxed",
    r"\sqcup",
    r"\square",
    r"\Box",
    r"\stackrel",
    r"\mathbin",
    r"\mathrel",
    r"\operatorname",
]


def validate_docx_text_nodes(docx_path: Path) -> tuple[bool, list[str]]:
    """
    严格检查 DOCX 的 document.xml 中 <w:t> 普通文字节点是否包含 LaTeX 残留。
    返回 (是否通过, 发现的问题列表)。
    注意：只检查 <w:t> 文本节点，不检查 m:oMath 内的内容。
    """
    with zipfile.ZipFile(docx_path) as z:
        doc_xml = z.read("word/document.xml").decode("utf-8", errors="ignore")

    # 提取所有 <w:t> 文本节点内容（排除数学公式内的文本）
    math_free = re.sub(r"<m:oMathPara>.*?</m:oMathPara>", "", doc_xml, flags=re.S)
    math_free = re.sub(r"<m:oMath>.*?</m:oMath>", "", math_free, flags=re.S)

    # 提取所有 <w:t ...>text</w:t> 或 <w:t>text</w:t>
    text_nodes = re.findall(r"<w:t[^>]*>([^<]+)</w:t>", math_free)

    issues: list[str] = []
    for node_text in text_nodes:
        node_text = node_text.strip()
        if not node_text:
            continue
        for pattern in _LATEX_RESIDUE_PATTERNS:
            if pattern in node_text:
                snippet = node_text[:80]
                issues.append(f"文本节点中发现 LaTeX 残留 '{pattern}'：{snippet}")
                break  # 每个节点只报告一次

        # 额外检查：单独的 $ 符号（可能来自未闭合的公式分隔符）
        # 只检查明显是公式分隔符的 $ 用法：$ 后跟 \ 或公式字符，或 $ 前有非空格字符
        if "$" in node_text and "$$" not in node_text:
            # 检查 $ 是否在公式分隔符的上下文中出现
            # 模式1: $ 后紧跟反斜杠（如 $\frac）
            # 模式2: 非空格字符后紧跟 $（如 ...$）
            if re.search(r"\$\\", node_text) or re.search(r"\S\$", node_text):
                issues.append(f"文本节点中发现疑似公式分隔符 '$'：{node_text[:80]}")
        # 检查 LaTeX 风格的 ^{...} 或 _{...}（上下标残留）
        if re.search(r"[\^_]\{[^}]*\}", node_text):
            issues.append(f"文本节点中发现 LaTeX 上下标残留：{node_text[:80]}")

    # 额外检查：整个 document.xml 中是否存在 [公式需校对]
    if "公式需校对" in doc_xml or "[公式需校对]" in doc_xml:
        if "公式需校对" in math_free or "[公式需校对]" in math_free:
            issues.append("文档正文中发现 [公式需校对] 标记，这是严重错误")

    passed = len(issues) == 0
    return passed, issues


def docx_contains_raw_latex(docx_path: Path, commands: Iterable[str] | None = None) -> bool:
    """
    检查 DOCX 正文中是否仍包含指定原始 LaTeX 命令。
    新版本使用 validate_docx_text_nodes 进行更严格的检查。
    """
    if commands is None:
        commands = (r"\frac", r"\textit", r"\textbf", r"\subseteq", r"\subsetneq", r"\mathcal")
    with zipfile.ZipFile(docx_path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    return any(cmd in xml for cmd in commands)


def docx_has_omml_for_all_formulas(docx_path: Path, formula_count: int) -> tuple[bool, str]:
    """
    检查 DOCX 中 OMML 公式节点数量是否与输入公式数量匹配。
    不能仅因为有 m:oMath 就判定全部成功。
    返回 (是否全部转换, 详情消息)。
    """
    with zipfile.ZipFile(docx_path) as z:
        doc_xml = z.read("word/document.xml").decode("utf-8", errors="ignore")

    omml_count = len(re.findall(r"<m:oMath\b", doc_xml))
    omml_para_count = len(re.findall(r"<m:oMathPara\b", doc_xml))

    if formula_count == 0:
        return True, "无公式需要转换"

    if omml_count == 0 and omml_para_count == 0:
        return False, f"未找到任何 OMML 公式节点（期望 {formula_count} 个公式）"

    total_omml = omml_count + omml_para_count
    if total_omml < formula_count:
        return False, f"OMML 公式节点数量不足（找到 {total_omml}，期望 {formula_count}）"

    return True, f"找到 {total_omml} 个 OMML 公式节点（期望 {formula_count}）"


def generate_html_preview(markdown_text: str, output_path: Path, resource_dirs: Iterable[Path] | None = None) -> None:
    """用 Pandoc 把 Markdown 转成 HTML（MathML），供网页预览。"""
    import pypandoc

    resource_paths = [str(output_path.parent.resolve())]
    if resource_dirs:
        for directory in resource_dirs:
            resolved = str(Path(directory).resolve())
            if resolved not in resource_paths:
                resource_paths.append(resolved)

    html = pypandoc.convert_text(
        markdown_text,
        to="html",
        format="markdown+tex_math_dollars+raw_tex+pipe_tables+fenced_divs",
        extra_args=[
            "--standalone",
            "--wrap=none",
            "--metadata=lang:zh-CN",
            "--mathml",
            f"--resource-path={';'.join(resource_paths)}",
        ],
    )
    output_path.write_text(html, encoding="utf-8")


def create_reference_docx(ref_path: Path) -> None:
    """
    创建 reference.docx，供 Pandoc --reference-doc 使用。

    规格：
    - 中文正文：宋体
    - 英文/数字：Times New Roman
    - 数学公式：Cambria Math（Pandoc 默认），但 settings.xml 会由 patch_docx_for_wps 改为 Times New Roman
    - 页面：A4
    - 默认字号：12 磅
    - 白色背景，无异常主题字体
    """
    import pypandoc

    if ref_path.exists():
        return
    ref_path.parent.mkdir(parents=True, exist_ok=True)

    sample = (
        "# Reference\n\n"
        "中文宋体，English Times New Roman，$x^2$ math。\n"
    )
    tmp = ref_path.with_suffix(".tmp.docx")
    pypandoc.convert_text(
        sample,
        to="docx",
        format="markdown+tex_math_dollars+raw_tex",
        outputfile=str(tmp),
        extra_args=["--standalone", "--wrap=none"],
    )

    tmp2 = ref_path.with_suffix(".tmp2.docx")
    with zipfile.ZipFile(tmp, "r") as zin, zipfile.ZipFile(tmp2, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
                xml = re.sub(
                    r"(<w:rPrDefault>\s*<w:rPr>)(\s*<w:rFonts[^>]*/>)?",
                    r'\1<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体" w:cs="Times New Roman" />',
                    xml,
                    count=1,
                )
                if "<w:sz " not in xml or "<w:szCs " not in xml:
                    xml = xml.replace(
                        "</w:rPrDefault>",
                        '<w:sz w:val="24"/><w:szCs w:val="24"/></w:rPrDefault>',
                        1,
                    )
                xml = re.sub(
                    r'(<w:style w:type="paragraph" w:default="1" w:styleId="Normal">.*?</w:style>)',
                    lambda m: re.sub(
                        r"<w:sz[^>]*/>",
                        '<w:sz w:val="24"/>',
                        re.sub(r"<w:szCs[^>]*/>", '<w:szCs w:val="24"/>', m.group(1), count=1),
                        count=1,
                    ),
                    xml,
                    count=1,
                    flags=re.S,
                )
                data = xml.encode("utf-8")

            elif item.filename == "word/document.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
                xml = re.sub(
                    r"<w:sectPr[^>]*>.*?</w:sectPr>",
                    '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:space="720"/></w:sectPr>',
                    xml,
                    count=1,
                    flags=re.S,
                )
                data = xml.encode("utf-8")

            elif item.filename == "word/settings.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "m", "http://schemas.openxmlformats.org/officeDocument/2006/math")
                if "<m:mathPr>" not in xml:
                    xml = xml.replace(
                        "</w:settings>",
                        '<m:mathPr><m:mathFont m:val="Times New Roman" /></m:mathPr></w:settings>',
                    )
                else:
                    xml = re.sub(
                        r"<m:mathFont[^>]*/>",
                        '<m:mathFont m:val="Times New Roman" />',
                        xml,
                    )
                data = xml.encode("utf-8")

            elif item.filename == "word/theme/theme1.xml":
                xml = data.decode("utf-8", errors="ignore")
                xml = _ensure_ns(xml, "a", "http://schemas.openxmlformats.org/drawingml/2006/main")
                xml = re.sub(
                    r'<a:latin[^>]*typeface="[^"]*"[^>]*/>',
                    '<a:latin typeface="Times New Roman"/>',
                    xml,
                )
                xml = re.sub(
                    r'<a:ea[^>]*typeface="[^"]*"[^>]*/>',
                    '<a:ea typeface="宋体"/>',
                    xml,
                )
                data = xml.encode("utf-8")

            zout.writestr(item, data)

    shutil.move(str(tmp2), str(ref_path))
    tmp.unlink(missing_ok=True)


def extract_document_xml(docx_path: Path, output_path: Path) -> None:
    """把 DOCX 中的 word/document.xml 解包到指定路径，方便人工检查。"""
    with zipfile.ZipFile(docx_path) as z:
        data = z.read("word/document.xml")
    output_path.write_bytes(data)


def write_conversion_log(
    output_path: Path,
    *,
    pandoc_input_format: str,
    docx_info: dict[str, Any],
    warnings: list[str],
    raw_md_path: Path | None = None,
    clean_md_path: Path | None = None,
    structured_md_path: Path | None = None,
    docx_path: Path | None = None,
    preview_path: Path | None = None,
) -> None:
    """记录转换链路的关键信息，用于验收和排错。"""
    import pypandoc

    lines = ["=== 公式 OCR DOCX 转换日志 ===", ""]
    lines.append(f"时间: {datetime.now().isoformat()}")
    lines.append(f"Pandoc 版本: {pypandoc.get_pandoc_version()}")
    lines.append(f"Pandoc 输入格式: {pandoc_input_format}")
    lines.append("")
    lines.append("中间文件:")
    for label, path in [
        ("原始 OCR Markdown", raw_md_path),
        ("清洗后 Markdown", clean_md_path),
        ("结构化 Markdown", structured_md_path),
        ("生成 DOCX", docx_path),
        ("HTML 预览", preview_path),
    ]:
        if path and path.exists():
            lines.append(f"  {label}: {path} ({path.stat().st_size} bytes)")
        else:
            lines.append(f"  {label}: {path or '未生成'}")
    lines.append("")
    lines.append("DOCX 质量检查:")
    lines.append(f"  文件大小: {docx_info.get('size', 'N/A')} bytes")
    lines.append(f"  包含 OMML: {docx_info.get('has_omml', 'N/A')}")
    lines.append(f"  含原始 LaTeX: {docx_info.get('has_raw_latex', 'N/A')}")
    text_validation = docx_info.get("text_validation", {})
    if text_validation:
        lines.append(f"  文本节点验证: {'通过' if text_validation.get('passed') else '失败'}")
        for issue in text_validation.get("issues", []):
            lines.append(f"    - {issue}")
    lines.append("")
    lines.append("警告:")
    if warnings:
        for w in warnings:
            lines.append(f"  - {w}")
    else:
        lines.append("  无")
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")