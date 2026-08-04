# -*- coding: utf-8 -*-
"""跳过 OCR，仅运行后处理与 DOCX 生成，用于快速验证当前代码修复效果。"""
import os, sys, json, re, zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEST_OUTPUT = BASE_DIR / "test_output"

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from app import _elements_to_markdown, _parse_questions_from_elements, _markdown_to_docx, _final_markdown_cleanup
import latex_normalizer
import question_parser
from docx_utils import (
    validate_docx_text_nodes, docx_contains_omml, docx_contains_raw_latex,
    extract_document_xml, generate_html_preview, write_conversion_log,
    create_reference_docx, docx_has_omml_for_all_formulas,
)

REFERENCE_DOCX = BASE_DIR / "reference.docx"

raw_ocr_path = TEST_OUTPUT / "raw_ocr.json"
raw = json.loads(raw_ocr_path.read_text(encoding="utf-8"))
elements = raw.get("elements", [])
print(f"加载 {len(elements)} 个元素")

raw_markdown = _elements_to_markdown(elements)
(TEST_OUTPUT / "raw_ocr.md").write_text(raw_markdown, encoding="utf-8")
print(f"raw_ocr.md: {len(raw_markdown)} chars")

normalized = latex_normalizer.normalize_markdown(raw_markdown)
clean_markdown = normalized.text
(TEST_OUTPUT / "cleaned.md").write_text(clean_markdown, encoding="utf-8")
print(f"cleaned.md: {len(clean_markdown)} chars")
for i, fi in enumerate(normalized.formulas):
    print(f"  公式[{i}]: latex='{fi.latex[:60]}' needs_review={fi.needs_review} warnings={fi.warnings}")

questions_dicts = _parse_questions_from_elements(elements)
print(f"解析到 {len(questions_dicts)} 道题")
questions = []
for qd in questions_dicts:
    q = question_parser.Question(
        number=qd["number"],
        stem_blocks=[question_parser.MathBlock(**b) for b in qd["stem_blocks"]],
        options=[question_parser.Option(**o) for o in qd["options"]],
        options_same_line=qd.get("options_same_line", False),
        warnings=qd.get("warnings", []),
        needs_review=qd.get("needs_review", False),
    )
    questions.append(q)
    opts_str = ", ".join(f"{o.label}. {o.content[:30]}" for o in q.options)
    stem_str = question_parser.stem_blocks_to_text(qd["stem_blocks"])[:80]
    print(f"  Q{q.number}: {stem_str} | 选项: {opts_str} | same_line={q.options_same_line}")

(TEST_OUTPUT / "structured_questions.json").write_text(
    json.dumps([q.to_dict() for q in questions], ensure_ascii=False, indent=2),
    encoding="utf-8",
)

structured_markdown = question_parser.questions_to_markdown(questions)
structured_markdown = _final_markdown_cleanup(structured_markdown)
structured_md_path = TEST_OUTPUT / "structured.md"
structured_md_path.write_text(structured_markdown, encoding="utf-8")
print(f"structured.md: {len(structured_markdown)} chars")
print("--- structured.md 前 600 字符 ---")
print(structured_markdown[:600])

create_reference_docx(REFERENCE_DOCX)
docx_path = TEST_OUTPUT / "result.docx"
docx_info = _markdown_to_docx(
    structured_md_path, docx_path, [TEST_OUTPUT],
    reference_docx=REFERENCE_DOCX,
    formulas=normalized.formulas,
)
print(f"\nDOCX: {docx_path} ({docx_path.stat().st_size} bytes)")
print(f"包含 OMML: {docx_info.get('has_omml')}")
print(f"含原始 LaTeX: {docx_info.get('has_raw_latex')}")
print(f"needs_review: {docx_info.get('needs_review')}")
print(f"sanitize_warnings: {docx_info.get('sanitize_warnings')}")
text_val = docx_info.get('text_validation', {})
print(f"文本节点验证: {'通过' if text_val.get('passed') else '失败'}")
for issue in text_val.get("issues", []):
    print(f"  - {issue}")
omml_cov = docx_info.get("omml_coverage", {})
print(f"OMML 覆盖: {omml_cov.get('message')}")

extract_document_xml(docx_path, TEST_OUTPUT / "document.xml")
xml_content = (TEST_OUTPUT / "document.xml").read_text(encoding="utf-8", errors="ignore")
math_free = re.sub(r"<m:oMathPara>.*?</m:oMathPara>", "", xml_content, flags=re.S)
math_free = re.sub(r"<m:oMath>.*?</m:oMath>", "", math_free, flags=re.S)
latex_checks = ["$$", "\\frac", "\\sqrt", "\\subset", "\\mathcal", "\\cal",
                "\\textit", "\\textbf", "\\begin{", "\\end{", "\\mathrm",
                "\\mathbf", "\\mathsf", "\\mathtt", "\\subseteq", "\\subsetneq",
                "公式需校对", "[公式需校对]"]
issues = [bad for bad in latex_checks if bad in math_free]
print(f"\nLaTeX 残留检查: {issues if issues else 'OK'}")

preview_path = TEST_OUTPUT / "preview.html"
generate_html_preview(structured_markdown, preview_path, [TEST_OUTPUT])

log_path = TEST_OUTPUT / "conversion_log.txt"
all_warnings = list(normalized.warnings)
for q in questions:
    all_warnings.extend(q.warnings)
write_conversion_log(
    log_path,
    pandoc_input_format=docx_info.get("pandoc_input_format", "unknown"),
    docx_info=docx_info,
    warnings=all_warnings,
    raw_md_path=TEST_OUTPUT / "raw_ocr.md",
    clean_md_path=TEST_OUTPUT / "cleaned.md",
    structured_md_path=structured_md_path,
    docx_path=docx_path,
    preview_path=preview_path,
)
print("\n完成。")
