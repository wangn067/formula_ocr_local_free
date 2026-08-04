# -*- coding: utf-8 -*-
"""
真实图片全链路测试脚本。
使用 test_assets/math_test.png 进行完整测试。
"""
import os, sys, json, shutil, time, re, zipfile
from pathlib import Path
from datetime import datetime
from PIL import Image

# 确保 torch 加载兼容
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# PaddleOCR / PaddlePaddle oneDNN 兼容性修复
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent
TEST_ASSETS = BASE_DIR / "test_assets"
TEST_OUTPUT = BASE_DIR / "test_output"
TEST_OUTPUT.mkdir(exist_ok=True)

# 导入项目模块
from app import (
    _get_p2t_engine, _extract_elements_from_p2t_doc,
    _elements_to_markdown, _parse_questions_from_elements,
    _markdown_to_docx, preprocess_image, _combine_uploads,
)
import latex_normalizer
import question_parser
from hybrid_ocr import hybrid_ocr_with_preprocessing
from docx_utils import (
    validate_docx_text_nodes, docx_contains_omml,
    extract_document_xml, generate_html_preview, write_conversion_log,
    patch_docx_for_wps, create_reference_docx, docx_has_omml_for_all_formulas,
)

REFERENCE_DOCX = BASE_DIR / "reference.docx"

def main():
    print("=" * 70)
    print("真实图片全链路验收测试")
    print("=" * 70)

    # 1. 加载图片（优先使用 13-14 题截图，回退到 math_test.png）
    image_path = TEST_ASSETS / "math_13_14.jpg"
    if not image_path.exists():
        image_path = TEST_ASSETS / "math_test.png"
    if not image_path.exists():
        print(f"ERROR: 测试图片不存在: {image_path}")
        return

    img = Image.open(image_path)
    print(f"原始图片: {img.size}, {img.mode}")

    # 保存输入图片
    shutil.copy2(str(image_path), str(TEST_OUTPUT / "input.png"))

    # 2. 图片预处理
    print("\n[1] 图片预处理...")
    processed = preprocess_image(img)
    print(f"预处理后: {processed.size}, {processed.mode}")

    # 3. 转换为 PDF（Pix2Text 需要 PDF 输入）
    print("\n[2] 转换为 PDF...")
    pdf_path = TEST_OUTPUT / "input.pdf"
    processed.save(pdf_path, format="PDF", resolution=200.0)
    print(f"PDF: {pdf_path}")

    # 4. 混合 OCR（PaddleOCR + Pix2Text）
    raw_ocr_path = TEST_OUTPUT / "raw_ocr.json"
    if os.getenv("FORMULA_OCR_SKIP_OCR") == "1" and raw_ocr_path.exists():
        print("\n[3] 跳过 OCR，直接加载已保存的 raw_ocr.json...")
        saved = json.loads(raw_ocr_path.read_text(encoding="utf-8"))
        elements = saved.get("elements", [])
        print(f"加载到 {len(elements)} 个元素")
    else:
        print("\n[3] 混合 OCR 识别（PaddleOCR 中文 + Pix2Text 公式）...")
        try:
            elements = hybrid_ocr_with_preprocessing(img)
            print(f"混合 OCR 识别到 {len(elements)} 个元素")
        except Exception as e:
            print(f"混合 OCR 异常: {e}，回退到 Pix2Text...")
            elements = []
        if not elements:
            # 混合 OCR 无结果或异常，回退到纯 Pix2Text recognize
            print("混合 OCR 无结果，回退到 Pix2Text recognize...")
            try:
                engine = _get_p2t_engine()
                result_str = engine.recognize(img)
                if result_str and isinstance(result_str, str):
                    # 将字符串解析为元素列表
                    import re as _re
                    elements = []
                    for line in result_str.split("\n"):
                        line = line.strip()
                        if not line:
                            continue
                        formulas = list(_re.finditer(r"\$\$.*?\$\$|\$[^$\n]+?\$", line))
                        if formulas:
                            last_end = 0
                            for m in formulas:
                                prefix = line[last_end:m.start()].strip()
                                if prefix:
                                    elements.append({"type": "text", "text": prefix, "box": [0, 0, 0, 0], "score": 0.5, "source": "pix2text"})
                                raw = m.group(0)
                                etype = "display_formula" if raw.startswith("$$") else "inline_formula"
                                elements.append({"type": etype, "text": raw, "box": [0, 0, 0, 0], "score": 0.5, "source": "pix2text"})
                                last_end = m.end()
                            suffix = line[last_end:].strip()
                            if suffix:
                                elements.append({"type": "text", "text": suffix, "box": [0, 0, 0, 0], "score": 0.5, "source": "pix2text"})
                        else:
                            elements.append({"type": "text", "text": line, "box": [0, 0, 0, 0], "score": 0.5, "source": "pix2text"})
                    print(f"Pix2Text recognize 回退识别到 {len(elements)} 个元素")
                else:
                    print("Pix2Text recognize 回退也返回空结果")
            except Exception as e2:
                print(f"Pix2Text recognize 回退也失败: {e2}")

    # 打印每个元素的关键信息
    for i, elem in enumerate(elements):
        text = (elem.get("text") or "").strip()[:60]
        box = elem.get("box", [0, 0, 0, 0])
        etype = elem.get("type", "?")
        score = elem.get("score", 0)
        print(f"  [{i}] {etype} score={score:.2f} box={box} text='{text}'")

    # 只有在真正运行了 OCR 时才覆盖 raw_ocr.json
    if os.getenv("FORMULA_OCR_SKIP_OCR") != "1":
        raw_ocr_path.write_text(
            json.dumps({"page_count": 1, "elements": elements, "pages": []}, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    # 5. 生成原始 Markdown
    print("\n[4] 生成原始 Markdown...")
    raw_markdown = _elements_to_markdown(elements)
    raw_md_path = TEST_OUTPUT / "raw_ocr.md"
    raw_md_path.write_text(raw_markdown, encoding="utf-8")
    print(f"原始 Markdown ({len(raw_markdown)} chars):")
    print(raw_markdown[:400])

    # 6. LaTeX 清洗
    print("\n[5] LaTeX 清洗...")
    normalized = latex_normalizer.normalize_markdown(raw_markdown)
    clean_markdown = normalized.text
    clean_md_path = TEST_OUTPUT / "cleaned.md"
    clean_md_path.write_text(clean_markdown, encoding="utf-8")
    print(f"清洗后 Markdown ({len(clean_markdown)} chars):")
    print(clean_markdown[:400])

    # 打印每个公式信息
    for i, fi in enumerate(normalized.formulas):
        print(f"  公式[{i}]: latex='{fi.latex[:60]}' needs_review={fi.needs_review} warnings={fi.warnings}")

    # 7. 基于坐标的题目解析
    print("\n[6] 基于坐标解析题目结构...")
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

    structured_json_path = TEST_OUTPUT / "structured_questions.json"
    structured_json_path.write_text(
        json.dumps([q.to_dict() for q in questions], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 8. 生成结构化 Markdown
    print("\n[7] 生成结构化 Markdown...")
    structured_markdown = question_parser.questions_to_markdown(questions)
    # 最终清洗：确保公式格式正确
    from app import _final_markdown_cleanup
    structured_markdown = _final_markdown_cleanup(structured_markdown)
    structured_md_path = TEST_OUTPUT / "structured.md"
    structured_md_path.write_text(structured_markdown, encoding="utf-8")
    print(f"结构化 Markdown ({len(structured_markdown)} chars):")
    print(structured_markdown[:500])

    # 9. 生成 DOCX
    print("\n[8] 生成 DOCX...")
    create_reference_docx(REFERENCE_DOCX)
    docx_path = TEST_OUTPUT / "result.docx"
    resource_dirs = [TEST_OUTPUT]

    docx_info = _markdown_to_docx(
        structured_md_path, docx_path, resource_dirs,
        reference_docx=REFERENCE_DOCX,
        formulas=normalized.formulas,
    )
    print(f"DOCX: {docx_path} ({docx_path.stat().st_size} bytes)")

    # 10. 严格验收
    print("\n[9] DOCX 严格验收...")
    print(f"  包含 OMML: {docx_info.get('has_omml')}")
    print(f"  含原始 LaTeX: {docx_info.get('has_raw_latex')}")
    text_val = docx_info.get("text_validation", {})
    print(f"  文本节点验证: {'通过' if text_val.get('passed') else '失败'}")
    for issue in text_val.get("issues", []):
        print(f"    - {issue}")
    omml_cov = docx_info.get("omml_coverage", {})
    if omml_cov:
        print(f"  OMML 覆盖: {omml_cov.get('message')}")

    text_passed, text_issues = validate_docx_text_nodes(docx_path)
    print(f"  独立文本节点验证: {'通过' if text_passed else '失败'}")
    for issue in text_issues:
        print(f"    - {issue}")

    # 解包 document.xml
    xml_path = TEST_OUTPUT / "document.xml"
    extract_document_xml(docx_path, xml_path)

    # 检查 document.xml 是否有 LaTeX 残留
    xml_content = xml_path.read_text(encoding="utf-8", errors="ignore")

    # 移除 OMML 区域，只检查普通文本
    math_free = xml_content
    math_free = re.sub(r"<m:oMathPara>.*?</m:oMathPara>", "", math_free, flags=re.S)
    math_free = re.sub(r"<m:oMath>.*?</m:oMath>", "", math_free, flags=re.S)

    latex_checks = [
        "$$", "\\frac", "\\sqrt", "\\subset", "\\mathcal", "\\cal",
        "\\textit", "\\textbf", "\\begin{", "\\end{", "\\mathrm",
        "\\mathbf", "\\mathsf", "\\mathtt", "\\subseteq", "\\subsetneq",
        "公式需校对", "[公式需校对]",
    ]
    print("\n[10] document.xml LaTeX 残留检查:")
    latex_issues = []
    for bad in latex_checks:
        if bad in math_free:
            latex_issues.append(bad)
            print(f"  *** 错误: 发现 '{bad}' (在 OMML 之外)!")

    if not latex_issues:
        print("  OK: 无 LaTeX 残留")

    # 检查 word/media/ 中是否有原始图片
    print("\n[11] 检查 word/media/ 中的图片...")
    with zipfile.ZipFile(docx_path) as z:
        media_files = [n for n in z.namelist() if n.startswith("word/media/")]
        print(f"  media 文件: {media_files}")

    # 11. 生成 HTML 预览
    print("\n[12] 生成 HTML 预览...")
    preview_path = TEST_OUTPUT / "preview.html"
    generate_html_preview(structured_markdown, preview_path, resource_dirs)

    # 12. 写入转换日志
    print("\n[13] 写入转换日志...")
    log_path = TEST_OUTPUT / "conversion_log.txt"
    all_warnings = list(normalized.warnings)
    for q in questions:
        all_warnings.extend(q.warnings)
    write_conversion_log(
        log_path,
        pandoc_input_format=docx_info.get("pandoc_input_format", "unknown"),
        docx_info=docx_info,
        warnings=all_warnings,
        raw_md_path=raw_md_path,
        clean_md_path=clean_md_path,
        structured_md_path=structured_md_path,
        docx_path=docx_path,
        preview_path=preview_path,
    )

    # 13. 验收总结
    print("\n" + "=" * 70)
    print("验收总结")
    print("=" * 70)

    checks = []

    # 检查 1: 题号存在
    qnums = [q.number for q in questions]
    checks.append(("题号存在", len(qnums) > 0 and all(n > 0 for n in qnums),
                   f"识别到题号: {qnums}"))

    # 检查 2: [公式需校对] 不在任何输出中
    has_marker = any(
        "公式需校对" in f.read_text(encoding="utf-8", errors="ignore")
        for f in [clean_md_path, structured_md_path, structured_json_path]
        if f.exists()
    )
    checks.append(("无 [公式需校对] 标记", not has_marker))

    # 检查 3: 无 me 残留
    has_me = False
    for f in [clean_md_path, structured_md_path]:
        if f.exists():
            text = f.read_text(encoding="utf-8", errors="ignore")
            # 检查中文文本中是否有孤立的 "me" 单词
            if re.search(r"(?<=[，。\s])me(?=[，。\s$])", text):
                has_me = True
                break
    checks.append(("无 'me' 乱码", not has_me))

    # 检查 4: 无 $$ 在 document.xml 的 OMML 之外
    has_dollar = "$$" in math_free
    checks.append(("document.xml 中无 $$ 残留", not has_dollar))

    # 检查 5: LaTeX 命令
    has_latex = bool(latex_issues)
    checks.append(("document.xml 中无 LaTeX 命令", not has_latex,
                   f"发现: {latex_issues}" if latex_issues else ""))

    # 检查 6: 选项
    options_ok = all(len(q.options) >= 2 for q in questions)
    all_four_opts = all(set(o.label for o in q.options) == {"A", "B", "C", "D"} for q in questions if q.options)
    checks.append(("选项完整 (A/B/C/D)", all_four_opts))

    # 检查 7: OMML
    has_omml = docx_info.get("has_omml", False)
    checks.append(("包含 OMML 公式", has_omml))

    # 检查 8: 清洗后文本无残余字体命令
    has_font_cmds = any(
        cmd in clean_markdown
        for cmd in ["\\mathrm", "\\mathbf", "\\mathsf", "\\mathtt", "\\textit", "\\textbf"]
    )
    checks.append(("清洗后文本无残余字体命令", not has_font_cmds))

    # 检查 9: 题目间无大量空行
    blank_lines = re.findall(r"\n{3,}", structured_markdown)
    checks.append(("题目间无大量空行", len(blank_lines) == 0,
                   f"发现 {len(blank_lines)} 处连续空行" if blank_lines else ""))

    # 检查 10: 选项同行
    same_line_ok = all(q.options_same_line for q in questions if len(q.options) == 4)
    checks.append(("四选项同一行", same_line_ok))

    # 检查 11: 无 \square / \Box 在 document.xml 的 OMML 之外
    has_square_outside = "\\square" in math_free or "\\Box" in math_free
    checks.append(("document.xml 中无 \\square / \\Box 残留", not has_square_outside))

    # 检查 12: word/media/ 无原始输入图片
    has_media_files = len(media_files) > 0
    checks.append(("word/media/ 无原始图片", not has_media_files,
                   f"发现: {media_files}" if has_media_files else ""))

    # 检查 13: OMML 覆盖
    # 如果 docx_info 中根本没有 omml_coverage（说明公式数量为 0 或未统计），
    # 默认视为未通过，而不是默认通过。
    omml_cov = docx_info.get("omml_coverage", {})
    omml_cov_ok = omml_cov.get("ok", False)
    omml_cov_msg = omml_cov.get("message", "未获取到 OMML 覆盖率信息")
    checks.append(("OMML 公式覆盖完整", omml_cov_ok, omml_cov_msg))

    # 检查 14: 正式 DOCX 不允许存在未校对/残留 LaTeX 内容
    has_review_items = docx_info.get("needs_review", False) or docx_info.get("has_raw_latex", False)
    checks.append(("正式 DOCX 无未校对内容", not has_review_items,
                   f"needs_review={docx_info.get('needs_review')}, has_raw_latex={docx_info.get('has_raw_latex')}"))

    # 检查 15: 题目内容质量（是否有题目被标记为需校对）
    review_questions = [q.number for q in questions if q.needs_review]
    checks.append(("题目内容质量可确认", len(review_questions) == 0,
                   f"需校对题号: {review_questions}" if review_questions else ""))

    passed = 0
    failed = 0
    partial = 0
    unverified = 0
    categories: dict[str, list[str]] = {"已通过": [], "部分通过": [], "未验证": [], "已知限制": []}

    # 结构性/可验证项
    structural_checks = {
        "题号存在": "已通过",
        "无 [公式需校对] 标记": "已通过",
        "无 'me' 乱码": "已通过",
        "document.xml 中无 $$ 残留": "已通过",
        "document.xml 中无 LaTeX 命令": "已通过",
        "选项完整 (A/B/C/D)": "已通过",
        "包含 OMML 公式": "已通过",
        "清洗后文本无残余字体命令": "已通过",
        "题目间无大量空行": "已通过",
        "四选项同一行": "已通过",
        "document.xml 中无 \\square / \\Box 残留": "已通过",
        "word/media/ 无原始图片": "已通过",
    }

    for name, ok, *extra in checks:
        detail = extra[0] if extra else ""
        if ok:
            print(f"  [通过] {name} {detail}")
            passed += 1
        else:
            print(f"  [失败] {name} {detail}")
            failed += 1

        # 分级归类
        if name == "OMML 公式覆盖完整":
            cat = "部分通过" if omml_cov_ok else "未验证"
        elif name == "正式 DOCX 无未校对内容":
            cat = "已通过" if ok else "未验证"
        elif name == "题目内容质量可确认":
            cat = "已通过" if ok else "未验证"
        elif name in structural_checks:
            cat = "已通过" if ok else "未验证"
        else:
            cat = "已通过" if ok else "已知限制"
        categories[cat].append(f"{name} {'OK' if ok else 'FAIL'} {detail}".strip())

    # 已知限制：当前 OCR 模型对复杂集合描述/分式的识别准确率
    categories["已知限制"].append(
        "Pix2Text/RapidOCR 对截图中的复杂集合描述、分式、下标/上标仍可能误识别，"
        "需在校对页面人工确认后才能生成正式 DOCX"
    )

    print(f"\n共 {passed} 项通过, {failed} 项失败")

    print("\n分级验收结论:")
    for cat, items in categories.items():
        print(f"\n[{cat}] ({len(items)} 项)")
        for item in items:
            print(f"  - {item}")

    print("\n输出文件:")
    for f in sorted(TEST_OUTPUT.iterdir()):
        if f.is_file():
            print(f"  {f.name} ({f.stat().st_size} bytes)")

    print("\n版本信息:")
    import pypandoc
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  Pandoc: {pypandoc.get_pandoc_version()}")
    try:
        import pix2text
        print(f"  Pix2Text: {pix2text.__version__}")
    except:
        pass
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
    except:
        pass

    return passed, failed, categories


if __name__ == "__main__":
    main()