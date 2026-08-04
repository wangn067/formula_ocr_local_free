# -*- coding: utf-8 -*-
"""
混合 OCR 模块：Pix2Text 版面检测 + 公式识别。

策略：
1. 使用 Pix2Text recognize_page 做版面检测，获取每个区域的坐标和类型
2. 对于 TEXT 类型区域，提取文本和公式（按坐标分离）
3. 对于 FIGURE 类型区域，直接忽略
4. 可选：尝试 PaddleOCR 增强中文识别（如果可用）
"""
from __future__ import annotations

import os

# PaddleOCR / PaddlePaddle oneDNN 兼容性修复
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import threading
from typing import Any

import numpy as np
from PIL import Image

# Pix2Text 引擎缓存
_p2t_engine: Any = None
_p2t_lock = threading.Lock()

# 中文 OCR 引擎缓存（RapidOCR）
_chinese_ocr: Any = None
_chinese_ocr_lock = threading.Lock()
_chinese_ocr_available: bool | None = None  # None = 未检测


def _get_p2t():
    global _p2t_engine
    if _p2t_engine is not None:
        return _p2t_engine
    with _p2t_lock:
        if _p2t_engine is not None:
            return _p2t_engine
        from pix2text import Pix2Text
        _p2t_engine = Pix2Text.from_config(
            total_configs={
                "layout": {},
                "text_formula": {
                    "languages": ["en", "ch_sim"],
                    "mfd": {},
                    "formula": {},
                    "text": {},
                },
            },
            enable_formula=True,
            enable_table=True,
            device="cpu",
        )
        return _p2t_engine


def _is_chinese_ocr_available() -> bool:
    """检测 RapidOCR 是否可用。"""
    global _chinese_ocr_available
    if _chinese_ocr_available is not None:
        return _chinese_ocr_available
    try:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_temp = RapidOCR()
        # 做一个简单测试
        test_img = Image.new("RGB", (100, 30), color="white")
        _ocr_temp(np.array(test_img))
        _chinese_ocr_available = True
    except Exception:
        _chinese_ocr_available = False
    return _chinese_ocr_available


def _get_chinese_ocr():
    """惰性加载 RapidOCR 引擎。如果不可用，返回 None。"""
    global _chinese_ocr
    if not _is_chinese_ocr_available():
        return None
    if _chinese_ocr is not None:
        return _chinese_ocr
    with _chinese_ocr_lock:
        if _chinese_ocr is not None:
            return _chinese_ocr
        try:
            from rapidocr_onnxruntime import RapidOCR
            _chinese_ocr = RapidOCR()
        except Exception:
            _chinese_ocr_available = False
            return None
        return _chinese_ocr


def _normalize_box(box: Any) -> list[int]:
    """标准化 box 为 [x0, y0, x1, y1] 格式。"""
    if box is None:
        return [0, 0, 0, 0]
    if isinstance(box, (list, tuple)):
        if len(box) == 4:
            if isinstance(box[0], (list, tuple)):
                return [int(box[0][0]), int(box[0][1]), int(box[2][0]), int(box[2][1])]
            return [int(v) for v in box]
    return [0, 0, 0, 0]


def _crop_region(image: Image.Image, box: list[int]) -> Image.Image | None:
    """从图片中裁剪指定区域。"""
    if len(box) < 4:
        return None
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    w, h = image.size
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w, x1)
    y1 = min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return image.crop((x0, y0, x1, y1))


def _local_to_global_bbox(local_bbox: list[list[float]], region_box: list[int]) -> list[int]:
    """将局部坐标（四点）转换为全局坐标（x0,y0,x1,y1）。"""
    if not local_bbox:
        return [0, 0, 0, 0]
    xs = [p[0] for p in local_bbox]
    ys = [p[1] for p in local_bbox]
    rx0, ry0 = region_box[0], region_box[1]
    return [
        int(rx0 + min(xs)),
        int(ry0 + min(ys)),
        int(rx0 + max(xs)),
        int(ry0 + max(ys)),
    ]


def _extract_formulas_from_text(text: str, region_box: list[int]) -> list[dict[str, Any]]:
    """从 Pix2Text 的文本中提取公式元素，赋予区域坐标。"""
    formulas: list[dict[str, Any]] = []
    if not text:
        return formulas

    for m in re.finditer(r"\$\$.*?\$\$|\$[^$\n]+?\$", text, re.S):
        raw = m.group(0)
        if raw.startswith("$$"):
            etype = "display_formula"
        else:
            etype = "inline_formula"
        formulas.append({
            "type": etype,
            "text": raw,
            "box": list(region_box),
            "score": 0.5,
            "source": "pix2text",
        })

    return formulas


def _extract_pure_text(text: str) -> str:
    """从 Pix2Text 文本中提取纯文本（去除公式）。"""
    pure = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    pure = re.sub(r"\$[^$\n]+?\$", "", pure)
    return pure.strip()


def _clean_garbled_chinese(text: str) -> str:
    """清理明显乱码的中文文本，保留可辨认的部分。"""
    if not text:
        return text
    # 移除纯乱码行（全是非中英文的字符）
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append(line)
            continue
        # 计算可读字符比例
        readable = len(re.findall(r"[\u4e00-\u9fff\u3000-\u303fa-zA-Z0-9\s\.\,\;\:\!\?\(\)\[\]\{\}\+\-\*\/\=\>\<\%\$\#\@\&\^\_\~\|\"'\u2018\u2019\u201c\u201d\u3001\u3002\uff0c\uff0e\uff1b\uff1a\uff01\uff1f\uff08\uff09]", stripped))
        total = len(stripped)
        if total > 0 and readable / total > 0.3:
            cleaned.append(line)
        # 如果不可读比例太高，跳过该行
    return "\n".join(cleaned)


def _clean_garbled_suffix(text: str) -> str:
    """清理中文文本中 OCR 产生的乱码后缀。
    如 "合 $...$ ，贝 $...$ 之间的关系是(则集合4，" → 清理尾部乱码。"""
    if not text:
        return text
    # 移除独立行中只有乱码中文的行
    # 模式：少量中文字符+数字+标点，但无实际语义
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append(line)
            continue
        # 如果整行是纯中文且超过一半字符是乱码特征（如"则集合4，"），跳过
        chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", stripped))
        total_chars = len(stripped.replace(" ", ""))
        if total_chars > 0 and chinese_chars / total_chars > 0.5:
            # 检查是否包含常见乱码模式
            if re.search(r"则集合\d|集合\d|指集|贝\s|合\s", stripped):
                if chinese_chars < 8:  # 短中文乱码行，跳过
                    continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _looks_like_latex_text(text: str) -> bool:
    """判断一段文本是否像未包裹的 LaTeX 公式（而不是普通中文）。"""
    if not text:
        return False
    # 包含中文的通常不是纯公式
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    if chinese > 3:
        return False
    # 必须包含常见数学命令或符号
    latex_cmds = (
        r"\\boldsymbol", r"\\mathbf", r"\\mathit", r"\\mathrm",
        r"\\mathcal", r"\\mathbb", r"\\textbf", r"\\textit",
        r"\\subseteq", r"\\subsetneq", r"\\supseteq", r"\\supsetneq",
        r"\\in\b", r"\\notin", r"\\frac", r"\\sqrt", r"\\left",
        r"\\right", r"\\mid", r"\\cdot", r"\\times", r"\\equiv",
        r"\\neq", r"\\leq", r"\\geq", r"\\cup", r"\\cap",
    )
    if not any(re.search(cmd, text) for cmd in latex_cmds):
        return False
    return True


def _normalize_bare_latex_line(text: str) -> str:
    """把一行未包裹的 LaTeX 清洗并加上 $...$（保留选项标签在 $ 外）。"""
    import latex_normalizer
    text = text.strip()
    m = re.match(r"^(\s*[A-Da-d]\s*[.．、]\s*)(.*)$", text, re.DOTALL)
    if m:
        label = m.group(1)
        rest = m.group(2).strip()
        if not rest:
            return text
        info = latex_normalizer.normalize_latex(rest)
        if info.latex:
            return f"{label}${info.latex}$"
        return text
    info = latex_normalizer.normalize_latex(text)
    if info.latex:
        return f"${info.latex}$"
    return text


def _parse_p2t_text_to_elements(text: str, region_box: list[int]) -> list[dict[str, Any]]:
    """
    将 Pix2Text 识别的一个 TEXT 区域文本解析为混合元素列表。
    处理逻辑：
    1. 先按行分割
    2. 每行中提取公式和纯文本
    3. 为每行分配区域坐标（同一区域内的多行按顺序均分高度）
    4. 清理明显乱码
    5. 对 OCR 识别为 text 但实际是 LaTeX 公式的行，进行清洗和包裹
    """
    elements: list[dict[str, Any]] = []
    if not text:
        return elements

    x0, y0, x1, y1 = region_box if len(region_box) >= 4 else [0, 0, 0, 0]
    region_h = max(y1 - y0, 1)

    lines = text.split("\n")
    non_empty = [(idx, line.strip()) for idx, line in enumerate(lines) if line.strip()]
    total_lines = len(non_empty)
    line_height = region_h / max(total_lines, 1)

    for line_pos, (orig_idx, stripped) in enumerate(non_empty):
        # 为当前行分配一个子区域，保留原始阅读顺序
        ly0 = int(y0 + line_pos * line_height)
        ly1 = int(y0 + (line_pos + 1) * line_height)
        line_box = [x0, ly0, x1, ly1]

        # 整行是 display math（且不只是孤立 $$）
        if stripped.startswith("$$") and stripped.endswith("$$"):
            inner = stripped[2:-2].strip()
            if inner:
                elements.append({
                    "type": "display_formula",
                    "text": stripped,
                    "box": list(line_box),
                    "score": 0.5,
                    "source": "pix2text",
                })
            continue

        # 如果整行是未包裹的 LaTeX 公式（如选项行），清洗并包裹
        if _looks_like_latex_text(stripped):
            wrapped = _normalize_bare_latex_line(stripped)
            etype = "inline_formula" if wrapped.startswith("$") else "text"
            elements.append({
                "type": etype,
                "text": wrapped,
                "box": list(line_box),
                "score": 0.5,
                "source": "pix2text",
            })
            continue

        # 混合行：提取公式和文本
        formulas = list(re.finditer(r"\$\$.*?\$\$|\$[^$\n]+?\$", stripped))
        if not formulas:
            # 纯文本行
            cleaned = _clean_garbled_chinese(stripped)
            if cleaned:
                elements.append({
                    "type": "text",
                    "text": cleaned,
                    "box": list(line_box),
                    "score": 0.5,
                    "source": "pix2text",
                })
            continue

        last_end = 0
        for m in formulas:
            # 公式前的纯文本
            prefix = stripped[last_end:m.start()].strip()
            if prefix:
                cleaned = _clean_garbled_chinese(_clean_garbled_suffix(prefix))
                if cleaned:
                    elements.append({
                        "type": "text",
                        "text": cleaned,
                        "box": list(line_box),
                        "score": 0.5,
                        "source": "pix2text",
                    })

            raw = m.group(0)
            if raw.startswith("$$"):
                etype = "display_formula"
            else:
                etype = "inline_formula"
            elements.append({
                "type": etype,
                "text": raw,
                "box": list(line_box),
                "score": 0.5,
                "source": "pix2text",
            })
            last_end = m.end()

        # 公式后的纯文本
        suffix = stripped[last_end:].strip()
        if suffix:
            cleaned = _clean_garbled_chinese(_clean_garbled_suffix(suffix))
            if cleaned:
                elements.append({
                    "type": "text",
                    "text": cleaned,
                    "box": list(line_box),
                    "score": 0.5,
                    "source": "pix2text",
                })

    return elements


def _try_chinese_ocr_on_region(
    image: Image.Image, region_box: list[int]
) -> list[dict[str, Any]]:
    """尝试使用 RapidOCR 识别区域内的中文文本。"""
    ocr = _get_chinese_ocr()
    if ocr is None:
        return []

    cropped = _crop_region(image, region_box)
    if cropped is None:
        return []

    try:
        result, _ = ocr(np.array(cropped))
        if not result:
            return []

        elements: list[dict[str, Any]] = []
        for line_info in result:
            bbox = line_info[0]
            text = line_info[1]
            conf = line_info[2]
            global_box = _local_to_global_bbox(bbox, region_box)
            elements.append({
                "type": "text",
                "text": text,
                "box": global_box,
                "score": float(conf),
                "source": "rapidocr",
            })
        return elements
    except Exception:
        return []


def hybrid_ocr(image: Image.Image) -> list[dict[str, Any]]:
    """
    对单张图片执行混合 OCR。
    返回元素列表，每个元素包含: type, text, box, score, source。

    流程：
    1. Pix2Text recognize_page 获取版面元素
    2. 对每个 TEXT 区域：解析文本为混合元素（公式 + 纯文本）
    3. 尝试 PaddleOCR 增强中文识别（可选）
    4. FIGURE 区域 → 忽略
    5. 按坐标合并
    """
    img = image.convert("RGB")
    elements: list[dict[str, Any]] = []

    # Step 1: Pix2Text 版面检测
    p2t = _get_p2t()
    try:
        page = p2t.recognize_page(img)
    except Exception as exc:
        raise RuntimeError(f"Pix2Text 版面检测失败: {exc}") from exc

    page_elements = getattr(page, "elements", [])
    if not page_elements:
        return elements

    # Step 2: 按区域类型处理
    for ele in page_elements:
        etype = str(getattr(ele, "type", "")).upper()
        text = (getattr(ele, "text", "") or "").strip()
        box = _normalize_box(getattr(ele, "box", None))
        score = float(getattr(ele, "score", 0.5) or 0.5)

        if etype in ("FIGURE", "IMAGE", "PICTURE"):
            continue

        if etype == "TEXT":
            # 解析文本为混合元素
            region_elems = _parse_p2t_text_to_elements(text, box)

            # 尝试 RapidOCR 增强中文识别
            chinese_elems = _try_chinese_ocr_on_region(img, box)
            if chinese_elems:
                # 合并：RapidOCR 中文文本优先，Pix2Text 公式保留
                # 去除与 RapidOCR 重叠的 Pix2Text 纯文本元素
                p2t_texts = [e for e in region_elems if e["type"] == "text"]
                p2t_formulas = [e for e in region_elems if e["type"] != "text"]

                filtered_texts = []
                for pt in p2t_texts:
                    pt_box = pt.get("box", [0, 0, 0, 0])
                    is_overlapped = False
                    for pp in chinese_elems:
                        pp_box = pp.get("box", [0, 0, 0, 0])
                        # 使用更宽松的重叠判断：避免 Pix2Text 大框与 RapidOCR 小框因 IoU 低而漏掉
                        if _box_overlap_enough(pt_box, pp_box):
                            is_overlapped = True
                            break
                    if not is_overlapped:
                        filtered_texts.append(pt)

                elements.extend(chinese_elems)
                elements.extend(filtered_texts)
                elements.extend(p2t_formulas)
            else:
                elements.extend(region_elems)
        else:
            # 其他类型，保留原始文本
            if text:
                elements.append({
                    "type": "text",
                    "text": text,
                    "box": box,
                    "score": score,
                    "source": "pix2text",
                })

    return elements


def _boxes_overlap(box1: list[int], box2: list[int], threshold: float = 0.3) -> bool:
    """检查两个边界框是否重叠超过阈值。"""
    if len(box1) < 4 or len(box2) < 4:
        return False
    x0, y0, x1, y1 = box1[0], box1[1], box1[2], box1[3]
    ex0, ey0, ex1, ey1 = box2[0], box2[1], box2[2], box2[3]

    ix0 = max(x0, ex0)
    iy0 = max(y0, ey0)
    ix1 = min(x1, ex1)
    iy1 = min(y1, ey1)

    if ix1 <= ix0 or iy1 <= iy0:
        return False

    i_area = (ix1 - ix0) * (iy1 - iy0)
    area1 = (x1 - x0) * (y1 - y0) if x1 > x0 and y1 > y0 else 1
    area2 = (ex1 - ex0) * (ey1 - ey0) if ex1 > ex0 and ey1 > ey0 else 1
    u_area = area1 + area2 - i_area

    iou = i_area / u_area if u_area > 0 else 0
    return iou > threshold


def _box_overlap_enough(
    box1: list[int], box2: list[int], iou_threshold: float = 0.1, overlap_threshold: float = 0.5
) -> bool:
    """
    更宽松的框重叠判断：IoU 超过阈值，或较小框被覆盖超过阈值。
    用于判断 Pix2Text 文本是否与 RapidOCR 文本重复。
    """
    if len(box1) < 4 or len(box2) < 4:
        return False
    x0, y0, x1, y1 = box1[0], box1[1], box1[2], box1[3]
    ex0, ey0, ex1, ey1 = box2[0], box2[1], box2[2], box2[3]

    ix0 = max(x0, ex0)
    iy0 = max(y0, ey0)
    ix1 = min(x1, ex1)
    iy1 = min(y1, ey1)

    if ix1 <= ix0 or iy1 <= iy0:
        return False

    i_area = (ix1 - ix0) * (iy1 - iy0)
    area1 = (x1 - x0) * (y1 - y0) if x1 > x0 and y1 > y0 else 1
    area2 = (ex1 - ex0) * (ey1 - ey0) if ex1 > ex0 and ey1 > ey0 else 1
    u_area = area1 + area2 - i_area

    iou = i_area / u_area if u_area > 0 else 0
    if iou >= iou_threshold:
        return True

    small = min(area1, area2)
    return small > 0 and i_area / small >= overlap_threshold


def _recognize_question_number_on_region(
    region_image: Image.Image, global_y_start: int, scale: int
) -> dict[str, Any] | None:
    """
    对题目区域左侧进行放大 OCR，专门识别题号如 13.、14 等。
    返回题号元素或 None。
    """
    ocr = _get_chinese_ocr()
    if ocr is None:
        return None

    w, h = region_image.size
    # 左侧题号区域：放大后的坐标，裁剪左侧约 350 像素
    left_width = min(350, max(120, w // 4))
    left_region = region_image.crop((0, 0, left_width, h))

    try:
        result, _ = ocr(np.array(left_region))
        if not result:
            return None
    except Exception:
        return None

    # 按 y 坐标排序，找最上方的文本作为题号
    candidates = []
    for line_info in result:
        bbox = line_info[0]
        text = str(line_info[1] or "").strip()
        conf = float(line_info[2]) if len(line_info) > 2 else 0.5
        if not text:
            continue
        # 转换回全局坐标
        ys = [p[1] for p in bbox]
        y0 = int(global_y_start + min(ys) / scale)
        y1 = int(global_y_start + max(ys) / scale)
        x0 = int(min([p[0] for p in bbox]) / scale)
        x1 = int(max([p[0] for p in bbox]) / scale)
        candidates.append({
            "text": text,
            "box": [x0, y0, x1, y1],
            "score": conf,
        })

    if not candidates:
        return None

    # 优先匹配 "数字." 或 "数字．"
    qnum_re = re.compile(r"^\s*(\d+)\s*[.．、]\s*")
    for cand in candidates:
        m = qnum_re.match(cand["text"])
        if m:
            num = int(m.group(1))
            if 1 <= num <= 999:
                return {
                    "type": "text",
                    "text": f"{num}.",
                    "box": cand["box"],
                    "score": cand["score"],
                    "source": "rapidocr_qnum",
                }

    # 次优：纯数字开头
    loose_re = re.compile(r"^\s*(\d+)\s*")
    for cand in candidates:
        m = loose_re.match(cand["text"])
        if m:
            num = int(m.group(1))
            if 1 <= num <= 999:
                return {
                    "type": "text",
                    "text": f"{num}.",
                    "box": cand["box"],
                    "score": cand["score"],
                    "source": "rapidocr_qnum",
                }

    return None


def _deduplicate_overlapping_texts(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对完全重叠且文本相同或高度相似的 text 元素去重，保留高置信度。"""
    texts = [e for e in elements if e.get("type") == "text"]
    others = [e for e in elements if e.get("type") != "text"]
    kept: list[dict[str, Any]] = []
    for elem in texts:
        text = (elem.get("text") or "").strip()
        box = elem.get("box", [0, 0, 0, 0])
        dup_idx = None
        for i, existing in enumerate(kept):
            if (existing.get("text") or "").strip() == text:
                # 文本相同，检查是否重叠
                eb = existing.get("box", [0, 0, 0, 0])
                if _boxes_overlap(box, eb, threshold=0.1):
                    dup_idx = i
                    break
        if dup_idx is not None:
            if elem.get("score", 0) > kept[dup_idx].get("score", 0):
                kept[dup_idx] = elem
        else:
            kept.append(elem)
    return kept + others


def hybrid_ocr_with_preprocessing(image: Image.Image) -> list[dict[str, Any]]:
    """
    完整混合 OCR 流程：
    1. 预处理原图（去黑边、屏蔽人物/视频区域）
    2. 按题目区域裁切
    3. 每个区域放大 2-3 倍后单独 OCR
    4. 对左侧题号区域单独 OCR 识别题号
    5. 按原始 y 坐标合并结果
    """
    from app import preprocess_image, crop_question_regions

    try:
        processed = preprocess_image(image)
    except Exception:
        processed = image.convert("RGB") if image.mode != "RGB" else image

    try:
        regions = crop_question_regions(processed)
    except Exception:
        regions = [{
            "image": processed,
            "x_start": 0, "y_start": 0,
            "x_end": processed.width, "y_end": processed.height,
            "scale": 1,
            "region_index": 0,
        }]

    all_elements: list[dict[str, Any]] = []

    for region in regions:
        sub_img = region["image"]
        y_start = region["y_start"]
        scale = region["scale"]

        # 对该区域做混合 OCR
        try:
            elements = hybrid_ocr(sub_img)
        except Exception:
            elements = []

        # 坐标转换回原始图片坐标系。Pix2Text 子区域已经按行分配了子 box，
        # 这里只按缩放比例还原，不再人为增加 y 偏移，避免把同一行拆成多行。
        scaled_elements: list[dict[str, Any]] = []
        for elem in elements:
            box = elem.get("box", [0, 0, 0, 0])
            if len(box) >= 4 and box[2] > box[0] and box[3] > box[1]:
                elem["box"] = [
                    int(box[0] / scale),
                    int(y_start + box[1] / scale),
                    int(box[2] / scale),
                    int(y_start + box[3] / scale),
                ]
            scaled_elements.append(elem)

        # 移除 Pix2Text 产生的孤立 "$$" display_formula 元素
        filtered = []
        for elem in scaled_elements:
            if elem.get("type") == "display_formula" and (elem.get("text") or "").strip() == "$$":
                continue
            filtered.append(elem)
        scaled_elements = filtered

        # 题号单独识别
        qnum_elem = _recognize_question_number_on_region(sub_img, y_start, scale)
        if qnum_elem:
            scaled_elements.append(qnum_elem)

        # 区域内去重
        scaled_elements = _deduplicate_overlapping_texts(scaled_elements)
        all_elements.extend(scaled_elements)

    if not all_elements:
        return _fallback_p2t_recognize(image)

    return all_elements


def _fallback_p2t_recognize(image: Image.Image) -> list[dict[str, Any]]:
    """纯 Pix2Text recognize 回退方案（返回字符串，解析为元素）。
    优先使用 recognize_page 获取坐标，回退到 recognize 字符串。"""
    p2t = _get_p2t()

    # 优先尝试 recognize_page
    try:
        page = p2t.recognize_page(image)
        page_elements = getattr(page, "elements", [])
        if page_elements:
            elements: list[dict[str, Any]] = []
            for ele in page_elements:
                etype = str(getattr(ele, "type", "")).upper()
                text = (getattr(ele, "text", "") or "").strip()
                box = _normalize_box(getattr(ele, "box", None))
                if etype in ("FIGURE", "IMAGE", "PICTURE"):
                    continue
                if not text:
                    continue
                elements.extend(_parse_p2t_text_to_elements(text, box))
            if elements:
                return elements
    except Exception:
        pass

    # 回退到纯字符串 recognize
    try:
        result = p2t.recognize(image)
    except Exception:
        return []

    if not result or not isinstance(result, str):
        return []

    elements: list[dict[str, Any]] = []
    for line in result.split("\n"):
        line = line.strip()
        if not line:
            continue

        formulas = list(re.finditer(r"\$\$.*?\$\$|\$[^$\n]+?\$", line))
        if formulas:
            last_end = 0
            for m in formulas:
                prefix = line[last_end:m.start()].strip()
                if prefix:
                    elements.append({
                        "type": "text", "text": prefix,
                        "box": [0, 0, 0, 0], "score": 0.5,
                        "source": "pix2text_fallback",
                    })
                raw = m.group(0)
                etype = "display_formula" if raw.startswith("$$") else "inline_formula"
                elements.append({
                    "type": etype, "text": raw,
                    "box": [0, 0, 0, 0], "score": 0.5,
                    "source": "pix2text_fallback",
                })
                last_end = m.end()
            suffix = line[last_end:].strip()
            if suffix:
                elements.append({
                    "type": "text", "text": suffix,
                    "box": [0, 0, 0, 0], "score": 0.5,
                    "source": "pix2text_fallback",
                })
        else:
            elements.append({
                "type": "text", "text": line,
                "box": [0, 0, 0, 0], "score": 0.5,
                "source": "pix2text_fallback",
            })

    return elements