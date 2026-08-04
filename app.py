from __future__ import annotations

import argparse
import io
import os

# torch>=2.6 起 torch.load 默认 weights_only=True，会拒绝 DocLayout-YOLO
# 旧式 .pt 权重（报 "Weights only load failed"）。这里仅对本进程及其
# 子进程放开该限制（setdefault，不覆盖用户已有设置，也不写系统环境变量）。
# 风险边界：本项目只加载由 model_manager 从 Pix2Text 官方仓库
# （huggingface.co/breezedeus/*）下载并做过完整性校验的模型文件，
# 不加载任何用户自行提供的 .pt/.pth 文件，因此放开限制的风险可控。
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# PaddleOCR / PaddlePaddle 在部分 Windows 环境会出现 oneDNN 执行器兼容性错误：
# "ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]"
# 这里禁用 oneDNN 并关闭 PIR 新执行器，回退到稳定执行路径。
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import shutil
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError
from pypdf import PdfReader, PdfWriter

import latex_normalizer
import model_manager
import question_parser
from hybrid_ocr import hybrid_ocr_with_preprocessing
from docx_utils import (
    create_reference_docx,
    docx_contains_omml,
    docx_contains_raw_latex,
    docx_has_omml_for_all_formulas,
    extract_document_xml,
    generate_html_preview,
    patch_docx_for_wps,
    validate_docx_text_nodes,
    write_conversion_log,
)

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
WORK_DIR = BASE_DIR / "work"
REFERENCE_DOCX = BASE_DIR / "reference.docx"
RESULT_DIR.mkdir(exist_ok=True)
WORK_DIR.mkdir(exist_ok=True)

# 确保 reference.docx 存在；首次启动时创建一次
try:
    create_reference_docx(REFERENCE_DOCX)
except Exception as _reference_err:  # noqa: BLE001
    REFERENCE_DOCX = None  # type: ignore[assignment]

MAX_FILES = 100
MAX_TOTAL_BYTES = 200 * 1024 * 1024
MAX_EDIT_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}
QUALITY_MAP = {
    "fast": 768,
    "balanced": 1024,
    "clear": 1280,
}

# ---------------------------------------------------------------------------
# 错误分类：网页只展示类型/原因/处理步骤，完整 traceback 放进折叠区
# ---------------------------------------------------------------------------

_ERROR_CATALOG: dict[str, dict[str, Any]] = {
    "model_download": {
        "title": "模型尚未下载完成",
        "brief": "首次识别需要下载开源模型（约 400 MB），当前下载未完成或网络无法连通。",
        "steps": [
            "保持黑色启动窗口开启，点击\u201c修复模型\u201d重新下载（支持断点续传）。",
            "若多次失败：确认电脑可正常上网；本机如有代理软件（如 Clash）请保持运行，程序会自动探测 127.0.0.1:7890 等端口。",
            "下载完成后重新上传文件识别即可，不会重复下载。",
        ],
        "repair": True,
    },
    "model_corrupted": {
        "title": "模型文件损坏",
        "brief": "模型文件可能下载不完整（上次下载中断），需要删除后重新下载。",
        "steps": [
            "点击\u201c修复模型\u201d，程序只会删除确认损坏的模型目录并重新下载，不影响其他文件。",
            "也可以关闭网页后双击 repair_model.bat 完成同样的修复。",
        ],
        "repair": True,
    },
    "torch_weights_only": {
        "title": "PyTorch 模型加载兼容问题",
        "brief": "当前 PyTorch 版本默认以 weights_only 方式加载模型，与 DocLayout-YOLO 模型不兼容。",
        "steps": [
            "本项目已在启动时设置 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1，正常不应再出现此错误。",
            "请确认是通过 start.bat 启动的本工具，而不是直接双击 app.py。",
            "若仍出现，请运行 repair.bat 重新安装依赖。",
        ],
        "repair": False,
    },
    "memory": {
        "title": "内存不足",
        "brief": "识别模型需要较多内存，当前电脑可用内存不够。",
        "steps": [
            "关闭其他大型软件（浏览器多余标签、视频剪辑软件等）后重试。",
            "减少一次识别的页数（建议每批 5—15 页），清晰度改选\u201c快速\u201d。",
        ],
        "repair": False,
    },
    "pandoc_missing": {
        "title": "Pandoc 组件缺失",
        "brief": "生成 DOCX 需要 Pandoc 组件，当前未正确安装。",
        "steps": [
            "关闭窗口后双击 repair.bat，让程序自动修复 Pandoc 组件。",
        ],
        "repair": False,
    },
    "image_format": {
        "title": "图片格式不支持",
        "brief": "上传的图片无法打开，可能已损坏或格式不受支持。",
        "steps": [
            "请使用 PNG、JPG、WebP、BMP、TIFF 或 PDF 文件。",
            "手机拍照请先导出为 JPG/PNG 再上传。",
        ],
        "repair": False,
    },
    "pdf_error": {
        "title": "PDF 转换失败",
        "brief": "PDF 文件无法读取，可能是加密 PDF 或文件已损坏。",
        "steps": [
            "加密 PDF 请先用 WPS/Word 另存为普通 PDF 或导出为图片。",
            "也可以直接把每一页截图后按图片上传。",
        ],
        "repair": False,
    },
    "dependency_missing": {
        "title": "OCR 依赖缺失",
        "brief": "识别所需的组件没有安装完整。",
        "steps": [
            "关闭窗口后双击 repair.bat，让程序自动补齐依赖。",
            "请勿手工修改 .venv 目录内的文件。",
        ],
        "repair": False,
    },
    "unknown": {
        "title": "未知错误",
        "brief": "发生了未预期的错误，完整技术信息已保留在下方折叠区域。",
        "steps": [
            "展开\u201c技术信息\u201d查看详情，重试一次；若反复出现，请把技术信息提供给开发者排查。",
        ],
        "repair": False,
    },
}


def _classify_error(text: str) -> dict[str, Any]:
    """根据异常文本归类错误，返回 {type,title,brief,steps,repair}。"""
    t = (text or "").lower()

    def _has(*keys: str) -> bool:
        return any(k in t for k in keys)

    if _has("weights only load", "weights_only", "unsupported global", "weightsunpickler"):
        err_type = "torch_weights_only"
    elif _has("eoferror", "pytorchstreamreader", "central directory", "invalid header",
              "pickle data was truncated", "unexpected end of file", "file size is 0"):
        err_type = "model_corrupted"
    elif _has("memoryerror", "out of memory", "cannot allocate", "std::bad_alloc"):
        err_type = "memory"
    elif _has("pandoc"):
        err_type = "pandoc_missing"
    elif _has("unidentifiedimageerror", "cannot identify image", "图片无法打开"):
        err_type = "image_format"
    elif _has("没有找到 pix2text", "no module named", "modulenotfounderror",
              "importerror", "dll load failed", "缺少 pandoc 转换组件"):
        err_type = "dependency_missing"
    elif _has("加密 pdf", "encrypted") or ("pdf" in t and _has("无法读取", "damaged", "invalid", "坏")):
        err_type = "pdf_error"
    elif _has("无法连接 huggingface", "connection", "timed out", "timeout", "ssl",
              "download", "下载", "max retries", "name resolution", "getaddrinfo",
              "模型", "model"):
        err_type = "model_download"
    else:
        err_type = "unknown"
    info = dict(_ERROR_CATALOG[err_type])
    info["type"] = err_type
    return info

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_TOTAL_BYTES

# ---------------------------------------------------------------------------
# CORS：允许线上页面和本地调试来源访问本地 OCR 服务
# ---------------------------------------------------------------------------
ALLOWED_ORIGINS = {
    "https://xiao.classai.icu",
    "http://localhost",
    "http://127.0.0.1",
}
ALLOWED_METHODS = "GET, POST, DELETE, OPTIONS"
ALLOWED_HEADERS = "Content-Type, Authorization, X-Requested-With, Accept"


@app.after_request
def _add_cors_headers(response):
    """为跨域请求添加白名单 CORS 响应头。"""
    origin = request.headers.get("Origin")
    if origin and origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = ALLOWED_METHODS
        response.headers["Access-Control-Allow-Headers"] = ALLOWED_HEADERS
        response.headers["Vary"] = "Origin"
    return response


@app.route("/api/<path:_path>", methods=["OPTIONS"])
@app.route("/api/<path:_path>/<path:_rest>", methods=["OPTIONS"])
def _api_preflight(_path=None, _rest=None):
    """统一处理 API 预检请求。"""
    response = app.make_response("")
    response.status_code = 204
    origin = request.headers.get("Origin")
    if origin and origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = ALLOWED_METHODS
        response.headers["Access-Control-Allow-Headers"] = ALLOWED_HEADERS
        response.headers["Vary"] = "Origin"
    return response


_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _set_job(job_id: str, **updates: Any) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.update(updates)
            job["updated_at"] = time.time()


def _get_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def _safe_stem(name: str) -> str:
    stem = Path(name).stem.strip() or "数学资料"
    stem = re.sub(r'[\\/:*?"<>|\r\n]+', "_", stem)
    return stem[:60]


def _natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def _flatten_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return image.convert("RGB")


def _image_bytes_to_pdf(data: bytes) -> bytes:
    try:
        source = Image.open(io.BytesIO(data))
    except UnidentifiedImageError as exc:
        raise ValueError("图片无法打开，可能已损坏或格式不受支持。") from exc

    frames: list[Image.Image] = []
    try:
        for frame in ImageSequence.Iterator(source):
            frames.append(_flatten_image(frame.copy()))
        if not frames:
            frames.append(_flatten_image(source.copy()))

        output = io.BytesIO()
        first, *rest = frames
        first.save(output, format="PDF", save_all=True, append_images=rest, resolution=200.0)
        return output.getvalue()
    finally:
        for frame in frames:
            frame.close()
        source.close()


def _combine_uploads(files: list[tuple[str, bytes]], output_path: Path) -> int:
    writer = PdfWriter()

    for filename, data in files:
        suffix = Path(filename).suffix.lower()
        pdf_data = data if suffix == ".pdf" else _image_bytes_to_pdf(data)
        try:
            reader = PdfReader(io.BytesIO(pdf_data))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"{filename} 是加密 PDF，暂时无法处理。") from exc
            for page in reader.pages:
                writer.add_page(page)
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"无法读取文件：{filename}") from exc

    page_count = len(writer.pages)
    if page_count == 0:
        raise ValueError("没有可识别的页面。")

    with output_path.open("wb") as handle:
        writer.write(handle)
    return page_count


# ---------------------------------------------------------------------------
# 图片预处理：去黑边、屏蔽人物/视频区域、裁切题目区域
# ---------------------------------------------------------------------------

def preprocess_image(image: Image.Image) -> Image.Image:
    """
    试卷截图预处理：
    1. 自动去除左右黑色边框（扩展检测范围）
    2. 检测并屏蔽照片、人物、视频画面区域（右上角+底部）
    3. 灰度化、增强对比度、适度锐化
    """
    import numpy as np

    img = image.convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
    gray = np.mean(arr, axis=2)

    # 1. 去除左右黑色边框（扩展检测范围到 300px 或 1/3 宽度）
    max_check = min(w // 3, 300)

    # 左黑边检测
    left_cut = 0
    for x in range(max_check):
        col_mean = np.mean(gray[:, x])
        if col_mean < 35:  # 很暗的列
            left_cut = x + 1
        else:
            break

    # 右黑边检测
    right_cut = w
    for x in range(w - 1, max(w - max_check - 1, -1), -1):
        col_mean = np.mean(gray[:, x])
        if col_mean < 35:
            right_cut = x
        else:
            break

    if left_cut > 0 or right_cut < w:
        arr = arr[:, left_cut:right_cut]
        h, w = arr.shape[:2]
        gray = gray[:, left_cut:right_cut]

    # 2. 检测并屏蔽人物/视频画面区域。
    # 原策略用固定矩形（右上角/右下角 1/4 宽 × 1/3 高）会误伤第 13 题选项 D 等
    # 真实内容。改为在固定候选区内用肤色/彩色检测找到实际画面边界框，只屏蔽
    # 该边界框，保留周围的文字。
    def _mask_video_region(region_arr: np.ndarray, global_x0: int, global_y0: int) -> None:
        """在 region_arr 中检测视频画面，并把对应全局坐标涂白。"""
        if region_arr.size == 0:
            return
        rh, rw = region_arr.shape[:2]
        # 肤色/彩色检测：颜色通道差异大且不太暗的像素
        r, g, b = region_arr[:, :, 0], region_arr[:, :, 1], region_arr[:, :, 2]
        color_diff = np.std(region_arr.astype(np.float32), axis=2)
        skin_like = (
            (r > 80) & (g > 60) & (b > 50) &
            (r > g) & (g > b - 30) &
            (color_diff > 25)
        )
        # 找到肤色/彩色像素的连通区域（简化：按行/列投票）
        row_skin = np.sum(skin_like, axis=1)
        col_skin = np.sum(skin_like, axis=0)
        if np.max(row_skin) < rw * 0.15 or np.max(col_skin) < rh * 0.15:
            return
        # 计算覆盖 90% 肤色像素的边界框
        cum_rows = np.cumsum(row_skin)
        total_rows = cum_rows[-1] if cum_rows.size else 0
        cum_cols = np.cumsum(col_skin)
        total_cols = cum_cols[-1] if cum_cols.size else 0
        if total_rows == 0 or total_cols == 0:
            return
        y0 = np.searchsorted(cum_rows, total_rows * 0.05)
        y1 = np.searchsorted(cum_rows, total_rows * 0.95)
        x0 = np.searchsorted(cum_cols, total_cols * 0.05)
        x1 = np.searchsorted(cum_cols, total_cols * 0.95)
        if y1 <= y0 or x1 <= x0:
            return
        # 只屏蔽检测到的实际画面区域，并留 5px 边距
        gy0 = max(0, global_y0 + y0 - 5)
        gy1 = min(arr.shape[0], global_y0 + y1 + 5)
        gx0 = max(0, global_x0 + x0 - 5)
        gx1 = min(arr.shape[1], global_x0 + x1 + 5)
        arr[gy0:gy1, gx0:gx1] = [255, 255, 255]

    person_w = w // 4
    person_h = h // 3
    if person_w > 50 and person_h > 50:
        # 右上角候选区
        top_right = arr[0:person_h, w - person_w:w]
        _mask_video_region(top_right, w - person_w, 0)
        # 右下角候选区
        bottom_right = arr[h - person_h:h, w - person_w:w]
        _mask_video_region(bottom_right, w - person_w, h - person_h)

    # 3. 灰度化
    gray_img = Image.fromarray(arr).convert("L")

    # 4. 增强对比度（自适应：根据图像实际亮度调整）
    from PIL import ImageEnhance
    enhancer = ImageEnhance.Contrast(gray_img)
    # 对于暗图增强更多，亮图增强较少
    gray_arr = np.array(gray_img)
    mean_brightness = np.mean(gray_arr)
    factor = 2.0 if mean_brightness < 100 else (1.5 if mean_brightness < 150 else 1.2)
    gray_img = enhancer.enhance(factor)

    # 适度锐化
    from PIL import ImageFilter
    gray_img = gray_img.filter(ImageFilter.SHARPEN)

    return gray_img


def crop_question_regions(image: Image.Image) -> list[dict[str, Any]]:
    """
    根据水平投影将图片裁切成独立题目区域。
    返回 [{image, x_start, y_start, x_end, y_end, scale, region_index}] 列表。
    """
    import numpy as np

    arr = np.array(image)
    h, w = arr.shape[:2]

    if len(arr.shape) == 3:
        gray = np.mean(arr, axis=2)
    else:
        gray = arr.astype(np.float32)

    # 行平均亮度：暗=文字，亮=背景
    row_means = np.mean(gray, axis=1)
    mean_val = np.mean(row_means)
    std_val = np.std(row_means)
    # 自适应阈值：均值下方 0.5 个标准差，保证能检测较淡的文字
    threshold = max(mean_val - 0.5 * std_val, mean_val - 15)
    text_rows = row_means < threshold

    # 形态学平滑：将相邻几行合并，避免单行文字断裂
    smooth = np.zeros_like(text_rows, dtype=bool)
    window = 5
    for y in range(h):
        y0 = max(0, y - window)
        y1 = min(h, y + window + 1)
        smooth[y] = np.any(text_rows[y0:y1])

    # 找到文本区域
    regions = []
    in_region = False
    region_start = 0
    min_text_height = 15

    for y in range(h):
        if smooth[y] and not in_region:
            region_start = max(0, y - 10)
            in_region = True
        elif not smooth[y] and in_region:
            end = min(h, y + 10)
            if end - region_start > min_text_height:
                regions.append((region_start, end))
            in_region = False

    if in_region and h - region_start > min_text_height:
        regions.append((region_start, h))

    if not regions:
        return [{
            "image": image,
            "x_start": 0, "y_start": 0,
            "x_end": w, "y_end": h,
            "scale": 1,
            "region_index": 0,
        }]

    # 合并间距过小的区域（< h/10）
    min_region_gap = max(h // 10, 50)
    merged = []
    current_start, current_end = regions[0]
    for start, end in regions[1:]:
        if start - current_end < min_region_gap:
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))

    # 如果只有一个大区域且高度超过图像一半，尝试按大段空白再分
    if len(merged) == 1:
        ys, ye = merged[0]
        if ye - ys > h * 0.5:
            # 在原始 text_rows 上寻找内部大空白
            split_points = []
            blank_run = 0
            for y in range(ys + 20, ye - 20):
                if not text_rows[y]:
                    blank_run += 1
                else:
                    if blank_run > min_region_gap:
                        split_points.append(y - blank_run // 2)
                    blank_run = 0
            if split_points:
                new_merged = []
                prev = ys
                for sp in split_points:
                    new_merged.append((prev, sp))
                    prev = sp
                new_merged.append((prev, ye))
                merged = new_merged

    results = []
    for idx, (y_start, y_end) in enumerate(merged):
        # 保留一定边距
        y_start = max(0, y_start - 20)
        y_end = min(h, y_end + 20)
        sub_img = image.crop((0, y_start, w, y_end))
        # 放大 2 倍（高度较小时放大 3 倍）
        scale = 3 if sub_img.height < 120 else 2
        new_w, new_h = sub_img.width * scale, sub_img.height * scale
        sub_img = sub_img.resize((new_w, new_h), Image.LANCZOS)
        results.append({
            "image": sub_img,
            "x_start": 0,
            "y_start": y_start,
            "x_end": w,
            "y_end": y_end,
            "scale": scale,
            "region_index": idx,
        })

    return results


# ---------------------------------------------------------------------------
# Pix2Text 进程内识别引擎
# ---------------------------------------------------------------------------

_p2t_engine: Any = None
_p2t_engine_lock = threading.Lock()


def _get_p2t_engine():
    """惰性加载并缓存 Pix2Text 引擎（首次加载模型约需 1 分钟）。"""
    global _p2t_engine
    if _p2t_engine is not None:
        return _p2t_engine
    with _p2t_engine_lock:
        if _p2t_engine is not None:
            return _p2t_engine
        try:
            from pix2text import Pix2Text
        except ImportError as exc:
            raise RuntimeError(
                "没有找到 Pix2Text 组件。请关闭窗口后重新运行 start.bat，让程序完成依赖安装。"
            ) from exc
        total_config = {
            "layout": {},
            "text_formula": {
                "languages": ["en", "ch_sim"],
                "mfd": {},
                "formula": {},
                "text": {},
            },
        }
        _p2t_engine = Pix2Text.from_config(
            total_configs=total_config,
            enable_formula=True,
            enable_table=True,
            device="cpu",
        )
        return _p2t_engine


def _extract_elements_from_p2t_doc(doc: Any, page_index: int) -> list[dict[str, Any]]:
    """从 Pix2Text 识别结果中提取带坐标的元素列表。"""
    all_elements: list[dict[str, Any]] = []
    for page in getattr(doc, "pages", []):
        for ele in getattr(page, "elements", []):
            try:
                elem_dict = ele.to_dict()
            except Exception:
                elem_dict = {
                    "type": str(getattr(ele, "type", "unknown")),
                    "text": getattr(ele, "text", ""),
                    "box": getattr(ele, "box", None),
                }
            elem_dict["_page"] = page_index
            all_elements.append(elem_dict)
    return all_elements


def _box_y_center(elem: dict[str, Any]) -> float:
    box = elem.get("box", [0, 0, 0, 0])
    if len(box) < 4:
        return 0.0
    return (box[1] + box[3]) / 2.0


def _boxes_y_overlap(box1: list[int], box2: list[int]) -> bool:
    """两个 bbox 在 y 轴上是否重叠超过一半较小高度。"""
    if len(box1) < 4 or len(box2) < 4:
        return False
    y0a, y1a = box1[1], box1[3]
    y0b, y1b = box2[1], box2[3]
    if y1a <= y0b or y1b <= y0a:
        return False
    inter = min(y1a, y1b) - max(y0a, y0b)
    h = min(y1a - y0a, y1b - y0b)
    if h <= 0 or inter < min(h * 0.3, 15):
        return False
    # 限制 y 中心距离，避免大框把不同行吞并
    yc_a = (y0a + y1a) / 2
    yc_b = (y0b + y1b) / 2
    return abs(yc_a - yc_b) <= max(h * 0.5, 30)


def _box_iou(box1: list[int], box2: list[int]) -> float:
    """计算两个 bbox 的 IoU（交并比）。"""
    if len(box1) < 4 or len(box2) < 4:
        return 0.0
    x0a, y0a, x1a, y1a = box1[0], box1[1], box1[2], box1[3]
    x0b, y0b, x1b, y1b = box2[0], box2[1], box2[2], box2[3]
    ix0, iy0 = max(x0a, x0b), max(y0a, y0b)
    ix1, iy1 = min(x1a, x1b), min(y1a, y1b)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area1 = (x1a - x0a) * (y1a - y0a)
    area2 = (x1b - x0b) * (y1b - y0b)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _box_overlap_ratio(inner: list[int], outer: list[int]) -> float:
    """计算 inner 被 outer 覆盖的面积比例。"""
    if len(inner) < 4 or len(outer) < 4:
        return 0.0
    x0a, y0a, x1a, y1a = inner[0], inner[1], inner[2], inner[3]
    x0b, y0b, x1b, y1b = outer[0], outer[1], outer[2], outer[3]
    ix0, iy0 = max(x0a, x0b), max(y0a, y0b)
    ix1, iy1 = min(x1a, x1b), min(y1a, y1b)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = (x1a - x0a) * (y1a - y0a)
    return inter / area if area > 0 else 0.0


def _formula_quality_score(text: str) -> float:
    """给公式片段打分，越高表示越完整/可信。"""
    if not text:
        return 0.0
    inner = text.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2].strip()
    elif inner.startswith("$") and inner.endswith("$"):
        inner = inner[1:-1].strip()

    score = 0.0
    # 长度奖励
    score += min(len(inner) * 0.05, 3.0)

    # 花括号平衡奖励
    brace_diff = abs(inner.count("{") - inner.count("}"))
    score += max(0, 2.0 - brace_diff * 0.8)

    # 包含常见数学符号奖励
    if re.search(r"\\(frac|sqrt|in|subset|supset|cup|cap|mid|left|right)", inner):
        score += 1.0

    # 包含选项标签惩罚（公式不应该包含 A. B. 等）
    if re.search(r"\b[A-Da-d]\s*[.．、]", inner):
        score -= 2.0

    # 可疑 OCR 符号惩罚
    for tok in ("\\vdash", "\\Box", "\\square", "\\subsetneqq", "dle|", "\\boldsymbol{"):
        if tok in inner:
            score -= 1.5

    return score


def _is_formula_fragment_text(text: str) -> bool:
    """判断普通文本是否像公式碎片（未包裹在 $ 中但含大量数学符号）。"""
    if not text:
        return False
    # 含 LaTeX 命令
    if "\\" in text:
        return True
    math_chars = set("{}[]()+-*/=<>_^|\\")
    ratio = sum(1 for c in text if c in math_chars) / max(len(text), 1)
    return ratio > 0.15


def _deduplicate_formula_elements(formula_elems: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    对公式元素按 bbox 重叠去重。
    相同/高度重叠的 bbox 只保留质量最高的公式。
    """
    if not formula_elems:
        return []

    sorted_elems = sorted(formula_elems, key=lambda e: (e.get("box", [0, 0, 0, 0])[0], e.get("box", [0, 0, 0, 0])[1]))
    groups: list[list[dict[str, Any]]] = []
    for elem in sorted_elems:
        box = elem.get("box", [0, 0, 0, 0])
        placed = False
        for group in groups:
            ref_box = group[0].get("box", [0, 0, 0, 0])
            if _box_iou(box, ref_box) > 0.3 or _box_overlap_ratio(box, ref_box) > 0.5 or _box_overlap_ratio(ref_box, box) > 0.5:
                group.append(elem)
                placed = True
                break
        if not placed:
            groups.append([elem])

    result: list[dict[str, Any]] = []
    for group in groups:
        best = max(group, key=lambda e: _formula_quality_score(e.get("text", "")))
        result.append(best)
    return result


def _split_inline_formula_with_option_label(elem: dict[str, Any]) -> list[dict[str, Any]]:
    """
    把包含选项标签的行内公式拆分为：文本标签 + 公式内容。
    例如：$B . A \\subseteq B$ → [B., $A \\subseteq B$]
    支持同一段公式内出现多个选项标签。
    """
    import re as _re

    text = (elem.get("text") or "").strip()
    if not text.startswith("$") or not text.endswith("$"):
        return [elem]

    box = elem.get("box", [0, 0, 0, 0])
    x0, y0, x1, y1 = (box + [0, 0, 0, 0])[:4]
    width = max(1, x1 - x0)

    inner = text[1:-1].strip()
    # 先把字体包装标签替换为裸标签，便于定位
    working = _re.sub(
        r"\\(?:boldsymbol|mathbf|mathit|mathrm|mathsf|mathtt)\s*\{([A-Da-d])\}\s*[.．、]",
        r"\1.",
        inner,
    )
    labels = list(_re.finditer(r"\b([A-Da-d])\s*[.．、]\s*", working))
    if len(labels) < 1:
        return [elem]

    results: list[dict[str, Any]] = []
    text_len = max(1, len(inner))
    for i, m in enumerate(labels):
        label = m.group(1).upper()
        start = m.end()
        end = labels[i + 1].start() if i + 1 < len(labels) else len(inner)
        content = inner[start:end].strip()
        # 估算标签在 bbox 中的 x 位置
        label_x = x0 + int(m.start() / text_len * width)
        label_y = (y0 + y1) // 2
        # 标签作为文本元素
        results.append({
            "type": "text",
            "text": f"{label}.",
            "box": [label_x, y0, label_x + max(20, width // 10), y1],
            "score": elem.get("score", 0.5),
            "source": elem.get("source", "split_option"),
        })
        if content:
            # 公式内容作为新公式元素
            results.append({
                "type": "inline_formula",
                "text": f"${content}$",
                "box": [label_x + 20, y0, x1, y1],
                "score": elem.get("score", 0.5),
                "source": elem.get("source", "split_option"),
            })
    return results


def _preprocess_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    对 OCR 元素做预处理：公式去重、公式-文本重叠消歧、拆分带选项标签的公式。
    返回新的元素列表，不修改原始列表中的元素对象本身。
    """
    if not elements:
        return []

    # 1. 公式去重
    formula_elems = [e for e in elements if e.get("type") in ("inline_formula", "display_formula")]
    deduped_formulas = _deduplicate_formula_elements(formula_elems)

    # 2. 文本元素：对每一个文本，若被某个公式 bbox 大面积覆盖且本身像公式碎片，则跳过
    text_elems = [e for e in elements if e.get("type") == "text"]
    kept_texts: list[dict[str, Any]] = []
    for te in text_elems:
        tbox = te.get("box", [0, 0, 0, 0])
        text = (te.get("text") or "").strip()
        if not text:
            continue
        mostly_covered = False
        for fe in deduped_formulas:
            fbox = fe.get("box", [0, 0, 0, 0])
            if _box_overlap_ratio(tbox, fbox) > 0.7 and _is_formula_fragment_text(text):
                mostly_covered = True
                break
        if mostly_covered:
            continue
        kept_texts.append(te)

    # 3. 合并去重后的公式和文本，按 y、x 排序
    combined = deduped_formulas + kept_texts
    combined.sort(key=lambda e: (e.get("box", [0, 0, 0, 0])[1], e.get("box", [0, 0, 0, 0])[0]))
    return combined


def _group_elements_into_lines(elements: list[dict[str, Any]], y_threshold: int = 45) -> list[list[dict[str, Any]]]:
    """
    将元素按水平线分组，解决按 y 排序导致阅读顺序错乱的问题。
    同一条水平带内按 x 坐标从左到右排列；整行再按 y 从上到下排列。
    """
    if not elements:
        return []

    # 先按 y 中心粗略排序
    sorted_elems = sorted(elements, key=lambda e: _box_y_center(e))
    lines: list[list[dict[str, Any]]] = []
    for elem in sorted_elems:
        box = elem.get("box", [0, 0, 0, 0])
        yc = _box_y_center(elem)
        placed = False
        for line in lines:
            if any(_boxes_y_overlap(box, e.get("box", [0, 0, 0, 0])) for e in line):
                line.append(elem)
                placed = True
                break
        if not placed:
            lines.append([elem])

    # 每行按顶部 y 排序，行内按 x 排序
    lines.sort(key=lambda line: min(e.get("box", [0, 0, 0, 0])[1] for e in line if len(e.get("box", [])) >= 4) or 0)
    for line in lines:
        line.sort(key=lambda e: e.get("box", [0, 0, 0, 0])[0] if len(e.get("box", [])) >= 4 else 0)
    return lines


def _merge_adjacent_inline_formulas(line: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    合并同一行中相邻且语义上连续的 inline_formula 片段。
    例如：$A=\{x|x=3k$ 与 $\vdash2,k\in N\}$ 合并为完整集合描述。
    """
    if len(line) <= 1:
        return line

    import re as _re
    _OPTION_LABEL_RE = _re.compile(r"\b[A-Da-d]\s*[.．、]")

    merged: list[dict[str, Any]] = []
    i = 0
    while i < len(line):
        elem = line[i]
        etype = elem.get("type", "")
        text = (elem.get("text") or "").strip()
        if etype != "inline_formula" or not text.startswith("$"):
            merged.append(elem)
            i += 1
            continue

        # 收集连续的行内公式（保守合并，避免跨选项/跨题合并）
        group = [elem]
        j = i + 1
        while j < len(line):
            nxt = line[j]
            if nxt.get("type") != "inline_formula":
                break
            nxt_text = (nxt.get("text") or "").strip()
            if not nxt_text.startswith("$"):
                break
            # 若任一段含选项标签，不跨标签合并
            if _OPTION_LABEL_RE.search(text) or _OPTION_LABEL_RE.search(nxt_text):
                break
            # 只允许小间隙合并（避免跨选项大框合并）
            cur_box = group[-1].get("box", [0, 0, 0, 0])
            nxt_box = nxt.get("box", [0, 0, 0, 0])
            if len(cur_box) >= 4 and len(nxt_box) >= 4:
                gap = nxt_box[0] - cur_box[2]
                if gap > 50:
                    break
                # 若重叠过多（大框错误覆盖），不合并
                if gap < -150:
                    break
            group.append(nxt)
            j += 1

        if len(group) == 1:
            merged.append(elem)
            i += 1
            continue

        # 合并 group 内所有公式的内部 LaTeX
        inner_parts: list[str] = []
        for e in group:
            t = (e.get("text") or "").strip()
            if t.startswith("$$") and t.endswith("$$"):
                inner = t[2:-2].strip()
            elif t.startswith("$") and t.endswith("$"):
                inner = t[1:-1].strip()
            else:
                inner = t
            inner_parts.append(inner)
        merged_inner = " ".join(inner_parts)
        merged_text = f"${merged_inner}$"
        merged_box = list(group[0].get("box", [0, 0, 0, 0]))
        if len(merged_box) >= 4:
            for e in group[1:]:
                b = e.get("box", [0, 0, 0, 0])
                if len(b) >= 4:
                    merged_box[2] = max(merged_box[2], b[2])
                    merged_box[3] = max(merged_box[3], b[3])

        merged.append({
            "type": "inline_formula",
            "text": merged_text,
            "box": merged_box,
            "score": max(e.get("score", 0.5) for e in group),
            "source": group[0].get("source", "merged"),
        })
        i = j

    return merged


def _elements_to_markdown(elements: list[dict[str, Any]]) -> str:
    """将元素列表按阅读顺序（行内从左到右，行从上到下）拼接为 Markdown。
    不添加 [公式需校对]。
    题目之间最多一个空行（不根据原图绝对 y 坐标生成大量空行）。
    去除重叠元素，合并同一行内相邻 inline_formula 片段。
    优先级：RapidOCR/PaddleOCR 文本 > Pix2Text 纯文本，公式元素保留。"""
    if not elements:
        return ""

    # 给无坐标的公式元素分配基于文本元素的近似 y 坐标
    text_elems = [e for e in elements if e.get("type") == "text"]
    formula_elems = [e for e in elements if e.get("type") in ("inline_formula", "display_formula")]
    text_y_positions = [e.get("box", [0, 0, 0, 0])[1] for e in text_elems if len(e.get("box", [])) >= 4]
    median_text_y = sorted(text_y_positions)[len(text_y_positions) // 2] if text_y_positions else 0
    for idx, elem in enumerate(formula_elems):
        box = elem.get("box", [0, 0, 0, 0])
        if len(box) < 4 or box == [0, 0, 0, 0]:
            elem["box"] = [0, median_text_y + idx * 20, 0, median_text_y + idx * 20 + 18]

    # 预处理：公式去重、公式-文本重叠消歧
    elements = _preprocess_elements(elements)

    # 重新分离文本和公式
    text_elems = [e for e in elements if e.get("type") == "text"]
    formula_elems = [e for e in elements if e.get("type") in ("inline_formula", "display_formula")]

    # 对文本元素去重：RapidOCR/PaddleOCR 优先
    deduped_texts: list[dict[str, Any]] = []
    for elem in sorted(text_elems, key=lambda e: (e.get("box", [0, 0, 0, 0])[1], e.get("box", [0, 0, 0, 0])[0])):
        box = elem.get("box", [0, 0, 0, 0])
        if len(box) < 4 or box == [0, 0, 0, 0]:
            deduped_texts.append(elem)
            continue
        x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
        area = (x1 - x0) * (y1 - y0) if x1 > x0 and y1 > y0 else 1
        is_dup = False
        for i, existing in enumerate(deduped_texts):
            eb = existing.get("box", [0, 0, 0, 0])
            if len(eb) < 4 or eb == [0, 0, 0, 0]:
                continue
            ex0, ey0, ex1, ey1 = eb[0], eb[1], eb[2], eb[3]
            ix0, iy0 = max(x0, ex0), max(y0, ey0)
            ix1, iy1 = min(x1, ex1), min(y1, ey1)
            if ix1 > ix0 and iy1 > iy0:
                i_area = (ix1 - ix0) * (iy1 - iy0)
                e_area = (ex1 - ex0) * (ey1 - ey0) if ex1 > ex0 and ey1 > ey0 else 1
                u_area = area + e_area - i_area
                iou = i_area / u_area if u_area > 0 else 0
                if iou > 0.3:
                    my_source = elem.get("source", "")
                    ex_source = existing.get("source", "")
                    my_score = elem.get("score", 0)
                    ex_score = existing.get("score", 0)
                    if my_source == "rapidocr" and ex_source != "rapidocr":
                        deduped_texts[i] = elem
                    elif ex_source == "rapidocr" and my_source != "rapidocr":
                        pass
                    elif my_source == "rapidocr_qnum" and ex_source != "rapidocr_qnum":
                        deduped_texts[i] = elem
                    elif ex_source == "rapidocr_qnum" and my_source != "rapidocr_qnum":
                        pass
                    elif my_score > ex_score:
                        deduped_texts[i] = elem
                    is_dup = True
                    break
        if not is_dup:
            deduped_texts.append(elem)

    # 合并文本和公式，按阅读顺序分组到行
    all_elems = deduped_texts + formula_elems
    lines = _group_elements_into_lines(all_elems)

    # 合并每行内相邻的 inline_formula
    merged_lines: list[list[dict[str, Any]]] = []
    for line in lines:
        merged_lines.append(_merge_adjacent_inline_formulas(line))

    # 计算题目间 y 跳跃阈值（基于行间距）
    line_tops = [min(e.get("box", [0, 0, 0, 0])[1] for e in line if len(e.get("box", [])) >= 4) for line in merged_lines if any(len(e.get("box", [])) >= 4 for e in line)]
    max_y = max([e.get("box", [0, 0, 0, 0])[3] for line in merged_lines for e in line if len(e.get("box", [])) >= 4], default=1080)
    y_gap_threshold = max(80, min(int(max_y * 0.15), 300))

    parts: list[str] = []
    prev_bottom = -1
    prev_text = ""
    for line in merged_lines:
        # 若行内包含题号元素，强制放到最前面，修正因公式 bbox 不准确导致的阅读顺序错乱
        qnum_idx = None
        for idx, elem in enumerate(line):
            txt = (elem.get("text") or "").strip()
            if re.match(r"^\d+\s*[.．、]", txt):
                qnum_idx = idx
                break
        if qnum_idx is not None and qnum_idx > 0:
            line = [line[qnum_idx]] + line[:qnum_idx] + line[qnum_idx + 1:]

        line_texts: list[str] = []
        line_top = min((e.get("box", [0, 0, 0, 0])[1] for e in line if len(e.get("box", [])) >= 4), default=0)
        line_bottom = max((e.get("box", [0, 0, 0, 0])[3] for e in line if len(e.get("box", [])) >= 4), default=0)

        for elem in line:
            text = (elem.get("text") or "").strip()
            if not text:
                continue
            if text == prev_text:
                continue
            prev_text = text
            if text == "$$":
                continue
            line_texts.append(text)

        if not line_texts:
            continue

        # 只在行间距超过阈值时添加空行（表示不同题目/大段间距）
        if prev_bottom >= 0 and line_top - prev_bottom > y_gap_threshold:
            if parts and parts[-1] != "":
                parts.append("")
        parts.append(" ".join(line_texts))
        prev_bottom = line_bottom

    return "\n".join(parts) + "\n"


def _merge_display_math_delimiters(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """合并 display math 分隔符：$$ 单独成元素时，合并为完整的 display_formula。
    例如: [display_formula:$$, text:content, display_formula:$$] → [display_formula:$$content$$]"""
    if len(group) < 3:
        return group
    merged: list[dict[str, Any]] = []
    i = 0
    while i < len(group):
        elem = group[i]
        text = (elem.get("text") or "").strip()
        etype = elem.get("type", "")
        # 检查是否是 display_formula 且内容仅为 $$
        if etype == "display_formula" and text == "$$":
            # 查找配对的 $$
            j = i + 1
            content_parts = []
            while j < len(group):
                next_elem = group[j]
                next_text = (next_elem.get("text") or "").strip()
                next_type = next_elem.get("type", "")
                if next_type == "display_formula" and next_text == "$$":
                    # 找到配对，合并
                    merged_content = "\n".join(content_parts) if content_parts else ""
                    merged_elem = dict(elem)
                    merged_elem["text"] = f"$${merged_content}$$"
                    merged_elem["type"] = "display_formula"
                    merged.append(merged_elem)
                    i = j + 1
                    break
                else:
                    content_parts.append(next_text)
                    j += 1
            else:
                # 没找到配对，保留原样
                merged.append(elem)
                i += 1
        else:
            merged.append(elem)
            i += 1
    return merged


def _parse_questions_from_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    基于坐标从元素列表中解析题目结构。
    返回与 question_parser.Question 兼容的 dict 列表。
    每个 dict 包含: number, stem_blocks, options, options_same_line, warnings, needs_review

    策略：
    1. 先按 y 坐标将元素分组为"题目区域"
    2. 在每个区域内，区分题号、题干和选项
    3. 使用 y 坐标跳跃来检测题目边界
    """
    import re as _re

    if not elements:
        return []

    # 过滤掉 FIGURE 元素和空元素
    content_elems = []
    for elem in elements:
        t = elem.get("type", "")
        if t == "FIGURE":
            continue
        text = (elem.get("text") or "").strip()
        if not text or text == "$$":
            continue
        content_elems.append(elem)

    if not content_elems:
        return []

    # 预处理：公式去重、公式-文本重叠消歧
    content_elems = _preprocess_elements(content_elems)

    # 第一步：按阅读顺序分组为行（行内从左到右，行从上到下）
    lines = _group_elements_into_lines(content_elems)
    merged_lines: list[list[dict[str, Any]]] = []
    for line in lines:
        merged_lines.append(_merge_adjacent_inline_formulas(line))

    if not merged_lines:
        return []

    # 计算 y 坐标跳跃阈值（基于行间距）
    line_tops = [
        min(e.get("box", [0, 0, 0, 0])[1] for e in line if len(e.get("box", [])) >= 4)
        for line in merged_lines
        if any(len(e.get("box", [])) >= 4 for e in line)
    ]
    line_bottoms = [
        max(e.get("box", [0, 0, 0, 0])[3] for e in line if len(e.get("box", [])) >= 4)
        for line in merged_lines
        if any(len(e.get("box", [])) >= 4 for e in line)
    ]
    max_y = max(line_bottoms) if line_bottoms else 1080
    # y 坐标跳跃阈值：高度的 12%，但至少 80px，至多 300px
    y_gap_threshold = max(80, min(int(max_y * 0.12), 300))

    # 第二步：按行之间的 y 差距合并为题组
    groups: list[list[list[dict[str, Any]]]] = [[merged_lines[0]]]
    prev_y1 = line_bottoms[0] if line_bottoms else 0

    for idx, line in enumerate(merged_lines[1:], start=1):
        line_top = line_tops[idx] if idx < len(line_tops) else 0
        gap = line_top - prev_y1
        if gap > y_gap_threshold:
            groups.append([line])
        else:
            groups[-1].append(line)
        prev_y1 = line_bottoms[idx] if idx < len(line_bottoms) else line_top

    # 第二步：在每个题组内解析题目
    QUESTION_NUM_RE = _re.compile(r"^\s*(\d+)\s*[.．、]\s*")
    # 宽松题号：数字后跟中文/空格
    _LOOSE_NUM_RE = _re.compile(r"^\s*(\d+)\s*([\u4e00-\u9fff\s\[\{\(])")

    questions: list[dict[str, Any]] = []
    prev_number = 0

    for group_lines in groups:
        # 预处理：合并 display math 分隔符（$$ 单独成元素的情况）
        group_lines = [_merge_display_math_delimiters(line) for line in group_lines]

        # 检测题号：在组内查找第一个题号元素
        num = 0
        qnum_line_idx = -1
        qnum_elem_idx = -1
        warnings: list[str] = []
        needs_review = False
        for li, line in enumerate(group_lines):
            for ei, elem in enumerate(line):
                text = (elem.get("text") or "").strip()
                m = QUESTION_NUM_RE.match(text)
                if m:
                    num = int(m.group(1))
                    qnum_line_idx = li
                    qnum_elem_idx = ei
                    stem_text = QUESTION_NUM_RE.sub("", text, count=1).strip()
                    if stem_text:
                        line[ei] = dict(elem)
                        line[ei]["text"] = stem_text
                    break
                loose_m = _LOOSE_NUM_RE.match(text)
                if loose_m:
                    candidate = int(loose_m.group(1))
                    if 1 <= candidate <= 999:
                        num = candidate
                        qnum_line_idx = li
                        qnum_elem_idx = ei
                        stem_text = text[loose_m.end(1):].strip()
                        stem_text = _re.sub(r"^[^\u4e00-\u9fff\d\s\$\\\{]+", "", stem_text).strip()
                        if stem_text:
                            line[ei] = dict(elem)
                            line[ei]["text"] = stem_text
                        break
            if num:
                break

        # 如果没找到题号，不自动生成编号，标记为待校对
        if num == 0:
            warnings.append(f"题号待校对（OCR 未识别到题号）")
            needs_review = True
            num = -1  # 使用 -1 表示未知题号，避免自动生成 0

        # 识别选项行：第一个满足 _line_looks_like_options 的行作为选项起始行
        option_start_line = -1
        for li, line in enumerate(group_lines):
            if _line_looks_like_options(line):
                option_start_line = li
                break

        # 题干行 = 题号行到选项起始行之前（若未找到选项行，则整个组都是题干）
        stem_lines = group_lines[:option_start_line] if option_start_line >= 0 else list(group_lines)
        option_lines = group_lines[option_start_line:] if option_start_line >= 0 else []

        # 收集题干元素：按行内 x 排序，保持行顺序
        stem_elems: list[dict[str, Any]] = []
        for line in stem_lines:
            sorted_line = sorted(line, key=lambda e: e.get("box", [0, 0, 0, 0])[0] if len(e.get("box", [])) >= 4 else 0)
            stem_elems.extend(sorted_line)

        # 收集选项元素：选项行内的所有元素（按 x 排序）
        option_elems: list[dict[str, Any]] = []
        for line in option_lines:
            sorted_line = sorted(line, key=lambda e: e.get("box", [0, 0, 0, 0])[0] if len(e.get("box", [])) >= 4 else 0)
            option_elems.extend(sorted_line)

        # 解析选项
        options, same_line = _parse_options_from_elements(option_elems)

        # 解析题干
        stem_blocks = _parse_stem_blocks_from_elements(stem_elems)

        labels = [o["label"] for o in options]
        if labels and set(labels) != {"A", "B", "C", "D"}:
            missing = {"A", "B", "C", "D"} - set(labels)
            if missing:
                warnings.append(f"选项不全，缺少：{missing}")

        if num == -1:
            warnings.append(f"题号待校对（OCR 未识别到题号）")
            needs_review = True

        # 内容质量检查：对明显 OCR 错误的公式/文本标记为需校对
        suspicious_tokens = ("\\vdash", "dle|", "\\Box", "\\square", "\\subsetneqq", "{\\cal", "\\cal ")
        for b in stem_blocks:
            if b["type"] in ("inline_math", "display_math"):
                content = b.get("content", "")
                if any(tok in content for tok in suspicious_tokens):
                    warnings.append(f"题干公式疑似包含 OCR 误识别符号：{content[:40]}")
                    needs_review = True
                if content.count("{") != content.count("}"):
                    warnings.append(f"题干公式花括号不平衡：{content[:40]}")
                    needs_review = True
                if content.count("\\left") != content.count("\\right"):
                    warnings.append(f"题干公式 \\left/\\right 不匹配：{content[:40]}")
                    needs_review = True
            elif b["type"] == "text":
                txt = b.get("content", "")
                # 文本中残留未闭合的集合描述或乱码公式片段
                if re.search(r"\{[^{}]*=\s*[^{}]*[，,。]", txt) or re.search(r"[\^_]\{[^}]*\}", txt):
                    warnings.append(f"题干文本疑似残留公式乱码：{txt[:40]}")
                    needs_review = True

        # 选项质量检查
        seen_labels: set[str] = set()
        for o in options:
            lbl = o.get("label", "")
            if lbl in seen_labels:
                warnings.append(f"选项标签重复：{lbl}")
                needs_review = True
            seen_labels.add(lbl)
            oc = o.get("content", "")
            # 选项内容中不应再含选项标签；若含说明切分错误
            if re.search(r"\b[A-Da-d]\s*[.．、]", oc):
                warnings.append(f"选项 {lbl} 内容中仍含其他选项标签")
                needs_review = True
            # 选项公式中的可疑符号
            if any(tok in oc for tok in suspicious_tokens):
                warnings.append(f"选项 {lbl} 公式疑似 OCR 误识别：{oc[:40]}")
                needs_review = True

        questions.append({
            "number": num,
            "stem_blocks": stem_blocks,
            "options": options,
            "options_same_line": same_line,
            "warnings": warnings,
            "needs_review": needs_review,
        })
        prev_number = num

    return questions


def _extract_option_info(text: str, box: list[int]) -> dict[str, Any] | None:
    """检测文本是否为选项行，返回选项信息。公式内部的 A/B/C/D 不算选项标签。
    改进：支持选项标签缺失的情况（如以"= B"开头的选项A内容），
    以及 OCR 漏掉点号的情况（如 "A $...$"）。"""
    import re as _re

    # 先把公式内容替换为等长空格，避免公式内的 A/B/C/D 被误匹配
    masked = re.sub(r"\$\$.*?\$\$", lambda m: " " * len(m.group(0)), text, flags=re.S)
    masked = re.sub(r"\$[^$\n]+\$", lambda m: " " * len(m.group(0)), masked)

    # 匹配 A. xxx 或 A、xxx 格式
    opt_matches = list(_re.finditer(r"\b([A-D])\s*[.．、]\s*", masked))

    if not opt_matches:
        # 检查是否以 "= B" 或类似开头（选项 A 标签缺失的常见情况）
        first_line = text.split("\n")[0].strip()
        if _re.match(r"^[=＝]\s", first_line):
            content = text.strip()
            return {"options": [{"label": "A", "content": content}], "same_line": False}

        # OCR 漏掉点号的情况：行首或 display math 前的"A"后跟公式（如 "A $...$"）
        # 匹配模式：A 后跟 $ 或 \n$$
        no_dot_match = _re.match(r"^([A-D])\s*(\$|\$\$)", text.strip())
        if no_dot_match:
            label = no_dot_match.group(1)
            content = text.strip()[len(no_dot_match.group(0)):].strip()
            # 去掉开头的 $ 或 $$ 分隔符（content 已在原始文本中）
            return {"options": [{"label": label, "content": text.strip()}], "same_line": False}

        return None

    options = []
    for i, m in enumerate(opt_matches):
        label = m.group(1)
        start = m.end()
        end = opt_matches[i + 1].start() if i + 1 < len(opt_matches) else len(masked)
        content = masked[start:end].strip()
        # 在原始文本中提取对应内容
        orig_content = text[start:end].strip() if start < len(text) and end <= len(text) else content
        options.append({"label": label, "content": orig_content})

    return {"options": options, "same_line": len(options) > 1}


def _parse_stem_blocks_from_elements(stem_elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从题干元素中提取 stem_blocks，对公式内容做 LaTeX 归一化。"""
    from latex_normalizer import split_markdown
    blocks: list[dict[str, Any]] = []
    for elem in stem_elements:
        text = (elem.get("text") or "").strip()
        if not text:
            continue
        # 使用 split_markdown 拆分文本和公式
        for seg in split_markdown(text):
            if seg.kind == "inline_math":
                inner = seg.content[1:-1] if seg.content.startswith("$") and seg.content.endswith("$") else seg.content
                info = latex_normalizer.normalize_latex(inner.strip())
                if info.latex:
                    blocks.append({"type": "inline_math", "content": info.latex})
            elif seg.kind == "display_math":
                inner = seg.content[2:-2] if seg.content.startswith("$$") and seg.content.endswith("$$") else seg.content
                info = latex_normalizer.normalize_latex(inner.strip())
                if info.latex:
                    blocks.append({"type": "display_math", "content": info.latex})
            else:
                content = seg.content.strip()
                if content:
                    blocks.append({"type": "text", "content": content})
    return blocks


def _normalize_option_content(text: str) -> str:
    """对选项内容中的公式做 LaTeX 归一化，保留非公式文本不变。
    选项中的公式一律使用行内公式 $...$，绝不使用 $$...$$。
    同时处理无分隔符的原始 LaTeX（如从 display math 提取的选项内容）。
    处理 OCR 噪声如 ASB、S B 等。"""
    text = text.strip()
    if not text:
        return text

    # 如果文本中没有 $ 分隔符但包含 LaTeX 命令，说明是原始公式内容，需要包裹
    if "$" not in text:
        # 检测是否包含 LaTeX 命令（反斜杠开头）
        if "\\" in text:
            info = latex_normalizer.normalize_latex(text)
            if info.latex:
                # 一律使用行内公式，绝不使用 $$...$$
                return f"${info.latex}$"
            return text
        return text

    result: list[str] = []
    last_end = 0
    for m in re.finditer(r"\$\$.*?\$\$|\$[^$\n]+?\$", text, re.S):
        # 前面的普通文本
        plain = text[last_end:m.start()]
        # 清理 OCR 噪声（如 ASB、S B）
        plain = re.sub(r"\bASB\b", "", plain)
        plain = re.sub(r"\s+S\s+B\b", "", plain)
        result.append(plain)
        raw = m.group(0)
        if raw.startswith("$$"):
            inner = raw[2:-2].strip()
        else:
            inner = raw[1:-1].strip()
        info = latex_normalizer.normalize_latex(inner)
        if info.latex:
            result.append(f"${info.latex}$")  # 一律使用行内公式
        last_end = m.end()
    plain = text[last_end:]
    # 清理 OCR 噪声
    plain = re.sub(r"\bASB\b", "", plain)
    plain = re.sub(r"\s+S\s+B\b", "", plain)
    result.append(plain)
    return "".join(result)


def _extract_single_option(text: str) -> dict[str, Any] | None:
    """若文本只含一个选项标签（如 'A.A = B' 或 '$\boldsymbol{A} . ...$'），
    返回 {label, content}。支持标签被字体命令包装的情况。"""
    import re as _re
    text = text.strip()
    # 先去掉可能包裹的 $...$
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    # 去掉标签前的字体包装：\boldsymbol{c}、\mathbf{C}、\textit{C} 等
    text = _re.sub(
        r"^\\(?:boldsymbol|mathbf|textit|textbf|mathrm|mathsf|mathtt)\s*\{([A-Da-d])\}\s*[.．、]?\s*",
        r"\1. ",
        text,
    )
    # 兜底：仅去掉包装保留标签（无点号）
    text = _re.sub(
        r"^\\(?:boldsymbol|mathbf|textit|textbf|mathrm|mathsf|mathtt)\s*\{([A-Da-d])\}\s*",
        r"\1 ",
        text,
    )
    # 匹配单个标签
    m = _re.match(r"^\s*([A-Da-d])\s*[.．、]\s*(.*)$", text, _re.DOTALL)
    if m:
        content = m.group(2).strip()
        # 确保没有第二个标签
        if not _re.search(r"\b[A-Da-d]\s*[.．、]", content):
            return {"label": m.group(1).upper(), "content": content}
    return None


def _split_option_line_by_labels(text: str, box: list[int]) -> list[dict[str, Any]] | None:
    """将包含多个选项标签的文本按标签切分，返回 [{label, content, x}]。
    如果标签少于 2 个，返回 None。支持 \boldsymbol{A} . 这类包装标签。"""
    import re as _re
    # 先把 \boldsymbol{A} . 这类包装标签替换为裸标签 A.，便于定位
    working = text
    working = _re.sub(
        r"\\(?:boldsymbol|mathbf|textit|textbf|mathrm|mathsf|mathtt)\s*\{([A-Da-d])\}\s*[.．、]",
        r"\1.",
        working,
    )
    labels = list(_re.finditer(r"\b([A-Da-d])\s*[.．、]\s*", working))
    if len(labels) < 2:
        return None

    w = max(1, box[2] - box[0])
    results = []
    text_len = max(1, len(text))
    for i, m in enumerate(labels):
        label = m.group(1).upper()
        start = m.end()
        end = labels[i + 1].start() if i + 1 < len(labels) else len(text)
        content = text[start:end].strip()
        # 估算标签 x 位置（相对位置）
        x = box[0] + int(m.start() / text_len * w)
        results.append({"label": label, "content": content, "x": x})
    return results


def _cluster_candidates_by_y(
    candidates: list[dict[str, Any]], threshold: int = 40
) -> list[list[dict[str, Any]]]:
    """按 y 坐标将候选选项聚类成选项行。"""
    if not candidates:
        return []
    sorted_cands = sorted(candidates, key=lambda c: c["y"])
    rows: list[list[dict[str, Any]]] = [[sorted_cands[0]]]
    for cand in sorted_cands[1:]:
        last_y = sum(c["y"] for c in rows[-1]) / len(rows[-1])
        if abs(cand["y"] - last_y) <= threshold:
            rows[-1].append(cand)
        else:
            rows.append([cand])
    return rows


def _line_looks_like_options(line: list[dict[str, Any]]) -> bool:
    """判断一行是否主要由选项组成。"""
    import re as _re
    if not line:
        return False
    texts: list[str] = []
    for elem in line:
        text = (elem.get("text") or "").strip()
        if text and text != "$$":
            texts.append(text)
    if not texts:
        return False
    # 屏蔽行内公式后检测选项标签
    masked_texts = []
    for t in texts:
        masked = _re.sub(r"\$\$.*?\$\$", lambda m: " " * len(m.group(0)), t, flags=_re.S)
        masked = _re.sub(r"\$[^$\n]+?\$", lambda m: " " * len(m.group(0)), masked)
        masked_texts.append(masked)
    all_masked = " ".join(masked_texts)
    labels = list(_re.finditer(r"\b[A-Da-d]\s*[.．、]\s*", all_masked))
    if len(labels) >= 2:
        return True
    # 单行内多个元素都含单个选项标签（可能分散在不同元素）
    single_label_count = sum(
        1 for m in (_re.search(r"\b[A-Da-d]\s*[.．、]\s*", mt) for mt in masked_texts)
        if m
    )
    return single_label_count >= 2


def _parse_options_from_elements(option_elements: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """从选项元素中基于坐标解析选项列表。返回 (options, same_line)。
    优先使用 RapidOCR 小框精确位置，对 Pix2Text 大框按标签切分。
    每个选项的 content 使用行内公式 $...$，绝不使用 $$...$$。"""
    import re as _re
    from question_parser import _split_array_options as split_array

    candidates: list[dict[str, Any]] = []

    for elem in option_elements:
        text = (elem.get("text") or "").strip()
        if not text:
            continue
        box = elem.get("box", [0, 0, 0, 0])
        if len(box) < 4:
            box = [0, 0, 0, 0]
        y_center = (box[1] + box[3]) / 2
        width = box[2] - box[0]

        # 选项 A 标签缺失：内容以 "= B" 等开头
        if _re.match(r"^[=＝]\s*[A-Da-d]", text):
            content = text.lstrip("=＝").strip()
            candidates.append({
                "label": "A",
                "content": content,
                "x": box[0],
                "y": y_center,
            })
            continue

        # array 环境直接拆分（同一行多选项）
        array_opts = split_array(text)
        if array_opts:
            n = len(array_opts)
            for idx, opt in enumerate(array_opts):
                x = box[0] + int(idx / max(1, n) * width)
                candidates.append({
                    "label": opt.label,
                    "content": opt.content,
                    "x": x,
                    "y": y_center,
                })
            continue

        # 小框精确文本（如 RapidOCR 识别的 "A.A = B"）
        single = _extract_single_option(text)
        if single and width < 350:
            candidates.append({
                "label": single["label"],
                "content": single["content"],
                "x": box[0],
                "y": y_center,
            })
            continue

        # 大框包含多个选项标签（如 Pix2Text 整行公式）
        multi = _split_option_line_by_labels(text, box)
        if multi:
            for opt in multi:
                candidates.append({
                    "label": opt["label"],
                    "content": opt["content"],
                    "x": opt["x"],
                    "y": y_center,
                })
            continue

        # 兜底：单个标签
        single = _extract_single_option(text)
        if single:
            candidates.append({
                "label": single["label"],
                "content": single["content"],
                "x": box[0],
                "y": y_center,
            })

    # 按 y 坐标聚类成行
    rows = _cluster_candidates_by_y(candidates, threshold=50)

    all_options: list[dict[str, Any]] = []
    same_line = False
    for row in rows:
        if len(row) >= 2:
            same_line = True
        # 每行按 x 坐标排序
        row.sort(key=lambda c: c["x"])
        seen = set()
        for cand in row:
            label = cand["label"]
            if label in seen:
                continue
            seen.add(label)
            content = _normalize_option_content(cand["content"])
            # 清理 OCR 噪声后的空内容
            content = re.sub(r"\bASB\b", "", content).strip()
            content = re.sub(r"\s+S\s+B\b", "", content).strip()
            content = re.sub(r"^[A-Da-d]\s*[.．、]?\s*$", "", content).strip()
            if not content:
                continue
            all_options.append({"label": label, "content": content})

    # 如果没有聚类出多选项行，但所有选项 y 坐标接近，也标记为 same_line
    if len(all_options) == 4 and not same_line:
        y_positions = [c["y"] for c in candidates]
        if y_positions and max(y_positions) - min(y_positions) < 60:
            same_line = True

    return all_options, same_line


def _run_ocr(
    job_id: str,
    input_pdf: Path,
    output_dir: Path,
    resized_shape: int,
    page_count: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """进程内逐页识别，返回元素列表和资源目录列表。"""
    if os.getenv("FORMULA_OCR_TEST_MODE") == "1":
        output_dir.mkdir(parents=True, exist_ok=True)
        sample = (
            "# 本地公式 OCR 测试\n\n"
            "1. 已知集合 $\\textit{\\textbf{C}} . \\textit{\\textbf{B}} \\subsetneq \\textit{\\textbf{A}}$，"
            "且 $N = \\{x|x>0\\}$，求 $n/2$。\n\n"
            "$$ \\textit{\\textbf{C}} . \\textit{\\textbf{B}} \\subsetneq \\textit{\\textbf{A}} $$\n\n"
            "A. 1 B. 2 C. 3 D. 4\n\n"
            "2. 设集合 $A=\\{0,-a\\}$，$B=\\{1,a-2,2a-2\\}$，若 $A\\subseteq B$，则 $a=(\\quad)$。\n\n"
            "A. 1    B. 2    C. 3    D. 4\n\n"
            "3. 二次方程的求根公式：\n\n"
            "$$x=\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}$$\n\n"
            "这是测试模式生成的内容，用于验证 DOCX 和原生公式转换。\n"
        )
        (output_dir / "result.md").write_text(sample, encoding="utf-8")
        time.sleep(0.3)
        return [], ["test mode"]

    engine = _get_p2t_engine()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    all_elements: list[dict[str, Any]] = []
    resource_dirs: list[str] = []

    for index in range(page_count):
        elapsed = int(time.time() - started)
        _set_job(
            job_id,
            status="processing",
            stage="ocr",
            progress=25 + int(55 * index / max(page_count, 1)),
            message=(
                f"正在识别第 {index + 1}/{page_count} 页"
                f"（已运行 {elapsed // 60} 分 {elapsed % 60} 秒）。CPU 识别较慢，请保持窗口开启。"
            ),
        )
        page_dir = output_dir / f"page_{index + 1:04d}"
        page_dir.mkdir(parents=True, exist_ok=True)
        doc = engine.recognize_pdf(
            str(input_pdf),
            pdf_number=index,
            page_numbers=[index],
            resized_shape=resized_shape,
            auto_line_break=False,
        )
        doc.to_markdown(str(page_dir))

        # 提取元素级数据（含坐标）
        page_elements = _extract_elements_from_p2t_doc(doc, index)
        all_elements.extend(page_elements)

        resource_dirs.append(str(page_dir.resolve()))

    # 保存原始 OCR 结构化数据
    raw_ocr_path = output_dir / "raw_ocr.json"
    import json
    raw_ocr_path.write_text(
        json.dumps({"page_count": page_count, "elements": all_elements}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    return all_elements, resource_dirs


def _save_page_images(input_pdf: Path, output_dir: Path, dpi: int = 150) -> list[Path]:
    """把输入 PDF 的每一页渲染为 PNG，供网页原图对照使用。"""
    try:
        import fitz
    except ImportError:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    doc = fitz.open(str(input_pdf))
    for index in range(len(doc)):
        page = doc.load_page(index)
        pix = page.get_pixmap(dpi=dpi)
        path = output_dir / f"page_{index + 1:04d}.png"
        pix.save(str(path))
        paths.append(path)
    doc.close()
    return paths


def _collect_markdown(output_dir: Path) -> tuple[str, list[Path]]:
    candidates = [
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".mmd"}
    ]
    candidates.sort(key=lambda path: _natural_key(str(path.relative_to(output_dir))))
    if not candidates:
        raise RuntimeError("识别已经结束，但没有找到 Markdown 结果文件。")

    chunks: list[str] = []
    resource_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for index, path in enumerate(candidates):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        if index:
            chunks.append("\n\n---\n\n")
        chunks.append(text)
        resolved_parent = path.parent.resolve()
        if resolved_parent not in seen_dirs:
            resource_dirs.append(resolved_parent)
            seen_dirs.add(resolved_parent)

    combined = "".join(chunks).strip() + "\n"
    if not combined.strip():
        raise RuntimeError("识别结果为空，请换一张更清晰的图片后重试。")
    return combined, resource_dirs


def _pandoc_can_convert_math(latex: str, display: bool = False) -> bool:
    """用 Pandoc 快速测试一段 LaTeX 能否成功转换为 OMML（docx）。"""
    import tempfile
    import zipfile

    if not latex or not latex.strip():
        return False

    try:
        import pypandoc
    except ImportError:
        return True  # 没有 Pandoc 时默认通过

    delim = "$$" if display else "$"
    md = f"x {delim}{latex}{delim}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "test.docx"
        try:
            pypandoc.convert_text(
                md,
                to="docx",
                format="markdown+tex_math_dollars+raw_tex",
                outputfile=str(tmp_path),
                extra_args=["--standalone", "--wrap=none"],
            )
        except Exception:  # noqa: BLE001
            return False
        if not tmp_path.exists():
            return False
        try:
            with zipfile.ZipFile(tmp_path) as z:
                doc_xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            return False
        if "<m:oMath" not in doc_xml:
            return False
        # 检查 OMML 之外的文本节点是否有 LaTeX 残留
        math_free = re.sub(r"<m:oMathPara>.*?</m:oMathPara>", "", doc_xml, flags=re.S)
        math_free = re.sub(r"<m:oMath>.*?</m:oMath>", "", math_free, flags=re.S)
        text_nodes = " ".join(re.findall(r"<w:t[^>]*>([^<]+)</w:t>", math_free))
        for bad in (
            "$$", r"\textit", r"\textbf", r"\frac", r"\subseteq", r"\subsetneq",
            r"\mathcal", r"\mathbf", r"\mathrm", r"\boxed", r"\sqcup",
            r"\begin{", r"\end{", r"\left", r"\right", r"\sqrt", r"\int",
            r"\sum", r"\prod", r"\alpha", r"\beta", r"\gamma", r"\infty",
            r"\pm", r"\times", r"\cdot", r"\neq", r"\leq", r"\geq",
            r"\boldsymbol", r"\not\subseteq", r"\cal", r"\mathbb",
        ):
            if bad in text_nodes:
                return False
        # 检查 ^ 和 _ 后有花括号（LaTeX 上下标残留）
        if re.search(r"[\^_]\{", text_nodes):
            return False
        return True


_MATH_RE = re.compile(r"\$\$[^\$\s].*?\$\$|\$[^\$\s\n][^\$\n]*?\$", re.S)


def _is_display_math_options(text: str) -> tuple[list[dict[str, Any]], bool] | None:
    """检测文本是否包含 display math 块中的选项内容。
    如：$$5 . 6 . 6 D .-6$$ 或 $$B . A \subsetneqq B$$ 等。
    支持一个元素包含多个 display math 选项块，以及大小写不敏感的标签。"""
    if not text or "$$" not in text:
        return None

    # 提取所有 display math 块
    dm_blocks = list(re.finditer(r"\$\$(.*?)\$\$", text, re.S))
    if not dm_blocks:
        return None

    options = []
    for dm_match in dm_blocks:
        inner = dm_match.group(1).strip()
        # 先做 LaTeX 归一化
        info = latex_normalizer.normalize_latex(inner)
        inner = info.latex if info.latex else inner
        # 检查是否包含选项标签（大小写不敏感）
        opt_matches = list(re.finditer(r"\b([A-Da-d])\s*[.．、]\s*", inner))
        if opt_matches:
            for i, m in enumerate(opt_matches):
                label = m.group(1).upper()
                start = m.end()
                end = opt_matches[i + 1].start() if i + 1 < len(opt_matches) else len(inner)
                content = _normalize_option_content(inner[start:end].strip())
                options.append({"label": label, "content": content})

    if not options:
        # 检查非 display math 部分是否有选项标签
        non_dm = text
        for dm_match in dm_blocks:
            non_dm = non_dm.replace(dm_match.group(0), " " * len(dm_match.group(0)))
        # 屏蔽行内公式
        masked = re.sub(r"\$[^$\n]+\$", lambda m: " " * len(m.group(0)), non_dm)
        if re.search(r"\b[A-D]\s*[.．、]", masked):
            return None  # 非 display math 选项，由 _extract_option_info 处理

        return None

    return options, len(options) > 1


def _chinese_garbled_ratio(text: str) -> float:
    """检测中文文本中疑似乱码的比例。返回 0.0（无乱码）到 1.0（全乱码）。"""
    if not text:
        return 0.0
    # 提取所有非公式、非 Markdown 的纯文本
    pure_text = re.sub(r'\$\$.*?\$\$', '', text, flags=re.S)
    pure_text = re.sub(r'\$[^$\n]+?\$', '', pure_text)
    pure_text = re.sub(r'[#*\-\[\]\(\)\d\s\.\,\;\:\!\?\/\\\|\>\<\=\+\-\@\&\^\%\~]', '', pure_text)
    pure_text = pure_text.strip()
    if not pure_text:
        return 0.0
    # 计算中文字符和疑似乱码字符的比例
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', pure_text))
    # 可疑字符：Latin 字母出现在中文上下文中
    suspicious_latin = len(re.findall(r'[a-zA-Z]{2,}', pure_text))
    total = len(pure_text)
    if total == 0:
        return 0.0
    # 如果中文很少但 Latin 很多，说明可能乱码
    if chinese_chars < total * 0.1 and suspicious_latin > total * 0.3:
        return 0.8
    # 如果中文占比很低（< 20%），可能是乱码
    if chinese_chars < total * 0.2:
        return 0.5
    # 可疑 Latin 比例
    return min(suspicious_latin / max(total, 1), 1.0)


def _final_markdown_cleanup(markdown: str) -> str:
    """在 Pandoc 转换前做最终清洗，确保格式正确。"""
    # 1. 确保公式后跟数字/字母时有空格（避免 Pandoc 解析失败）
    #    $...$4. → $...$ 4.
    md = re.sub(r"(\$)(\d)", r"\1 \2", markdown)
    md = re.sub(r"(\$\$)(\d)", r"\1 \2", md)
    # 2. 清理公式后紧跟中文（无空格），加空格
    md = re.sub(r"(\$)([\u4e00-\u9fff])", r"\1 \2", md)
    md = re.sub(r"(\$\$)([\u4e00-\u9fff])", r"\1 \2", md)
    # 3. 清理可能残留的空 $$ 块以及只含 $$ 的孤立行
    md = re.sub(r"\$\$\s*\$\$", "", md)
    md = re.sub(r"(^|\n)\s*\$\$\s*(?=\n|$)", r"\1", md)
    # 4. 清理连续 3 个以上空行
    md = re.sub(r"\n{3,}", "\n\n", md)
    # 5. 移除任何残留的 [公式需校对] 标记
    md = re.sub(r"\[公式需校对\]", "", md)
    md = re.sub(r"\[公式待校对\]", "", md)
    md = re.sub(r"公式需校对", "", md)
    # 6. 确保 display math 前后有空行
    md = re.sub(r"([^\n])\n?\$\$", r"\1\n\n$$", md)
    md = re.sub(r"\$\$\n?([^\n])", r"$$\n\n\1", md)
    # 6.5 防止相邻行内公式粘连成 display math：$...$$...$ → $...$ $...$
    # (?<!\$) 排除 display math 左侧，(?!\$) 排除 display math 右侧
    md = re.sub(r"(?<!\$)\$(?=\$(?!\$))", "$ ", md)
    # 7. 移除只包含无意义标点/乱码的行（如只剩 "{ "、"}"、"," 等）
    def _clean_garbled_line(match: re.Match) -> str:
        line = match.group(0)
        stripped = line.strip()
        if not stripped or re.fullmatch(r"[\{\}\[\]\(\)\,\.\;\:\!\?\s\$]+", stripped):
            return "\n"
        return line
    md = re.sub(r"(?<=\n)[^\n]+(?=\n)", _clean_garbled_line, md)
    # 8. 清理连续空行
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip() + "\n"


def _sanitize_unconvertible_math(markdown: str, formulas: list[latex_normalizer.FormulaInfo]) -> tuple[str, list[str]]:
    """
    对所有公式预检 Pandoc 转换能力；确认无法转换的公式直接移除，
    避免残留原始 LaTeX 到 DOCX 文本节点。
    返回 (清洗后的 markdown, 替换记录列表)。
    绝不写入 [公式需校对] 或 [公式待校对]。
    """
    warnings: list[str] = []

    def repl(match: re.Match) -> str:
        original = match.group(0)
        display = original.startswith("$$")
        inner = original[2:-2].strip() if display else original[1:-1].strip()
        if not inner:
            return ""
        # 先用 latex_normalizer 清洗
        info = latex_normalizer.normalize_latex(inner)
        if not info.latex:
            warnings.append(f"公式清洗后为空，已移除：{inner[:60]}")
            return ""
        if info.warnings:
            warnings.extend(info.warnings)
        # 测试 Pandoc 是否能转成 OMML
        if not _pandoc_can_convert_math(info.latex, display=display):
            warnings.append(f"公式无法被 Pandoc 转换为 OMML，已移除：{info.latex[:60]}")
            return ""
        delim = "$$" if display else "$"
        return f"{delim}{info.latex}{delim}"

    cleaned = _MATH_RE.sub(repl, markdown)

    # 清理残留的空 $$/$ 块和孤立分隔符
    cleaned = re.sub(r"\$\$\s*\$\$", "", cleaned)
    cleaned = re.sub(r"(^|\n)\s*\$\$\s*(?=\n|$)", r"\1", cleaned)
    cleaned = re.sub(r"(^|\n)\s*\$\s*(?=\n|$)", r"\1", cleaned)
    # 清理公式后紧跟数字/字母导致 Pandoc 解析失败的情况
    cleaned = re.sub(r"(\$)(\d)", r"\1 \2", cleaned)
    cleaned = re.sub(r"(\$\$)(\d)", r"\1 \2", cleaned)

    # 移除仍残留在普通文本中的孤立 $ 符号（未配对的公式分隔符），避免进入 DOCX 文本节点。
    # 注意：只替换未被 _MATH_RE 匹配到的 $，不能破坏已成功保留的 $...$ 公式对。
    cleaned = _remove_stray_dollar_residue(cleaned, warnings)

    return cleaned, warnings


def _remove_stray_dollar_residue(text: str, warnings: list[str]) -> str:
    """
    移除未配对的 $ 符号及其附带的 LaTeX 残片，避免它们以普通文本进入 DOCX。

    策略：
    1. 找出所有未被 _MATH_RE 匹配到的 $ 位置。
    2. 对每个孤立 $，向左扩展：若该片段内含有 \command 形式的 LaTeX 命令，
       则把从扩展起点到 $ 的整段残片删除；否则仅将 $ 替换为空格。
    3. 重复处理直到没有新的孤立 $（删除片段后可能产生新的孤立 $）。
    """
    import re as _re

    def _find_stray_positions(s: str) -> list[int]:
        positions = [m.start() for m in _re.finditer(r"\$", s)]
        matched: set[int] = set()
        for m in _MATH_RE.finditer(s):
            matched.update(range(m.start(), m.end()))
        return [p for p in positions if p not in matched]

    def _latex_command_backward(s: str, end_pos: int) -> tuple[int, bool]:
        """
        从 end_pos（$ 的位置）向左扩展，返回 (start_pos, has_latex_command)。
        扩展规则：只吞并 LaTeX 语法片段（\word、{...}、数字、空格、常用数学符号）。
        遇到中文字符、行首、或明显非数学的普通文本时停止。
        """
        i = end_pos - 1
        has_command = False
        in_brace = 0
        # 允许的“数学残片”字符集合
        math_chars = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ{}[]()+-*/=<>.,:;!?'\\_%|&@^~#\"")
        while i >= 0:
            ch = s[i]
            # 中文字符：立即停止
            if "\u4e00" <= ch <= "\u9fff":
                break
            # 换行：停止（不要跨行吞并）
            if ch == "\n":
                break
            # 如果当前处于 brace 内，允许更多字符
            if in_brace > 0:
                if ch == "{":
                    in_brace -= 1
                elif ch == "}":
                    in_brace += 1
                i -= 1
                continue
            # 不在 brace 内：只吞并数学相关字符
            if ch in math_chars:
                if ch == "}":
                    in_brace += 1
                i -= 1
                continue
            # 空格：允许，但如果在吞并一个命令后立即遇到空格，继续尝试看后面是否还有命令
            if ch.isspace():
                i -= 1
                continue
            # 其他字符停止
            break

        # 检查被吞并的片段是否包含反斜杠命令
        segment = s[i + 1:end_pos + 1]
        has_command = bool(_re.search(r"\\[A-Za-z]+", segment))
        return i + 1, has_command

    cleaned = text
    for _ in range(5):  # 最多迭代 5 次，防止意外循环
        stray_positions = _find_stray_positions(cleaned)
        if not stray_positions:
            break

        # 从后往前处理，避免删除后影响前面的位置
        chars = list(cleaned)
        removed_positions: set[int] = set()
        for pos in sorted(stray_positions, reverse=True):
            if pos in removed_positions:
                continue
            start, has_command = _latex_command_backward(cleaned, pos)
            if has_command and start < pos:
                # 删除从 start 到 pos（含 $）的 LaTeX 残片
                for i in range(start, pos + 1):
                    removed_positions.add(i)
                    chars[i] = ""
            else:
                # 仅将 $ 替换为空格
                chars[pos] = " "
        new_cleaned = "".join(chars)
        if new_cleaned == cleaned:
            break
        cleaned = new_cleaned
        warnings.append(f"发现并清理 {len(stray_positions)} 个未配对的公式分隔符 '$'")

    return cleaned


def _markdown_to_docx(
    markdown_path: Path,
    docx_path: Path,
    resource_dirs: Iterable[Path],
    verify: bool = True,
    reference_docx: Path | None = None,
    formulas: list[latex_normalizer.FormulaInfo] | None = None,
) -> dict[str, Any]:
    try:
        import pypandoc
    except ImportError as exc:
        raise RuntimeError("缺少 Pandoc 转换组件，请重新运行 start.bat 完成安装。") from exc

    resource_paths = [str(markdown_path.parent.resolve())]
    for directory in resource_dirs:
        resolved = str(Path(directory).resolve())
        if resolved not in resource_paths:
            resource_paths.append(resolved)

    PANDOC_INPUT_FORMAT = "markdown+tex_math_dollars+raw_tex+pipe_tables+fenced_divs"
    extra_args = [
        "--standalone",
        "--wrap=none",
        "--metadata=lang:zh-CN",
        f"--resource-path={os.pathsep.join(resource_paths)}",
    ]
    if reference_docx and reference_docx.exists():
        extra_args.append(f"--reference-doc={reference_docx}")

    # 读入 markdown，先做 LaTeX 归一化
    original_md = markdown_path.read_text(encoding="utf-8")
    normalized = latex_normalizer.normalize_markdown(original_md)

    # 预检并清洗无法转换的公式，避免残留原始 LaTeX 到 DOCX 文本节点
    sanitized_md, sanitize_warnings = _sanitize_unconvertible_math(normalized.text, normalized.formulas)
    # 最终清洗：确保 markdown 格式正确
    sanitized_md = _final_markdown_cleanup(sanitized_md)

    # 如果清洗后的内容与原始输入不同，写入独立的 sanitized 文件供 Pandoc 使用，
    # 绝不应覆盖原始 markdown（如 structured.md），否则会导致中间文件不可核对。
    convert_md_path = markdown_path
    if sanitized_md != original_md:
        convert_md_path = markdown_path.with_suffix(".sanitized.md")
        convert_md_path.write_text(sanitized_md, encoding="utf-8")

    # 重新统计实际参与转换的公式数量（sanitize 可能移除部分公式）
    local_formulas = []
    for m in _MATH_RE.finditer(sanitized_md):
        inner = m.group(0)[2:-2].strip() if m.group(0).startswith("$$") else m.group(0)[1:-1].strip()
        if inner:
            local_formulas.append(latex_normalizer.normalize_latex(inner))

    try:
        pypandoc.convert_file(
            str(convert_md_path),
            to="docx",
            format="markdown+tex_math_dollars+raw_tex+pipe_tables+fenced_divs",
            outputfile=str(docx_path),
            extra_args=extra_args,
        )
    except OSError as exc:
        raise RuntimeError("Pandoc 未能启动，请重新运行 start.bat 修复转换组件。") from exc
    except RuntimeError as exc:
        raise RuntimeError(f"生成 DOCX 失败：{exc}") from exc

    if not docx_path.exists() or docx_path.stat().st_size < 1000:
        raise RuntimeError("DOCX 文件生成失败或文件为空。")

    # 修复 WPS 字体提示
    patch_docx_for_wps(docx_path)

    info: dict[str, Any] = {
        "size": docx_path.stat().st_size,
        "pandoc_input_format": PANDOC_INPUT_FORMAT,
        "reference_docx": str(reference_docx) if reference_docx and reference_docx.exists() else None,
        "sanitize_warnings": sanitize_warnings,
    }

    if verify:
        info["has_omml"] = docx_contains_omml(docx_path)
        info["has_raw_latex"] = docx_contains_raw_latex(docx_path)

        # 严格文本节点验证
        text_passed, text_issues = validate_docx_text_nodes(docx_path)
        info["text_validation"] = {"passed": text_passed, "issues": text_issues}
        if not text_passed:
            info["has_raw_latex"] = True  # 标记为有残留

        # 公式数量验证：使用归一化后的公式列表
        formula_count = len(local_formulas)
        if formula_count > 0:
            omml_ok, omml_msg = docx_has_omml_for_all_formulas(docx_path, formula_count)
            info["omml_coverage"] = {"ok": omml_ok, "message": omml_msg}
            if not omml_ok:
                info["has_raw_latex"] = True

        # 如果有 sanitize 警告（公式无法转换），标记为有残留
        if sanitize_warnings:
            info["has_raw_latex"] = True
            if "sanitize_warnings" not in info:
                info["sanitize_warnings"] = sanitize_warnings

        # 检查是否有公式需要校对（needs_review）
        needs_review = any(f.needs_review for f in local_formulas)
        info["needs_review"] = needs_review
        if needs_review:
            info["has_raw_latex"] = True  # 有未校对公式，阻止导出

    return info


def _model_progress(job_id: str):
    """把 model_manager 的下载进度映射到任务状态（5% ~ 22% 区间）。"""

    def _cb(stage: str, info: dict[str, Any]) -> None:
        if stage == "model_start":
            _set_job(
                job_id,
                status="processing",
                stage="model",
                progress=6,
                message=f"正在下载模型：{info.get('model')}……",
            )
        elif stage == "downloading":
            done = float(info.get("done") or 0)
            total = float(info.get("total") or 0)
            done_mb = done / 1048576
            if total:
                total_mb = total / 1048576
                pct = 6 + min(14, 14 * done / max(total, 1))
                message = f"正在下载模型：{info.get('model')}（{done_mb:.1f}/{total_mb:.1f} MB）"
            else:
                pct = 8
                message = f"正在下载模型：{info.get('model')}（已下载 {done_mb:.1f} MB）"
            _set_job(job_id, status="processing", stage="model",
                     progress=round(pct, 1), message=message)

    return _cb


def _process_job(
    job_id: str,
    uploaded: list[tuple[str, bytes]],
    quality: str,
) -> None:
    job_work = WORK_DIR / job_id
    job_work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        _set_job(job_id, status="processing", stage="env", progress=2,
                 message="正在检查运行环境……")

        # 1) 模型预检
        _set_job(job_id, status="processing", stage="model", progress=4,
                 message="正在检查本地模型……")
        model_manager.ensure_models(_model_progress(job_id))

        # 2) 整理上传文件
        _set_job(job_id, status="processing", stage="convert", progress=22,
                 message="正在整理图片和 PDF 页序……")
        input_pdf = job_work / "input.pdf"
        page_count = _combine_uploads(uploaded, input_pdf)
        _set_job(job_id, page_count=page_count, stage="ocr", progress=24,
                 message=f"已整理 {page_count} 页，正在加载 Pix2Text 引擎……")

        # 3) 本地识别：优先使用混合 OCR（PaddleOCR 中文 + Pix2Text 公式）
        output_dir = job_work / "pix2text_output"
        page_images_dir = job_work / "page_images"
        resized_shape = QUALITY_MAP.get(quality, QUALITY_MAP["balanced"])
        resource_dirs: list[Path] = []

        # 渲染原图对照所需的页面图片
        _set_job(job_id, stage="images", progress=25, message="正在生成原图对照页面……")
        page_image_paths = _save_page_images(input_pdf, page_images_dir)

        # 优先使用混合 OCR（PaddleOCR 中文 + Pix2Text 公式）
        _set_job(job_id, stage="hybrid_ocr", progress=30, message="正在加载混合 OCR 引擎（PaddleOCR 中文 + Pix2Text 公式）……")
        all_elements: list[dict[str, Any]] = []
        hybrid_used = False
        try:
            orig_img = Image.open(io.BytesIO(uploaded[0][1]))
            # 图片预处理
            _set_job(job_id, stage="preprocess", progress=35, message="正在预处理图片（去黑边、屏蔽人物区域）……")
            processed_img = preprocess_image(orig_img)
            hybrid_elements = hybrid_ocr_with_preprocessing(orig_img)
            if hybrid_elements:
                all_elements = hybrid_elements
                hybrid_used = True
                _set_job(job_id, progress=70, message="混合 OCR 识别完成。")
        except Exception as exc:
            print(f"混合 OCR 失败，回退到 Pix2Text: {exc}")

        # 如果混合 OCR 无结果，回退到 Pix2Text
        if not hybrid_used:
            _set_job(job_id, stage="ocr", progress=40, message="混合 OCR 无结果，回退到 Pix2Text 识别……")
            all_elements, resource_dirs_str = _run_ocr(job_id, input_pdf, output_dir, resized_shape, page_count)
            resource_dirs = [Path(d) for d in resource_dirs_str]

        # 清理输入 PDF（隐私）
        input_pdf.unlink(missing_ok=True)

        # 从元素生成原始 Markdown（按坐标排序）
        _set_job(job_id, stage="merge", progress=80, message="正在合并识别结果……")
        raw_markdown = _elements_to_markdown(all_elements)
        if not resource_dirs:
            resource_dirs = [output_dir]

        _set_job(job_id, stage="clean", progress=85, message="正在清洗 LaTeX 公式……")
        normalized = latex_normalizer.normalize_markdown(raw_markdown)
        clean_markdown = normalized.text
        clean_warnings = normalized.warnings
        all_formulas = normalized.formulas

        # 检查是否有公式需要校对
        needs_review_count = sum(1 for f in all_formulas if f.needs_review)
        if needs_review_count > 0:
            clean_warnings.append(f"共 {needs_review_count} 个公式需要校对，请在校对页面确认后导出正式文档。")

        # 基于坐标的题目结构化解析
        _set_job(job_id, stage="struct", progress=88, message="正在基于坐标解析题目结构……")
        try:
            questions_dicts = _parse_questions_from_elements(all_elements)

            # 标记需要校对的题目
            formula_idx = 0
            for qd in questions_dicts:
                for b in qd["stem_blocks"]:
                    if b["type"] in ("inline_math", "display_math"):
                        if formula_idx < len(all_formulas) and all_formulas[formula_idx].needs_review:
                            qd["needs_review"] = True
                        formula_idx += 1

            # 转换为 question_parser.Question 对象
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

            structured_markdown = question_parser.questions_to_markdown(questions)
        except Exception as exc:  # noqa: BLE001
            # 回退到文本解析
            try:
                questions = question_parser.parse_questions(clean_markdown)
                structured_markdown = question_parser.questions_to_markdown(questions)
            except Exception:
                structured_markdown = clean_markdown
                questions = []
                clean_warnings.append(f"题目结构化失败，已回退到清洗文本：{exc}")

        # 最终清洗：确保 markdown 格式正确
        structured_markdown = _final_markdown_cleanup(structured_markdown)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        display_stem = _safe_stem(uploaded[0][0])
        internal_stem = f"{job_id}_{timestamp}"
        raw_md_path = RESULT_DIR / f"{internal_stem}_raw.md"
        clean_md_path = RESULT_DIR / f"{internal_stem}_clean.md"
        md_path = RESULT_DIR / f"{internal_stem}.md"
        docx_path = RESULT_DIR / f"{internal_stem}.docx"
        preview_path = RESULT_DIR / f"{internal_stem}_preview.html"
        document_xml_path = RESULT_DIR / f"{internal_stem}_document.xml"
        raw_ocr_json_path = RESULT_DIR / f"{internal_stem}_raw_ocr.json"
        conversion_log_path = RESULT_DIR / f"{internal_stem}_conversion_log.txt"
        raw_md_path.write_text(raw_markdown, encoding="utf-8")
        clean_md_path.write_text(clean_markdown, encoding="utf-8")
        md_path.write_text(structured_markdown, encoding="utf-8")

        # 把 Pix2Text 原始结构化数据复制到结果目录
        pix2text_raw_json = output_dir / "raw_ocr.json"
        if pix2text_raw_json.exists():
            shutil.copy2(str(pix2text_raw_json), str(raw_ocr_json_path))

        _set_job(job_id, stage="docx", progress=93,
                 message="正在把 LaTeX 公式转换为 WPS/Word 原生公式（DOCX）……")
        docx_info = _markdown_to_docx(
            md_path, docx_path, resource_dirs,
            reference_docx=REFERENCE_DOCX, formulas=all_formulas,
        )

        # 解包 document.xml 供验收
        try:
            extract_document_xml(docx_path, document_xml_path)
        except Exception as exc:  # noqa: BLE001
            document_xml_path.write_text(f"<error>{exc}</error>", encoding="utf-8")

        _set_job(job_id, stage="preview", progress=97, message="正在生成网页预览……")
        try:
            generate_html_preview(structured_markdown, preview_path, resource_dirs)
        except Exception as exc:  # noqa: BLE001
            preview_path.write_text(f"<p>预览生成失败：{exc}</p>", encoding="utf-8")

        all_warnings = list(dict.fromkeys(clean_warnings + [w for q in questions for w in q.warnings]))

        # 严格的 DOCX 验收
        docx_export_blocked = False
        if docx_info.get("has_raw_latex"):
            all_warnings.append("DOCX 中仍存在未转换的 LaTeX 命令，请在校对界面检查公式后重新生成。")
            docx_export_blocked = True
        text_val = docx_info.get("text_validation", {})
        if not text_val.get("passed", True):
            all_warnings.append("DOCX 文本节点验证失败，发现 LaTeX 残留。")
            docx_export_blocked = True
        if needs_review_count > 0:
            all_warnings.append(f"共 {needs_review_count} 个公式需要校对，默认禁止导出正式 DOCX。请在校对页面逐题确认后重新生成。")
            docx_export_blocked = True
        if docx_info.get("needs_review"):
            docx_export_blocked = True

        # 写入转换日志
        write_conversion_log(
            conversion_log_path,
            pandoc_input_format=docx_info.get("pandoc_input_format", "unknown"),
            docx_info=docx_info,
            warnings=all_warnings,
            raw_md_path=raw_md_path,
            clean_md_path=clean_md_path,
            structured_md_path=md_path,
            docx_path=docx_path,
            preview_path=preview_path,
        )

        elapsed = int(time.time() - started)
        _set_job(
            job_id,
            status="completed",
            stage="done",
            progress=100,
            message=f"识别完成（用时 {elapsed // 60} 分 {elapsed % 60} 秒）。请先校对再导出正式文档。",
            docx_path=str(docx_path),
            md_path=str(md_path),
            raw_md_path=str(raw_md_path),
            clean_md_path=str(clean_md_path),
            preview_path=str(preview_path),
            document_xml_path=str(document_xml_path),
            raw_ocr_json_path=str(raw_ocr_json_path),
            conversion_log_path=str(conversion_log_path),
            docx_name=f"{display_stem}_本地公式识别_{timestamp}.docx",
            md_name=f"{display_stem}_校对文本_{timestamp}.md",
            raw_md_name=f"{display_stem}_原始识别_{timestamp}.md",
            clean_md_name=f"{display_stem}_清洗后_{timestamp}.md",
            preview_name=f"{display_stem}_预览_{timestamp}.html",
            document_xml_name=f"{display_stem}_document.xml_{timestamp}.xml",
            raw_ocr_json_name=f"{display_stem}_raw_ocr_{timestamp}.json",
            conversion_log_name=f"{display_stem}_conversion_log_{timestamp}.txt",
            resource_dirs=[str(path) for path in resource_dirs],
            page_images=[str(p.relative_to(BASE_DIR).as_posix()) for p in page_image_paths],
            page_count=page_count,
            questions=[q.to_dict() for q in questions],
            docx_info=docx_info,
            warnings=all_warnings,
            needs_review_count=needs_review_count,
            docx_export_blocked=docx_export_blocked,
            formulas=[{"latex": f.latex, "needs_review": f.needs_review, "warnings": f.warnings} for f in all_formulas],
        )
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        job = _get_job(job_id) or {}
        error_info = _classify_error(f"{exc}\n{detail}")
        _set_job(
            job_id,
            status="error",
            stage="failed",
            message=error_info["brief"],
            error=error_info,
            error_detail=detail[-4000:],
            progress=job.get("progress", 0),
        )


def _regenerate_job(job_id: str, markdown: str) -> dict[str, Any]:
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        raise ValueError("任务不存在或结果尚未生成。")

    md_path = Path(str(job.get("md_path", "")))
    docx_path = Path(str(job.get("docx_path", "")))
    preview_path = Path(str(job.get("preview_path", "")))
    if (
        md_path.parent.resolve() != RESULT_DIR.resolve()
        or docx_path.parent.resolve() != RESULT_DIR.resolve()
    ):
        raise ValueError("结果路径无效。")

    # 写回用户校对后的结构化 Markdown
    md_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    resource_dirs = [Path(item) for item in job.get("resource_dirs", [])]

    # 重新生成 DOCX（含 WPS 字体补丁与质量校验）
    temp_docx = docx_path.with_suffix(".new.docx")
    docx_info = _markdown_to_docx(md_path, temp_docx, resource_dirs)
    temp_docx.replace(docx_path)

    # 同步更新 HTML 预览
    if preview_path.parent.resolve() == RESULT_DIR.resolve():
        try:
            generate_html_preview(markdown, preview_path, resource_dirs)
        except Exception as exc:  # noqa: BLE001
            preview_path.write_text(f"<p>预览生成失败：{exc}</p>", encoding="utf-8")

    warnings = list(job.get("warnings") or [])
    if docx_info.get("has_raw_latex") and "DOCX 中仍存在未转换的 LaTeX 命令" not in str(warnings):
        warnings.append("DOCX 中仍存在未转换的 LaTeX 命令，请在校对界面检查公式。")

    # 严格验证
    text_val = docx_info.get("text_validation", {})
    docx_export_blocked = bool(docx_info.get("has_raw_latex")) or not text_val.get("passed", True)

    _set_job(
        job_id,
        message="已按校对后的内容重新生成 DOCX。" if not docx_export_blocked else "已重新生成，但仍存在问题，请继续校对。",
        docx_info=docx_info,
        warnings=warnings,
        docx_export_blocked=docx_export_blocked,
        updated_at=time.time(),
    )
    return {"ok": True, "message": "已重新生成 DOCX。", "docx_info": docx_info, "docx_export_blocked": docx_export_blocked}


def _cleanup_old_results() -> None:
    cutoff = datetime.now() - timedelta(days=7)
    for root in (RESULT_DIR, WORK_DIR):
        for path in root.iterdir():
            if path.name == ".gitkeep":
                continue
            try:
                if datetime.fromtimestamp(path.stat().st_mtime) >= cutoff:
                    continue
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "success": True,
            "service": "local-ocr",
            "status": "ok",
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "test_mode": os.getenv("FORMULA_OCR_TEST_MODE") == "1",
        }
    )


@app.get("/api/models/status")
def models_status():
    try:
        models = model_manager.check_all()
        ready = all(m.get("status") == "ok" for m in models)
        return jsonify({"success": True, "ready": ready, "models": models})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "ready": False, "error": str(exc)}), 500


def _run_repair_job(job_id: str) -> None:
    """后台执行模型修复：仅删除确认损坏的模型目录，然后重新下载。"""
    started = time.time()
    try:
        _set_job(job_id, status="processing", stage="model", progress=5,
                 message="正在检查模型完整性……")

        def _log(line: str) -> None:
            job = _get_job(job_id) or {}
            logs = (job.get("repair_log") or "") + line + "\n"
            _set_job(job_id, repair_log=logs[-3000:])

        def _progress(stage: str, info: dict[str, Any]) -> None:
            if stage == "model_start":
                _set_job(job_id, status="processing", stage="model", progress=10,
                         message=f"正在修复模型：{info.get('model')}……")
            elif stage == "downloading":
                done = float(info.get("done") or 0) / 1048576
                total = float(info.get("total") or 0) / 1048576
                if total:
                    pct = 10 + min(80, 80 * done / total)
                    msg = f"正在下载：{info.get('model')}（{done:.1f}/{total:.1f} MB）"
                else:
                    pct = 30
                    msg = f"正在下载：{info.get('model')}（已下载 {done:.1f} MB）"
                _set_job(job_id, status="processing", stage="model",
                         progress=round(pct, 1), message=msg)

        model_manager.repair_models(_progress, _log)
        elapsed = int(time.time() - started)
        _set_job(job_id, status="completed", stage="done", progress=100,
                 message=f"模型修复完成（用时 {elapsed // 60} 分 {elapsed % 60} 秒）。请重新上传文件识别。")
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        job = _get_job(job_id) or {}
        error_info = _classify_error(f"{exc}\n{detail}")
        _set_job(job_id, status="error", stage="failed", message=error_info["brief"],
                 error=error_info, error_detail=detail[-4000:],
                 progress=job.get("progress", 0))


@app.post("/api/maintenance/repair-models")
def repair_models():
    job_id = f"repair-{uuid.uuid4().hex[:12]}"
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "kind": "repair",
            "status": "queued",
            "stage": "model",
            "progress": 0,
            "message": "模型修复任务已创建。",
            "created_at": time.time(),
            "updated_at": time.time(),
        }
    worker = threading.Thread(target=_run_repair_job, args=(job_id,),
                              daemon=True, name=f"repair-{job_id[-8:]}")
    worker.start()
    return jsonify({"success": True, "job_id": job_id}), 202


@app.post("/api/jobs")
def create_job():
    incoming = request.files.getlist("files")
    if not incoming:
        return jsonify({"error": "请至少选择一张图片或一个 PDF。"}), 400
    if len(incoming) > MAX_FILES:
        return jsonify({"error": f"一次最多处理 {MAX_FILES} 个文件。"}), 400

    quality = (request.form.get("quality") or "balanced").strip().lower()
    if quality not in QUALITY_MAP:
        quality = "balanced"

    uploaded: list[tuple[str, bytes]] = []
    total = 0
    for item in incoming:
        filename = item.filename or "未命名文件"
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"不支持的文件格式：{filename}"}), 400
        data = item.read()
        if not data:
            return jsonify({"error": f"文件为空：{filename}"}), 400
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            return jsonify({"error": "文件总大小不能超过 200 MB。"}), 413
        uploaded.append((filename, data))

    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "任务已创建。",
            "created_at": time.time(),
            "updated_at": time.time(),
            "file_count": len(uploaded),
            "quality": quality,
        }

    worker = threading.Thread(
        target=_process_job,
        args=(job_id, uploaded, quality),
        daemon=True,
        name=f"ocr-{job_id[:8]}",
    )
    worker.start()
    return jsonify({"success": True, "job_id": job_id}), 202


def _result_text(job_id: str, field: str) -> tuple[Any, int]:
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    path = Path(str(job.get(f"{field}_path", "")))
    if not path.exists() or path.parent.resolve() != RESULT_DIR.resolve():
        return jsonify({"error": "结果文件已被清理。"}), 404
    return jsonify({"markdown": path.read_text(encoding="utf-8", errors="replace")}), 200


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    job = _get_job(job_id)
    if not job:
        return jsonify({"error": "任务不存在或服务已重启。"}), 404
    private_suffixes = ("_path", "_dirs")
    public = {k: v for k, v in job.items() if not k.endswith(private_suffixes)}
    public["downloads"] = {
        "docx": job.get("status") == "completed" and bool(job.get("docx_path")),
        "md": job.get("status") == "completed" and bool(job.get("md_path")),
        "raw_md": job.get("status") == "completed" and bool(job.get("raw_md_path")),
        "clean_md": job.get("status") == "completed" and bool(job.get("clean_md_path")),
        "preview": job.get("status") == "completed" and bool(job.get("preview_path")),
        "document_xml": job.get("status") == "completed" and bool(job.get("document_xml_path")),
        "raw_ocr_json": job.get("status") == "completed" and bool(job.get("raw_ocr_json_path")),
        "conversion_log": job.get("status") == "completed" and bool(job.get("conversion_log_path")),
    }
    return jsonify(public)


@app.get("/api/jobs/<job_id>/text")
def job_text(job_id: str):
    return _result_text(job_id, "md")


@app.get("/api/jobs/<job_id>/text/raw")
def job_text_raw(job_id: str):
    return _result_text(job_id, "raw_md")


@app.get("/api/jobs/<job_id>/text/clean")
def job_text_clean(job_id: str):
    return _result_text(job_id, "clean_md")


@app.get("/api/jobs/<job_id>/questions")
def job_questions(job_id: str):
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    return jsonify({"questions": job.get("questions", [])})


@app.get("/api/jobs/<job_id>/preview")
def job_preview(job_id: str):
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    path = Path(str(job.get("preview_path", "")))
    if not path.exists() or path.parent.resolve() != RESULT_DIR.resolve():
        return jsonify({"error": "预览文件已被清理。"}), 404
    return send_file(path, mimetype="text/html; charset=utf-8")


@app.get("/api/jobs/<job_id>/images")
def job_images(job_id: str):
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    return jsonify({"page_count": job.get("page_count", 0), "page_images": job.get("page_images", [])})


@app.get("/api/jobs/<job_id>/image/<int:page_index>")
def job_image(job_id: str, page_index: int):
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    page_images = job.get("page_images", [])
    if page_index < 0 or page_index >= len(page_images):
        return jsonify({"error": "页码超出范围。"}), 404
    path = BASE_DIR / page_images[page_index]
    if not path.exists() or not str(path.resolve()).startswith(str((BASE_DIR / "work").resolve())):
        return jsonify({"error": "图片文件不存在或路径无效。"}), 404
    return send_file(path, mimetype="image/png")


@app.post("/api/preview_math")
def preview_math():
    """把用户输入的一段 LaTeX 渲染为 HTML（MathML），用于公式编辑预览。"""
    payload = request.get_json(silent=True) or {}
    latex = payload.get("latex", "")
    display = bool(payload.get("display"))
    if not isinstance(latex, str):
        return jsonify({"error": "latex 必须是字符串。"}), 400
    if len(latex.encode("utf-8")) > 4096:
        return jsonify({"error": "公式过长。"}), 413
    try:
        import pypandoc
    except ImportError as exc:
        return jsonify({"error": "Pandoc 组件未安装。"}), 500
    delim = "$$" if display else "$"
    markdown = f"{delim}{latex}{delim}"
    try:
        html = pypandoc.convert_text(
            markdown,
            to="html",
            format="markdown+tex_math_dollars+raw_tex",
            extra_args=["--standalone", "--mathml", "--wrap=none"],
        )
        return jsonify({"html": html})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc) or "渲染失败"}), 500


@app.post("/api/jobs/<job_id>/regenerate")
def regenerate(job_id: str):
    payload = request.get_json(silent=True) or {}
    markdown = payload.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return jsonify({"error": "校对文本不能为空。"}), 400
    if len(markdown.encode("utf-8")) > MAX_EDIT_BYTES:
        return jsonify({"error": "校对文本超过 8 MB，无法保存。"}), 413
    try:
        return jsonify(_regenerate_job(job_id, markdown))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc) or "重新生成失败。"}), 500


@app.get("/api/jobs/<job_id>/download/<fmt>")
def download_result(job_id: str, fmt: str):
    if fmt not in {"docx", "md", "raw_md", "clean_md", "preview", "document_xml", "raw_ocr_json", "conversion_log"}:
        return jsonify({"error": "不支持的下载格式。"}), 400
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    path_value = job.get(f"{fmt}_path")
    if not path_value:
        return jsonify({"error": "结果文件不存在。"}), 404
    path = Path(str(path_value))
    if not path.exists() or path.parent.resolve() != RESULT_DIR.resolve():
        return jsonify({"error": "结果文件已清理。"}), 404
    if fmt == "docx":
        mimetype = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif fmt == "preview":
        mimetype = "text/html; charset=utf-8"
    elif fmt == "document_xml":
        mimetype = "application/xml"
    elif fmt == "raw_ocr_json":
        mimetype = "application/json"
    elif fmt == "conversion_log":
        mimetype = "text/plain; charset=utf-8"
    else:
        mimetype = "text/markdown; charset=utf-8"
    return send_file(path, as_attachment=True, download_name=job.get(f"{fmt}_name"), mimetype=mimetype)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "上传内容超过 200 MB。"}), 413


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="免费本地公式试卷 OCR 网页")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    _cleanup_old_results()
    service_url = f"http://{args.host}:{args.port}"
    print("=" * 50)
    print("本地 OCR 服务已启动")
    print(f"服务地址：{service_url}")
    print(f"健康检查：{service_url}/api/health")
    print("=" * 50)
    print("提示：请勿关闭本窗口，关闭后识别服务将停止。")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(service_url)).start()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)