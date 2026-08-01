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

import model_manager

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
WORK_DIR = BASE_DIR / "work"
RESULT_DIR.mkdir(exist_ok=True)
WORK_DIR.mkdir(exist_ok=True)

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
            "保持黑色启动窗口开启，点击“修复模型”重新下载（支持断点续传）。",
            "若多次失败：确认电脑可正常上网；本机如有代理软件（如 Clash）请保持运行，程序会自动探测 127.0.0.1:7890 等端口。",
            "下载完成后重新上传文件识别即可，不会重复下载。",
        ],
        "repair": True,
    },
    "model_corrupted": {
        "title": "模型文件损坏",
        "brief": "模型文件可能下载不完整（上次下载中断），需要删除后重新下载。",
        "steps": [
            "点击“修复模型”，程序只会删除确认损坏的模型目录并重新下载，不影响其他文件。",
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
            "减少一次识别的页数（建议每批 5—15 页），清晰度改选“快速”。",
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
            "展开“技术信息”查看详情，重试一次；若反复出现，请把技术信息提供给开发者排查。",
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
# Pix2Text 进程内识别引擎
#
# 设计说明：早期版本通过子进程调用 p2t CLI，但 Windows 上一旦项目目录被移动
# （.exe 启动器内嵌旧绝对路径会静默失效），或父进程处于受限环境时，子进程
# 会以 0xC0000005 静默崩溃且没有任何日志。改为进程内调用后：
#   1) 模型只加载一次，后续识别任务不再重复约 1 分钟的初始化；
#   2) 可以按页识别，向网页报告真实的“第 x/N 页”进度；
#   3) 异常带完整 traceback，错误分类更准确。
# 代价是识别期间占用内存较高（约 2-3 GB），普通 8 GB 电脑可以承受。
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


def _run_ocr(
    job_id: str,
    input_pdf: Path,
    output_dir: Path,
    resized_shape: int,
    page_count: int,
) -> list[str]:
    """进程内逐页识别，向网页报告真实页码进度。"""
    if os.getenv("FORMULA_OCR_TEST_MODE") == "1":
        output_dir.mkdir(parents=True, exist_ok=True)
        sample = (
            "# 本地公式 OCR 测试\n\n"
            "1. 设集合 $A=\\{0,-a\\}$，$B=\\{1,a-2,2a-2\\}$，若 $A\\subseteq B$，则 $a=(\\quad)$。\n\n"
            "2. 二次方程的求根公式：\n\n"
            "$$x=\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}$$\n\n"
            "这是测试模式生成的内容，用于验证 DOCX 和原生公式转换。\n"
        )
        (output_dir / "result.md").write_text(sample, encoding="utf-8")
        time.sleep(0.3)
        return ["test mode"]

    engine = _get_p2t_engine()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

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

    return [f"pages: {page_count}"]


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


def _markdown_to_docx(markdown_path: Path, docx_path: Path, resource_dirs: Iterable[Path]) -> None:
    try:
        import pypandoc
    except ImportError as exc:
        raise RuntimeError("缺少 Pandoc 转换组件，请重新运行 start.bat 完成安装。") from exc

    resource_paths = [str(markdown_path.parent.resolve())]
    for directory in resource_dirs:
        resolved = str(Path(directory).resolve())
        if resolved not in resource_paths:
            resource_paths.append(resolved)

    extra_args = [
        "--standalone",
        "--wrap=none",
        "--metadata=lang:zh-CN",
        f"--resource-path={os.pathsep.join(resource_paths)}",
    ]
    try:
        result = pypandoc.convert_file(
            str(markdown_path),
            to="docx",
            format="markdown+tex_math_dollars+raw_tex+pipe_tables+fenced_divs",
            outputfile=str(docx_path),
            extra_args=extra_args,
        )
    except OSError as exc:
        raise RuntimeError("Pandoc 未能启动，请重新运行 start.bat 修复转换组件。") from exc
    except RuntimeError as exc:
        raise RuntimeError(f"生成 DOCX 失败：{exc}") from exc

    if result not in (None, ""):
        # pypandoc normally returns an empty string when outputfile is used.
        pass
    if not docx_path.exists() or docx_path.stat().st_size < 1000:
        raise RuntimeError("DOCX 文件生成失败或文件为空。")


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
                # 单模型内部进度映射到 6%~20%，多模型时递增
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

        # 1) 模型预检：缺失/损坏会先自动补齐（断点续传），失败会抛出可分类的异常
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

        # 3) 本地识别
        output_dir = job_work / "pix2text_output"
        resized_shape = QUALITY_MAP.get(quality, QUALITY_MAP["balanced"])
        _run_ocr(job_id, input_pdf, output_dir, resized_shape, page_count)
        # 输入 PDF 仅识别期间需要，识别后立即删除（隐私：不留存用户原稿）
        input_pdf.unlink(missing_ok=True)

        _set_job(job_id, stage="merge", progress=82, message="正在合并识别结果……")
        markdown, resource_dirs = _collect_markdown(output_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        display_stem = _safe_stem(uploaded[0][0])
        internal_stem = f"{job_id}_{timestamp}"
        md_path = RESULT_DIR / f"{internal_stem}.md"
        docx_path = RESULT_DIR / f"{internal_stem}.docx"
        md_path.write_text(markdown, encoding="utf-8")

        _set_job(job_id, stage="docx", progress=90,
                 message="正在把 LaTeX 公式转换为 WPS/Word 原生公式（DOCX）……")
        _markdown_to_docx(md_path, docx_path, resource_dirs)

        elapsed = int(time.time() - started)
        _set_job(
            job_id,
            status="completed",
            stage="done",
            progress=100,
            message=f"识别完成（用时 {elapsed // 60} 分 {elapsed % 60} 秒）。可以先预览校对，也可以直接下载 DOCX。",
            docx_path=str(docx_path),
            md_path=str(md_path),
            docx_name=f"{display_stem}_本地公式识别_{timestamp}.docx",
            md_name=f"{display_stem}_校对文本_{timestamp}.md",
            resource_dirs=[str(path) for path in resource_dirs],
        )
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        job = _get_job(job_id) or {}
        error_info = _classify_error(f"{exc}\n{detail}")
        # 失败时保留当前阶段与进度，绝不回退到 0%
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
    if md_path.parent.resolve() != RESULT_DIR.resolve() or docx_path.parent.resolve() != RESULT_DIR.resolve():
        raise ValueError("结果路径无效。")

    md_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    resource_dirs = [Path(item) for item in job.get("resource_dirs", [])]
    temp_docx = docx_path.with_suffix(".new.docx")
    _markdown_to_docx(md_path, temp_docx, resource_dirs)
    temp_docx.replace(docx_path)
    _set_job(job_id, message="已按校对后的内容重新生成 DOCX。", updated_at=time.time())
    return {"ok": True, "message": "已重新生成 DOCX。"}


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
            "ok": True,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "test_mode": os.getenv("FORMULA_OCR_TEST_MODE") == "1",
        }
    )


@app.get("/api/models/status")
def models_status():
    try:
        return jsonify({"models": model_manager.check_all()})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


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
    return jsonify({"job_id": job_id}), 202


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
    return jsonify({"job_id": job_id}), 202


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
    }
    return jsonify(public)


@app.get("/api/jobs/<job_id>/text")
def job_text(job_id: str):
    job = _get_job(job_id)
    if not job or job.get("status") != "completed":
        return jsonify({"error": "结果尚未生成。"}), 404
    path = Path(str(job.get("md_path", "")))
    if not path.exists() or path.parent.resolve() != RESULT_DIR.resolve():
        return jsonify({"error": "校对文本已被清理。"}), 404
    return jsonify({"markdown": path.read_text(encoding="utf-8", errors="replace")})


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
    if fmt not in {"docx", "md"}:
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
    mimetype = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if fmt == "docx"
        else "text/markdown; charset=utf-8"
    )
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
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
