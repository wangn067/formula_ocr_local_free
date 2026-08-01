# -*- coding: utf-8 -*-
"""
模型管理器：负责 Pix2Text / CnOCR / CnSTD 本地模型的检查、下载与修复。

设计要点：
1. 只从 Pix2Text 官方 HuggingFace 仓库 (breezedeus/*) 下载模型文件；
   hf-mirror.com 已失效（302 跳回被墙的 huggingface.co），所以这里直接
   探测“直连 huggingface.co”或“经本机已有代理(如 127.0.0.1:7890)访问
   huggingface.co”两条通道，不经过任何第三方镜像站，保证模型来源官方。
2. 下载带断点续传、字节级进度、完整性校验（大小 + 文件头魔数），
   校验失败的文件会被判定为“损坏”，修复时只删除确认损坏的模型目录，
   绝不触碰用户其他目录。
3. 不使用 shutil.rmtree（某些受限环境会拦截它），而是逐文件 unlink。
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import requests

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------

def _win_appdata() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata)
    return Path.home() / "AppData" / "Roaming"


P2T_MODEL_ROOT = _win_appdata() / "pix2text" / "1.1"
CNSTD_ROOT = _win_appdata() / "cnstd" / "1.2"
CNOCR_ROOT = _win_appdata() / "cnocr" / "2.3"

HF_BASE = "https://huggingface.co"

# 本机常见代理端口（Clash=7890, Clash Verge=7897, v2ray=10809）。
# 仅在“直连 huggingface.co 失败”时依次尝试；不会修改系统代理设置。
CANDIDATE_PROXIES = (
    "http://127.0.0.1:7890",
    "http://127.0.0.1:7897",
    "http://127.0.0.1:10809",
)

CHUNK = 1024 * 512  # 512KB
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 60


# ---------------------------------------------------------------------------
# 模型清单（与 pix2text 1.1.6 默认配置一一对应）
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    key: str                      # 内部标识
    title: str                    # 中文名
    repo: str                     # HF 仓库
    dest: Path                    # 本地目录
    files: list[str]              # 需要下载的文件（相对仓库根目录）
    required: list[str]           # 判定“已就绪”必须存在的文件
    approx_total: int = 0         # 大约总字节数（用于进度展示，允许误差）
    zip_file: str = ""            # 非空时：下载该 zip 并解压到 dest 的上一级
    required_glob: str = ""       # 非空时：用 glob 判定就绪（用于解压后的不确定文件名）


MODELS: list[ModelSpec] = [
    ModelSpec(
        key="layout-docyolo",
        title="版面分析模型 (DocLayout-YOLO)",
        repo="breezedeus/pix2text-layout-docyolo",
        dest=P2T_MODEL_ROOT / "layout-docyolo",
        files=["config.yaml", "doclayout_yolo_docstructbench_imgsz1024.pt"],
        required=["doclayout_yolo_docstructbench_imgsz1024.pt", "config.yaml"],
        approx_total=41_000_000,
    ),
    ModelSpec(
        key="mfd-1.5-onnx",
        title="公式检测模型 (MFD)",
        repo="breezedeus/pix2text-mfd-1.5",
        dest=P2T_MODEL_ROOT / "mfd-1.5-onnx",
        files=["config.yaml", "pix2text-mfd-1.5.onnx"],
        required=["pix2text-mfd-1.5.onnx", "config.yaml"],
        approx_total=81_000_000,
    ),
    ModelSpec(
        key="mfr-1.5-onnx",
        title="公式识别模型 (MFR)",
        repo="breezedeus/pix2text-mfr-1.5",
        dest=P2T_MODEL_ROOT / "mfr-1.5-onnx",
        files=[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "encoder_model.onnx",
            "decoder_model.onnx",
        ],
        required=["encoder_model.onnx", "decoder_model.onnx", "tokenizer.json", "config.json"],
        approx_total=122_000_000,
    ),
    ModelSpec(
        key="table-rec",
        title="表格识别模型",
        repo="breezedeus/pix2text-table-rec",
        dest=P2T_MODEL_ROOT / "table-rec",
        files=["config.json", "model.safetensors", "preprocessor_config.json"],
        required=["model.safetensors", "config.json"],
        approx_total=120_000_000,
    ),
    ModelSpec(
        key="cnstd-det",
        title="文字检测模型 (CnSTD)",
        repo="breezedeus/cnstd-ppocr-multi_PP-OCRv6_det_small",
        dest=CNSTD_ROOT / "ppocr" / "multi_PP-OCRv6_det_small",
        files=["config.yaml", "PP-OCRv6_det_small.onnx"],
        required=["PP-OCRv6_det_small.onnx"],
        approx_total=16_000_000,
    ),
    ModelSpec(
        key="cnocr-rec",
        title="文字识别模型 (CnOCR)",
        repo="breezedeus/cnstd-cnocr-models",
        dest=CNOCR_ROOT / "densenet_lite_136-gru",
        files=[],
        required=[],
        zip_file="models/cnocr/2.3/densenet_lite_136-gru-onnx.zip",
        required_glob="*.onnx",
        approx_total=12_000_000,
    ),
]


# ---------------------------------------------------------------------------
# 通道探测
# ---------------------------------------------------------------------------

@dataclass
class Channel:
    label: str
    proxies: Optional[dict[str, str]] = None

    def env_extra(self) -> dict[str, str]:
        """生成子进程可用的代理环境变量。"""
        if not self.proxies:
            return {}
        http_proxy = self.proxies.get("http", "")
        env = {}
        if http_proxy:
            env["HTTP_PROXY"] = http_proxy
            env["HTTPS_PROXY"] = http_proxy
        return env


_channel_cache: Optional[Channel] = None


def _hf_reachable(proxies: Optional[dict[str, str]], timeout: int = CONNECT_TIMEOUT) -> bool:
    try:
        resp = requests.get(
            f"{HF_BASE}/api/models/breezedeus/pix2text-layout-docyolo",
            proxies=proxies,
            timeout=(timeout, timeout),
        )
        return resp.status_code == 200
    except requests.RequestException:
        return False


def detect_channel(force: bool = False) -> Optional[Channel]:
    """探测可用下载通道：直连 -> 已有 HTTPS_PROXY -> 本机候选代理。"""
    global _channel_cache
    if _channel_cache is not None and not force:
        return _channel_cache

    if _hf_reachable(None):
        _channel_cache = Channel("direct")
        return _channel_cache

    env_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if env_proxy:
        proxies = {"http": env_proxy, "https": env_proxy}
        if _hf_reachable(proxies):
            _channel_cache = Channel(f"proxy:{env_proxy}", proxies)
            return _channel_cache

    for proxy in CANDIDATE_PROXIES:
        proxies = {"http": proxy, "https": proxy}
        try:
            if _hf_reachable(proxies, timeout=6):
                _channel_cache = Channel(f"proxy:{proxy}", proxies)
                return _channel_cache
        except requests.RequestException:
            continue

    _channel_cache = None
    return None


# ---------------------------------------------------------------------------
# 完整性检查
# ---------------------------------------------------------------------------

def _file_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    suffix = path.suffix.lower()
    try:
        if suffix in {".pt", ".pth", ".zip"}:
            # PyTorch 权重与 zip 都以 PK 头开头
            with path.open("rb") as fh:
                return fh.read(2) == b"PK"
        if suffix == ".onnx" and path.stat().st_size < 100_000:
            return False
        if suffix == ".safetensors":
            with path.open("rb") as fh:
                head = fh.read(8)
            size = int.from_bytes(head, "little")
            return 0 < size < path.stat().st_size
    except OSError:
        return False
    return True


def check_model(spec: ModelSpec) -> dict[str, Any]:
    """返回 {key,title,status,detail}；status ∈ ok/missing/corrupted"""
    if spec.required_glob:
        found = [p for p in spec.dest.glob(spec.required_glob) if p.is_file()] if spec.dest.is_dir() else []
        if not spec.dest.exists():
            return {"key": spec.key, "title": spec.title, "status": "missing",
                    "detail": f"目录不存在：{spec.dest}"}
        if not found:
            return {"key": spec.key, "title": spec.title, "status": "missing",
                    "detail": f"目录中缺少 {spec.required_glob}：{spec.dest}"}
        bad = [p.name for p in found if not _file_ok(p)]
        if bad:
            return {"key": spec.key, "title": spec.title, "status": "corrupted",
                    "detail": f"文件可能损坏或下载不完整：{', '.join(bad)}"}
        return {"key": spec.key, "title": spec.title, "status": "ok", "detail": str(spec.dest)}

    missing = [f for f in spec.required if not (spec.dest / f).is_file()]
    if missing and not spec.dest.exists():
        return {"key": spec.key, "title": spec.title, "status": "missing",
                "detail": f"目录不存在：{spec.dest}"}
    if missing:
        return {"key": spec.key, "title": spec.title, "status": "missing",
                "detail": f"缺少文件：{', '.join(missing)}"}
    bad = [f for f in spec.required if not _file_ok(spec.dest / f)]
    if bad:
        return {"key": spec.key, "title": spec.title, "status": "corrupted",
                "detail": f"文件可能损坏或下载不完整：{', '.join(bad)}"}
    # 残留的旧式断点文件也视为损坏
    leftovers = list(spec.dest.rglob("*.incomplete")) + list(spec.dest.rglob("*.part"))
    if leftovers:
        return {"key": spec.key, "title": spec.title, "status": "corrupted",
                "detail": f"存在未完成的下载：{leftovers[0].name}"}
    return {"key": spec.key, "title": spec.title, "status": "ok", "detail": str(spec.dest)}


def check_all() -> list[dict[str, Any]]:
    return [check_model(spec) for spec in MODELS]


def all_ready() -> bool:
    return all(item["status"] == "ok" for item in check_all())


# ---------------------------------------------------------------------------
# 下载（断点续传 + 字节进度 + 校验）
# ---------------------------------------------------------------------------

ProgressCb = Callable[[str, dict[str, Any]], None]


def _noop_progress(_stage: str, _info: dict[str, Any]) -> None:
    return None


def _remote_size(url: str, proxies: Optional[dict[str, str]]) -> int:
    try:
        resp = requests.head(url, proxies=proxies, allow_redirects=True,
                             timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        if resp.status_code == 200:
            return int(resp.headers.get("Content-Length") or 0)
    except (requests.RequestException, ValueError):
        pass
    return 0


def _download_one(url: str, dest: Path, proxies: Optional[dict[str, str]],
                  progress: ProgressCb, tag: str) -> int:
    """单文件下载，.part 断点续传；返回最终大小。"""
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = _remote_size(url, proxies)
    have = tmp.stat().st_size if tmp.exists() else 0
    if dest.exists() and total and dest.stat().st_size == total:
        return dest.stat().st_size

    headers = {}
    mode = "wb"
    if have and total and have < total:
        headers["Range"] = f"bytes={have}-"
        mode = "ab"
    elif have and not total:
        have = 0  # 无法确认完整性，重下

    with requests.get(url, proxies=proxies, stream=True, headers=headers,
                      timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
        if resp.status_code == 416:  # range 不满足：本地已完整
            tmp.replace(dest)
            return dest.stat().st_size
        resp.raise_for_status()
        if resp.status_code == 200:  # 服务器忽略 Range，重新下
            mode = "wb"
            have = 0
        last_tick = 0.0
        with tmp.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK):
                if not chunk:
                    continue
                fh.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last_tick > 0.4:
                    last_tick = now
                    progress("downloading", {"model": tag, "file": dest.name,
                                             "done": have, "total": total})

    if total and tmp.stat().st_size != total:
        raise IOError(f"下载不完整：{dest.name}（{tmp.stat().st_size}/{total} 字节）")
    tmp.replace(dest)
    progress("downloading", {"model": tag, "file": dest.name,
                             "done": dest.stat().st_size,
                             "total": total or dest.stat().st_size})
    return dest.stat().st_size


def _download_zip_model(spec: ModelSpec, channel: Channel, progress: ProgressCb) -> None:
    """下载 zip 模型包并解压到 spec.dest（zip 内含单层同名目录或直接为文件）。"""
    url = f"{HF_BASE}/{spec.repo}/resolve/main/{spec.zip_file}"
    tmp_zip = spec.dest.parent / (spec.dest.name + ".zip.part")
    done = _download_one(url, tmp_zip, channel.proxies, progress, spec.title)
    if done < 1000 or not zipfile.is_zipfile(tmp_zip):
        tmp_zip.unlink(missing_ok=True)
        raise IOError(f"{spec.title} 下载的压缩包不完整或已损坏：{tmp_zip}")

    staging = spec.dest.parent / (spec.dest.name + ".extracting")
    _remove_tree(staging, lambda _m: None)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp_zip) as zf:
        bad = zf.testzip()
        if bad:
            tmp_zip.unlink(missing_ok=True)
            raise IOError(f"{spec.title} 压缩包内文件损坏：{bad}")
        zf.extractall(staging)

    # zip 结构：densenet_lite_136-gru/<files> 或直接 <files>
    entries = [p for p in staging.iterdir()]
    if len(entries) == 1 and entries[0].is_dir():
        source = entries[0]
    else:
        source = staging
    _remove_tree(spec.dest, lambda _m: None)
    spec.dest.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        item.replace(spec.dest / item.name)
    _remove_tree(staging, lambda _m: None)
    tmp_zip.unlink(missing_ok=True)


def download_model(spec: ModelSpec, channel: Channel, progress: ProgressCb = _noop_progress) -> None:
    spec.dest.mkdir(parents=True, exist_ok=True)
    if spec.zip_file:
        _download_zip_model(spec, channel, progress)
    else:
        for name in spec.files:
            url = f"{HF_BASE}/{spec.repo}/resolve/main/{name}"
            _download_one(url, spec.dest / name, channel.proxies, progress, spec.title)
    status = check_model(spec)
    if status["status"] != "ok":
        raise IOError(f"{spec.title} 校验失败：{status['detail']}")


def _remove_tree(target: Path, log: Callable[[str], None] = print) -> None:
    """逐文件删除指定模型目录（不使用 shutil.rmtree）。仅允许删除模型根目录内的路径。"""
    target = target.resolve()
    allowed_roots = [P2T_MODEL_ROOT.resolve(), CNSTD_ROOT.resolve(), CNOCR_ROOT.resolve()]
    if not any(_is_under(target, root) for root in allowed_roots):
        raise ValueError(f"拒绝删除模型目录之外的路径：{target}")
    if not target.exists():
        return
    log(f"删除损坏模型目录：{target}")
    for root, dirs, files in os.walk(str(target), topdown=False):
        for name in files:
            try:
                os.remove(os.path.join(root, name))
            except OSError:
                pass
        for name in dirs:
            try:
                os.rmdir(os.path.join(root, name))
            except OSError:
                pass
    try:
        os.rmdir(str(target))
    except OSError:
        pass


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def repair_models(progress: ProgressCb = _noop_progress,
                  log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """删除确认损坏/缺失的 pix2text 模型并重新下载。返回最新状态。"""
    channel = detect_channel()
    if channel is None:
        raise RuntimeError(
            "无法连接 huggingface.co：直连失败，也未探测到可用的本机代理"
            "（127.0.0.1:7890/7897/10809）。请检查网络后重试。"
        )
    log(f"下载通道：{channel.label}")
    statuses = check_all()
    for spec in MODELS:
        cur = next(s for s in statuses if s["key"] == spec.key)
        if cur["status"] == "ok":
            log(f"[跳过] {spec.title} 已就绪")
            continue
        if spec.dest.exists():
            _remove_tree(spec.dest, log)
        log(f"[下载] {spec.title}（约 {spec.approx_total / 1024 / 1024:.0f} MB）")
        progress("model_start", {"model": spec.title})
        download_model(spec, channel, progress)
        log(f"[完成] {spec.title}")
    return check_all()


def ensure_models(progress: ProgressCb = _noop_progress,
                  log: Callable[[str], None] = print) -> None:
    """识别前预检：任何模型缺失或损坏都自动补齐（断点续传）。

    下载只经过 requests 层的代理参数完成，绝不向识别子进程传递
    HTTP_PROXY/HTTPS_PROXY 环境变量——本机实测：torch 在设置了
    代理环境变量的进程中 import 时会发生原生崩溃 (0xC0000005)。
    """
    need = [spec for spec in MODELS if check_model(spec)["status"] != "ok"]
    if not need:
        return
    channel = detect_channel()
    if channel is None:
        names = "、".join(spec.title for spec in need)
        raise RuntimeError(
            f"以下模型缺失且无法下载：{names}。直连 huggingface.co 失败，"
            "也未探测到可用的本机代理。请点击“修复模型”或检查网络。"
        )
    for spec in need:
        if spec.dest.exists() and check_model(spec)["status"] == "corrupted":
            _remove_tree(spec.dest, log)
        progress("model_start", {"model": spec.title})
        download_model(spec, channel, progress)


# ---------------------------------------------------------------------------
# CLI（供 repair_model.bat 与手工排查使用；输出使用英文避免 CMD 乱码）
# ---------------------------------------------------------------------------

def _cli_progress(_stage: str, info: dict[str, Any]) -> None:
    done = info.get("done", 0)
    total = info.get("total", 0)
    if total:
        pct = done * 100.0 / total
        print(f"\r  {info.get('model')} | {info.get('file')}: "
              f"{done / 1048576:.1f}/{total / 1048576:.1f} MB ({pct:.0f}%)",
              end="", flush=True)
    else:
        print(f"\r  {info.get('model')} | {info.get('file')}: {done / 1048576:.1f} MB",
              end="", flush=True)


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print("Model status:")
        for item in check_all():
            print(f"  [{item['status']:>9}] {item['title']}  ({item['detail']})")
        channel = detect_channel()
        print(f"Download channel: {channel.label if channel else 'NONE (cannot reach huggingface.co)'}")
        return 0
    if cmd == "download":
        ensure_models(_cli_progress)
        print()
        print("All models ready.")
        return 0
    if cmd == "repair":
        print("Checking and repairing broken models (only broken model dirs are removed)...")
        repair_models(_cli_progress)
        print()
        print("Repair finished.")
        return 0
    if cmd == "--json-status":
        print(json.dumps(check_all(), ensure_ascii=False))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: {exc}")
        sys.exit(1)
