"""本地公式 OCR 启动器。

负责：
1. 在当前黑色窗口中启动 Flask 后端（app.py）。
2. 等待 /api/health 返回成功。
3. 打开浏览器访问本地页面。
4. 后端启动失败时显示中文错误，不打开浏览器。
5. 后端退出前提示用户关闭后将无法继续识别。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

BASE_DIR = Path(__file__).resolve().parent
APP_PY = BASE_DIR / "app.py"
PYTHON_EXE = BASE_DIR / ".venv" / "Scripts" / "python.exe"
HEALTH_URL = "http://127.0.0.1:8765/api/health"
SERVICE_URL = "http://127.0.0.1:8765"
TIMEOUT_SECONDS = 60


def _print_banner() -> None:
    print("=" * 50)
    print("Free Local Formula OCR")
    print("=" * 50)
    print()


def _wait_for_health() -> bool:
    """轮询健康检查接口，最多等待 TIMEOUT_SECONDS 秒。"""
    deadline = time.time() + TIMEOUT_SECONDS
    while time.time() < deadline:
        try:
            with urllib_request.urlopen(HEALTH_URL, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except urllib_error.HTTPError as exc:
            if exc.code == 404:
                # 服务已启动但接口不存在，版本不匹配
                print("本地服务版本不匹配，未找到 /api/health 接口。")
                return False
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    _print_banner()

    if not PYTHON_EXE.exists():
        print("错误：未找到 Python 虚拟环境。")
        print("请关闭窗口后双击 repair.bat 修复依赖，然后重新运行。")
        input("按 Enter 键退出...")
        return 1

    if not APP_PY.exists():
        print("错误：未找到 app.py 启动文件。")
        input("按 Enter 键退出...")
        return 1

    env = os.environ.copy()
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    env.setdefault("FLAGS_use_mkldnn", "0")
    env.setdefault("FLAGS_enable_pir_api", "0")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    print("正在启动本地 OCR 服务...")
    print(f"服务地址：{SERVICE_URL}")
    print(f"健康检查：{HEALTH_URL}")
    print()

    process = subprocess.Popen(
        [str(PYTHON_EXE), str(APP_PY), "--no-browser"],
        cwd=str(BASE_DIR),
        env=env,
        stdout=sys.stdout,
        stderr=sys.stderr,
        text=True,
    )

    try:
        print("正在等待服务就绪...")
        if not _wait_for_health():
            print()
            print("错误：本地 OCR 服务未在 60 秒内就绪。")
            print("请检查上方错误信息，或运行 repair.bat 修复依赖。")
            print("正在停止服务...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            input("按 Enter 键退出...")
            return 1

        print("服务已就绪，正在打开浏览器...")
        webbrowser.open(SERVICE_URL)
        print()
        print("提示：请勿关闭本窗口，关闭后本地识别服务将停止。")
        print()

        # 等待后端进程结束
        return_code = process.wait()
        print()
        print("本地 OCR 服务已停止。")
        if return_code != 0:
            print(f"服务异常退出，返回码：{return_code}")
        print("关闭本窗口后，网页将无法继续识别图片。")
        input("按 Enter 键退出...")
        return return_code
    except KeyboardInterrupt:
        print()
        print("正在停止本地 OCR 服务...")
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        print("服务已停止。")
        return 0


if __name__ == "__main__":
    sys.exit(main())
