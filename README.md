# 免费本地公式试卷 OCR

这是一个在电脑本地运行的小网页，用于批量识别数学试卷图片或 PDF 中的中文和公式，并生成 WPS/Word 可打开的 `.docx` 文档。

- OCR：Pix2Text 开源模型
- DOCX 转换：Pandoc
- 不需要 Mathpix、App ID、App Key
- 不按页收费
- 识别图片不上传到第三方 OCR 服务
- LaTeX 公式会转换为 DOCX 中的 OMML 原生公式

## Windows 使用方法

1. 下载并完整解压本工具。
2. 双击 `start.bat`。
3. 你的电脑目前即使已经安装 Python 3.12，也可以继续保留。Pix2Text 需要 Python 3.10 或 3.11，启动脚本会询问是否用 Windows `winget` 自动安装 Python 3.11，两者可以共存。
4. 第一次启动会安装开源依赖，可能需要 10—30 分钟，并占用数 GB 磁盘空间。
5. 浏览器会自动打开 `http://127.0.0.1:8765`。
6. 上传图片或 PDF，调整顺序，选择清晰度后开始识别。
7. 识别完成后，可以：
   - 下载 DOCX；
   - 下载 Markdown 校对文本；
   - 在网页中修改文字或 LaTeX 公式，再重新生成 DOCX。

## 模型下载说明（重要）

首次识别需要下载约 400 MB 开源模型，全部来自 Pix2Text 官方仓库
（huggingface.co/breezedeus/*）。国内直连 huggingface.co 通常不通，
且 hf-mirror.com 镜像站已停止提供文件下载（会 302 跳回官网）。
程序内置的 `model_manager.py` 会按以下顺序自动探测可用通道：

1. 直连 huggingface.co；
2. 本机已在运行的代理软件（自动尝试 127.0.0.1:7890 / 7897 / 10809）。

下载支持断点续传与完整性校验，中途中断后重试不会重头开始。
模型保存在 `%APPDATA%\pix2text`、`%APPDATA%\cnocr`、`%APPDATA%\cnstd`，
只下载一次，之后离线可用。

## 模型损坏或下载失败时

双击 `repair_model.bat`，或在网页错误卡片中点击“修复模型”。
程序只删除确认损坏的模型目录并重新下载，不会动其他文件。

## 中国大陆网络较慢时

先关闭正在运行的窗口，再双击 `start_cn_mirror.bat`（依赖安装走阿里云 PyPI 镜像）。

## 启动失败时

双击 `repair.bat`，它会重新检查并修复依赖。

常见情况：

- **电脑只有 Python 3.12**：让 `start.bat` 自动安装 Python 3.11。
- **出现模型下载失败**：确认网络；如使用代理软件请保持其运行，程序会自动探测。
- **内存不足**：每次减少页数，清晰度改成“快速”。
- **识别太慢**：CPU 本地识别本来就比云端慢，建议每批 5—15 页。
- **浏览器没有自动打开**：手动访问 `http://127.0.0.1:8765`。

## 结果与隐私

- 网页仅监听本机地址 `127.0.0.1`。
- 识别中的临时文件保存在 `work` 文件夹。
- DOCX 和 Markdown 保存在 `results` 文件夹。
- 超过 7 天的临时文件和结果会在下次启动时自动清理。
- 第一次识别需要联网下载开源模型；模型下载完成后，后续 OCR 可以在本地完成。

## 识别效果说明

任何 OCR 都不能保证与原图百分之百一致。这个工具主要解决“普通 OCR 把公式变成乱码”的问题。生成 DOCX 后仍建议检查：

- `⊂`、`⊆`、`∈` 等集合符号；
- 正负号和绝对值竖线；
- 上下标、分数、根式；
- 矩阵、大括号和分段函数；
- 题号、选项和分页。

## 手动启动

需要 Python 3.10 或 3.11：

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

## 开源项目

- Pix2Text: https://github.com/breezedeus/Pix2Text
- Pandoc: https://pandoc.org/
- PyPandoc: https://github.com/JessicaTegner/pypandoc

本项目本身不包含 Pix2Text 模型或 Pandoc 二进制；它们在用户首次安装时由各自的软件包下载或安装。
