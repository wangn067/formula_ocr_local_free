# -*- coding: utf-8 -*-
import zipfile
from pathlib import Path

ref = Path("reference.docx")
print("reference.docx exists:", ref.exists(), "size:", ref.stat().st_size if ref.exists() else 0)
if ref.exists():
    with zipfile.ZipFile(ref) as z:
        names = z.namelist()
        for key in ["word/styles.xml", "word/settings.xml", "word/theme/theme1.xml", "word/fontTable.xml"]:
            print(f"{key}: {'存在' if key in names else '缺失'}")
        if "word/styles.xml" in names:
            data = z.read("word/styles.xml").decode("utf-8", errors="ignore")
            print("styles.xml 宋体:", "宋体" in data)
            print("styles.xml Times New Roman:", "Times New Roman" in data)
            print("styles.xml A4 (11906):", "11906" in data)
            print("styles.xml sz=24:", 'w:val="24"' in data)
        if "word/settings.xml" in names:
            data = z.read("word/settings.xml").decode("utf-8", errors="ignore")
            print("settings.xml mathFont:", "m:mathFont" in data)
        if "word/document.xml" in names:
            data = z.read("word/document.xml").decode("utf-8", errors="ignore")
            print("document.xml A4 (11906):", "11906" in data)
            print("document.xml A4 (16838):", "16838" in data)
        if "word/theme/theme1.xml" in names:
            data = z.read("word/theme/theme1.xml").decode("utf-8", errors="ignore")
            print("theme1.xml 宋体:", "宋体" in data)
            print("theme1.xml Times New Roman:", "Times New Roman" in data)
