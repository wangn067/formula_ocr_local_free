import re
import zipfile
from pathlib import Path

docx_path = Path("test_output/result.docx")
xml_path = Path("test_output/document.xml")

with zipfile.ZipFile(docx_path) as z:
    doc_xml = z.read("word/document.xml").decode("utf-8", errors="ignore")

xml_path.write_text(doc_xml, encoding="utf-8")

# 1. OMML 检查
has_omml = "<m:oMath" in doc_xml or "<m:oMathPara" in doc_xml
print(f"包含 OMML: {has_omml}")
print(f"  m:oMath 出现次数: {doc_xml.count('<m:oMath')}")
print(f"  m:oMathPara 出现次数: {doc_xml.count('<m:oMathPara')}")

# 2. 普通文本节点中残留 LaTeX 命令检查
# 用简单方式：把 <m:...> 标签内部去掉，再检查文本节点
# 更精确：找出所有 <w:t> 标签的内容
text_nodes = re.findall(r"<w:t[^>]*>([^<]+)</w:t>", doc_xml)
all_text = " ".join(text_nodes)
print(f"\n普通文本节点总数: {len(text_nodes)}")
print(f"文本节点拼接前 300 字符: {all_text[:300]!r}")

check_cmds = ["$$", r"\textit", r"\textbf", r"\frac", r"\subseteq", r"\subsetneq", r"\mathcal"]
print("\n普通文本节点中残留命令检查:")
for cmd in check_cmds:
    found = cmd in all_text
    print(f"  {cmd}: {'存在' if found else '不存在'}")

# 3. 全文件残留检查（包括标签属性）
print("\n全文件字符串残留检查（含标签/属性）:")
for cmd in check_cmds:
    found = cmd in doc_xml
    print(f"  {cmd}: {'存在' if found else '不存在'}")

# 4. 检查关键 XML 文件存在
with zipfile.ZipFile(docx_path) as z:
    names = z.namelist()
    for key in ["word/styles.xml", "word/settings.xml", "word/theme/theme1.xml", "word/fontTable.xml"]:
        print(f"\n{key}: {'存在' if key in names else '缺失'}")
        if key in names:
            data = z.read(key).decode("utf-8", errors="ignore")
            print(f"  宋体: {'宋体' in data}")
            print(f"  Times New Roman: {'Times New Roman' in data}")
            if key == "word/settings.xml":
                print(f"  m:mathFont: {'m:mathFont' in data}")
