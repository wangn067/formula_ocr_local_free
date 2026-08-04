# -*- coding: utf-8 -*-
"""快速检查 Page 元素类型。"""
import sys
sys.path.insert(0, ".")

from PIL import Image
from hybrid_ocr import _get_p2t

img = Image.open("test_assets/math_13_14.jpg")
p2t = _get_p2t()

page = p2t.recognize_page(img)
print("Page elements count:", len(page.elements))
for i, ele in enumerate(page.elements):
    etype = getattr(ele, "type", "?")
    text = str(getattr(ele, "text", ""))[:80]
    box = getattr(ele, "box", None)
    print(f"  [{i}] type='{etype}' text='{text}' box={box}")