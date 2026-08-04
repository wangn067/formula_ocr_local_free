# -*- coding: utf-8 -*-
"""Check Page element structure."""
import sys
sys.path.insert(0, ".")

from PIL import Image
from hybrid_ocr import _get_p2t

img = Image.open("test_assets/math_13_14.jpg")
p2t = _get_p2t()

page = p2t.recognize_page(img)
print("Page type:", type(page).__name__)
print("Page elements count:", len(page.elements))

for i, ele in enumerate(page.elements):
    print(f"\nElement {i}:")
    print(f"  type: {type(ele).__name__}")
    print(f"  attrs: {[a for a in dir(ele) if not a.startswith('_')]}")
    print(f"  ele.type: {getattr(ele, 'type', '?')}")
    print(f"  ele.text: {str(getattr(ele, 'text', ''))[:120]}")
    box = getattr(ele, 'box', None)
    print(f"  ele.box: {box}")
    score = getattr(ele, 'score', None)
    print(f"  ele.score: {score}")
    try:
        d = ele.to_dict()
        print(f"  to_dict: {d}")
    except Exception as ex:
        print(f"  to_dict error: {ex}")