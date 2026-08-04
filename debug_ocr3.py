# -*- coding: utf-8 -*-
"""Check Pix2Text API for layout info."""
import sys
sys.path.insert(0, ".")

from PIL import Image
from hybrid_ocr import _get_p2t

img = Image.open("test_assets/math_13_14.jpg")
p2t = _get_p2t()

# Check what recognize returns
result = p2t.recognize(img)
print("recognize returns:", type(result).__name__)
print("Content (first 500 chars):")
print(result[:500])

# Check recognize_page
print("\n\n--- recognize_page ---")
try:
    doc = p2t.recognize_page(img)
    print("recognize_page returns:", type(doc).__name__)
    print("Attributes:", [a for a in dir(doc) if not a.startswith('_')])
    pages = getattr(doc, "pages", [])
    print("pages:", len(pages))
    for i, page in enumerate(pages):
        print(f"  page {i}:")
        elements = getattr(page, "elements", [])
        for j, ele in enumerate(elements):
            print(f"    ele {j}: type={getattr(ele, 'type', '?')}, text={str(getattr(ele, 'text', ''))[:80]}")
except Exception as ex:
    import traceback
    print(f"Error: {ex}")
    traceback.print_exc()