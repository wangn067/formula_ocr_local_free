# -*- coding: utf-8 -*-
"""Debug Pix2Text output structure."""
import sys
sys.path.insert(0, ".")

from PIL import Image
from hybrid_ocr import _get_p2t, _extract_layout_elements

img = Image.open("test_assets/math_13_14.jpg")
print("Image:", img.size, img.mode)

p2t = _get_p2t()
print("\nCalling p2t.recognize...")
doc = p2t.recognize(img)
print(f"doc type: {type(doc)}")
print(f"doc attributes: {[a for a in dir(doc) if not a.startswith('_')]}")

# Check pages
pages = getattr(doc, "pages", [])
print(f"\npages count: {len(pages)}")
for i, page in enumerate(pages):
    print(f"  page {i} type: {type(page)}")
    print(f"  page {i} attrs: {[a for a in dir(page) if not a.startswith('_')]}")
    elements = getattr(page, "elements", [])
    print(f"  page {i} elements count: {len(elements)}")
    for j, ele in enumerate(elements):
        print(f"    element {j}: type={type(ele).__name__}")
        print(f"      type attr: {getattr(ele, 'type', 'N/A')}")
        print(f"      text: {str(getattr(ele, 'text', ''))[:100]}")
        print(f"      box: {getattr(ele, 'box', 'N/A')}")
        try:
            d = ele.to_dict()
            print(f"      to_dict keys: {list(d.keys())}")
        except Exception as ex:
            print(f"      to_dict error: {ex}")

# Now check _extract_layout_elements
print("\n\n_extract_layout_elements result:")
elems = _extract_layout_elements(doc, img)
print(f"  count: {len(elems)}")
for e in elems[:5]:
    print(f"  {e}")