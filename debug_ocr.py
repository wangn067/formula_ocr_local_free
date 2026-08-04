# -*- coding: utf-8 -*-
"""Debug script to diagnose OCR issues."""
import sys
sys.path.insert(0, ".")

from PIL import Image
from app import preprocess_image, crop_question_regions
from hybrid_ocr import hybrid_ocr

img = Image.open("test_assets/math_13_14.jpg")
print("Original:", img.size, img.mode)

processed = preprocess_image(img)
print("Processed:", processed.size, processed.mode)

regions = crop_question_regions(processed)
print("Regions found:", len(regions))
for i, r in enumerate(regions):
    print(f"  Region {i}: size={r['image'].size}, y_start={r['y_start']}, y_end={r['y_end']}")

# Try hybrid_ocr directly on the original image
print()
print("Trying hybrid_ocr on original image (RGB)...")
try:
    elements = hybrid_ocr(img)
    print(f"  Elements: {len(elements)}")
    for e in elements[:10]:
        print(f"    {e['type']}: {e['text'][:80]}")
except Exception as ex:
    import traceback
    print(f"  Error: {ex}")
    traceback.print_exc()

# Try hybrid_ocr on preprocessed image
print()
print("Trying hybrid_ocr on preprocessed image (grayscale)...")
try:
    elements2 = hybrid_ocr(processed)
    print(f"  Elements: {len(elements2)}")
    for e in elements2[:10]:
        print(f"    {e['type']}: {e['text'][:80]}")
except Exception as ex:
    import traceback
    print(f"  Error: {ex}")
    traceback.print_exc()