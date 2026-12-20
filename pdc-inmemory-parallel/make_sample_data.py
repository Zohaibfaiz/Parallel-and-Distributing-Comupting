"""Generates the sample test images in sample_data/images/ (run once; already included in the repo)."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

root = Path(__file__).parent / "sample_data"
(root / "images").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
H, W = 720, 1280
for i in range(24):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    f = rng.uniform(.004, .02, 4)
    r = 127 + 127 * np.sin(x * f[0] + i)
    g = 127 + 127 * np.sin(y * f[1] + i * .5)
    b = 127 + 127 * np.sin((x + y) * f[2] + f[3] * 50)
    im = Image.fromarray(np.stack([r, g, b], -1).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(18):
        x0, y0 = int(rng.integers(0, W - 200)), int(rng.integers(0, H - 200))
        s = int(rng.integers(60, 260))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        (d.ellipse if rng.random() < .5 else d.rectangle)((x0, y0, x0 + s, y0 + s), outline=col, width=6)
    im.filter(ImageFilter.GaussianBlur(.8)).save(root / "images" / f"sample_{i:02d}.jpg", quality=88)

print("done")
