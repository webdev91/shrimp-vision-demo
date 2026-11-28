"""Screen-record the local Gradio app processing three photos (headless Chromium via Playwright).

    python stage2_weight/record_app.py   -> media/app_demo.mp4 and .gif (not tracked by git)

Starts app.py on 127.0.0.1:7860, drives it like a user would (upload, type the photo's scale, click),
and saves screenshots as video frames. Nothing leaves the machine.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "media"
PHOTOS = ["M2_s34_frame04.png", "M4_s19_frame01.png", "M3_s36_frame10.png"]
W, H = 1280, 760


def wait_up(url, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(url)


def main():
    from playwright.sync_api import sync_playwright
    sys.path.insert(0, str(ROOT))
    from sv.data import load_table
    scale = {Path(p).name: v for p, v in zip(*load_table()[["image", "px_per_cm"]].to_numpy().T)}
    OUT.mkdir(parents=True, exist_ok=True)
    app = subprocess.Popen([sys.executable, str(ROOT / "stage2_weight" / "app.py")], cwd=ROOT)
    frames = []
    try:
        wait_up("http://127.0.0.1:7860/")
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
            pg.goto("http://127.0.0.1:7860/")
            pg.wait_for_timeout(3000)

            def snap(n=1):
                img = np.array(Image.open(__import__("io").BytesIO(pg.screenshot())).convert("RGB"))
                frames.extend([img] * n)

            snap(6)
            for name in PHOTOS:
                clear = pg.locator("button[aria-label='Clear']")
                if clear.count():
                    clear.first.click()
                    pg.wait_for_timeout(500)
                pg.locator("input[type=file]").first.set_input_files(str(ROOT / "assets" / "samples" / name))
                pg.wait_for_timeout(1200)
                snap(6)
                box = pg.get_by_label("Scale (px/cm; length and area only)")
                box.fill(f"{float(scale[name]):.2f}")
                pg.wait_for_timeout(400)
                snap(4)
                pg.get_by_role("button", name="Estimate weight").click()
                t0 = time.time()
                while time.time() - t0 < 30:
                    snap(1)
                    pg.wait_for_timeout(150)
                    if pg.locator("text=Estimated weight:").count():
                        break
                pg.wait_for_timeout(800)
                snap(22)
            b.close()
    finally:
        app.terminate()
    # 1080 px wide for LinkedIn
    out = [np.array(Image.fromarray(f).resize((1080, int(f.shape[0] * 1080 / f.shape[1])), Image.LANCZOS)) for f in frames]
    fps = 8
    imageio.mimsave(OUT / "app_demo.mp4", out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    pil = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in out]
    pil[0].save(OUT / "app_demo.gif", save_all=True, append_images=pil[1:], duration=int(1000 / fps), loop=0,
                optimize=True)
    for f in OUT.glob("app_demo.*"):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB", f"{len(out) / fps:.1f} s")


if __name__ == "__main__":
    main()
