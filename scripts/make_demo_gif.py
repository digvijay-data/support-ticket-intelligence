"""Record a short demo GIF of the running Streamlit app (docs/demo.gif).

Run the app first (`streamlit run app/streamlit_app.py`), then:
    python scripts/make_demo_gif.py [--chrome /path/to/chrome]
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo.gif"
WIDTH = 1000


def grab(page, frames, ms):
    img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    img = img.resize((WIDTH, int(img.height * WIDTH / img.width)), Image.LANCZOS)
    frames.append((img, ms))


def scroll_main(page, y):
    page.evaluate(f"""() => {{ const m = document.querySelector('[data-testid=stMain]') ||
        document.querySelector('section.main'); if (m) m.scrollTo({{top: {y}, behavior: 'instant'}}); }}""")
    page.wait_for_timeout(500)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    frames: list[tuple[Image.Image, int]] = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=args.chrome)
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.goto(args.url, wait_until="networkidle")
        pg.wait_for_selector("text=Analyze ticket", timeout=90_000)
        pg.wait_for_timeout(1500)
        grab(pg, frames, 1500)
        pg.locator("[data-testid=stSelectbox]").first.click()
        pg.wait_for_timeout(600)
        grab(pg, frames, 1300)
        pg.get_by_role("option", name="💳 Double charge (angry)").click()
        pg.wait_for_timeout(900)
        grab(pg, frames, 1300)
        pg.get_by_role("button", name="Analyze ticket").click()
        pg.wait_for_selector("text=Agent brief", timeout=60_000)
        pg.wait_for_timeout(1200)
        grab(pg, frames, 2800)
        scroll_main(pg, 650)
        grab(pg, frames, 2800)
        scroll_main(pg, 0)
        pg.locator("[data-testid=stSelectbox]").first.click()
        pg.get_by_role("option", name="🔐 Account takeover").click()
        pg.wait_for_timeout(700)
        pg.get_by_role("button", name="Analyze ticket").click()
        pg.wait_for_timeout(3000)
        grab(pg, frames, 2600)
        pg.get_by_role("tab", name="📥 Batch triage").click()
        pg.get_by_role("button", name="Use 200 sample tickets").click()
        pg.wait_for_selector("text=Escalation queue", timeout=60_000)
        pg.wait_for_timeout(3000)
        grab(pg, frames, 2600)
        pg.get_by_role("tab", name="📊 Support insights").click()
        pg.wait_for_timeout(4000)
        grab(pg, frames, 2600)
        pg.get_by_role("tab", name="🧪 Model performance").click()
        pg.wait_for_timeout(4000)
        grab(pg, frames, 2800)
        b.close()
    imgs = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f, _ in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], duration=[ms for _, ms in frames],
                 loop=0, optimize=True)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(imgs)} frames)")


if __name__ == "__main__":
    main()
