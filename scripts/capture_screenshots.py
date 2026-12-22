"""Capture README screenshots of the running Streamlit app.

1. pip install playwright && playwright install chromium   (or pass --chrome /path/to/chrome)
2. streamlit run app/streamlit_app.py         (in another terminal, without an API key)
3. python scripts/capture_screenshots.py

The API screenshots (07, 08) are taken from http://localhost:8000/docs with `uvicorn api.main:app`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def pick_example(page, label: str) -> None:
    page.locator("[data-testid=stSelectbox]").first.click()
    page.get_by_role("option", name=label).click()
    page.wait_for_timeout(800)


def capture_app(page, url: str) -> None:
    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("text=Analyze ticket", timeout=90_000)
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "01_home.png")

    pick_example(page, "💳 Double charge (angry)")
    page.get_by_role("button", name="Analyze ticket").click()
    page.wait_for_selector("text=Agent brief", timeout=60_000)
    page.set_viewport_size({"width": 1440, "height": 1400})
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "02_triage_result.png")

    page.set_viewport_size({"width": 1440, "height": 900})
    pick_example(page, "🔐 Account takeover")
    page.get_by_role("button", name="Analyze ticket").click()
    page.wait_for_timeout(3000)
    page.get_by_text("Model details").click()
    page.wait_for_timeout(1200)
    page.screenshot(path=OUT / "03_security_escalation.png")

    page.set_viewport_size({"width": 1440, "height": 1150})
    page.get_by_role("tab", name="🏦 Real bank messages").click()
    page.wait_for_selector("text=Handled automatically", timeout=90_000)
    page.wait_for_timeout(2500)
    page.screenshot(path=OUT / "09_real_messages.png")

    page.set_viewport_size({"width": 1440, "height": 1750})
    page.get_by_role("tab", name="📥 Batch triage").click()
    page.get_by_role("button", name="Use 200 sample tickets").click()
    page.wait_for_selector("text=Escalation queue", timeout=60_000)
    page.wait_for_timeout(3500)
    page.screenshot(path=OUT / "04_batch_triage.png", clip={"x": 0, "y": 0, "width": 1440, "height": 1480})

    page.get_by_role("tab", name="📊 Support insights").click()
    page.wait_for_timeout(4500)
    page.screenshot(path=OUT / "05_support_insights.png", clip={"x": 0, "y": 0, "width": 1440, "height": 1670})

    page.get_by_role("tab", name="🧪 Model performance").click()
    page.set_viewport_size({"width": 1440, "height": 1800})
    page.wait_for_timeout(4000)
    page.screenshot(path=OUT / "06_model_performance.png")


def capture_api(page, url: str) -> None:
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"{url}/docs", wait_until="networkidle")
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "07_api_docs.png")
    page.get_by_text("/v1/tickets/analyze").click()
    page.get_by_role("button", name="Try it out").click()
    page.locator("textarea.body-param__text").fill(
        '{\n  "description": "Rs 2999 debited twice from my UPI for order SN4839201! '
        'This is the third time I am contacting you.",\n  "customer_tier": "Premium",\n'
        '  "channel": "Chat",\n  "with_llm": false,\n  "n_similar": 1\n}')
    page.get_by_role("button", name="Execute").click()
    page.wait_for_timeout(2500)
    page.locator(".opblock-post").first.screenshot(path=OUT / "08_api_response.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app-url", default="http://localhost:8501")
    ap.add_argument("--api-url", default="", help="e.g. http://localhost:8000 to also capture the API docs")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary (optional)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        capture_app(page, args.app_url)
        if args.api_url:
            capture_api(page, args.api_url)
        browser.close()
    print(f"Saved screenshots to {OUT}")


if __name__ == "__main__":
    main()
