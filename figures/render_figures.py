"""Renders Figures 4 and 6-9 from the data written by run_figure_data.py.

Fills each HTML template with its JSON data and saves an HTML and a PNG file in
figures/output/. The PNG step needs Playwright with Chromium; use --html-only to
skip it.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "figure_data"
TEMPLATES = ROOT / "figures" / "templates"
OUT = ROOT / "figures" / "output"

# output name -> (template, data file)
FIGURES = {
    "figure_04": ("loss_curve.html", "loss.json"),
    "figure_06": ("feature_contribution.html", "contrib.json"),
    "figure_07": ("feature_profile.html", "profile.json"),
    "figure_08": ("control_chart.html", "control.json"),
    "figure_09": ("score_density.html", "kde.json"),
}
SCALE = 4  # device pixels per CSS pixel; equals DPR in the templates


def build_html():
    OUT.mkdir(parents=True, exist_ok=True)
    pages = []
    for name, (template, data) in FIGURES.items():
        if not (DATA / data).exists():
            raise SystemExit(f"Run experiments/run_figure_data.py first: {DATA / data} is missing.")
        values = json.loads((DATA / data).read_text())
        html = (TEMPLATES / template).read_text(encoding="utf-8")
        page = OUT / f"{name}.html"
        page.write_text(html.replace("__DATA_JSON__", json.dumps(values)), encoding="utf-8")
        pages.append(page)
        print(f"wrote {page}")
    return pages


def save_png(pages):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=SCALE)
        tab = context.new_page()
        for page in pages:
            tab.goto(page.as_uri(), wait_until="load")
            tab.locator("canvas").first.screenshot(path=str(page.with_suffix(".png")))
            print(f"wrote {page.with_suffix('.png')}")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true", help="skip the PNG export")
    args = parser.parse_args()
    built = build_html()
    if not args.html_only:
        save_png(built)
