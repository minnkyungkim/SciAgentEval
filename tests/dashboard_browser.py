"""Optional real-browser test (Playwright Chromium, no internet for file navigation).

Set SCIEVAL_CHROMIUM_PATH to a compatible installed Chromium binary if needed.
Run from repository root: python tests/dashboard_browser.py
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
opts={"headless":True,"args":["--no-sandbox","--disable-dev-shm-usage"]}
if os.getenv("SCIEVAL_CHROMIUM_PATH"):opts["executable_path"]=os.environ["SCIEVAL_CHROMIUM_PATH"]
with sync_playwright() as p:
    browser=p.chromium.launch(**opts)
    errors=[];external=[]
    for entry in ("SciAgentEval_Dashboard.html","docs/index.html"):
        for width,height in ((1440,900),(390,844)):
            page=browser.new_page(viewport={"width":width,"height":height},device_scale_factor=1)
            page.on("pageerror",lambda exc:errors.append(str(exc)))
            page.on("request",lambda req:external.append(req.url) if req.url.startswith(("https://","http://")) else None)
            page.goto((ROOT/entry).as_uri(),wait_until="load")
            expect(page.locator("h1")).to_contain_text("Evaluate the model.")
            expect(page.locator("#caseCount")).to_contain_text("of 500")
            expect(page.locator("#genCount")).to_contain_text("of 48")
            expect(page.locator("#pairCount")).to_contain_text("of 192")
            expect(page.locator("#nliCount")).to_contain_text("of 48")
            old=page.locator("#caseRows tr").first.inner_text()
            page.locator("#next").click();assert page.locator("#caseRows tr").first.inner_text()!=old
            page.locator("#change").select_option("regressed");expect(page.locator("#caseCount")).to_contain_text("of 51")
            page.locator("#genModel").select_option("qwen");page.locator("#genCitation").select_option("valid");expect(page.locator("#genCount")).to_have_text("No matching records")
            page.locator("#genCitation").select_option("invalid");expect(page.locator("#genCount")).to_contain_text("of 24")
            page.locator("#pairModel").select_option("qwen");page.locator("#pairChoice").select_option("U");expect(page.locator("#pairCount")).to_contain_text("of 64")
            page.locator("#nliSource").select_option("generated");page.locator("#nliPrediction").select_option("C");expect(page.locator("#nliCount")).to_contain_text("of 6")
            page.locator("details summary").click();page.locator("#judgeFilter").select_option("incorrect");expect(page.locator("#judgeRows tr")).to_have_count(4)
            # Responsive tables may scroll locally; the whole document must not overflow.
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+2"),f"horizontal overflow at {entry}, {width}"
            if folder:=os.getenv("SCIEVAL_SCREENSHOTS_DIR"):
                out=Path(folder);out.mkdir(parents=True,exist_ok=True)
                page.reload();page.evaluate("window.scrollTo(0,0)");page.screenshot(path=str(out/f"{Path(entry).stem}-{width}.png"),full_page=True)
            page.close()
    browser.close()
    assert not errors,errors
    assert not external,external
print("PASS: standalone and Pages dashboard in Chromium; desktop/mobile; live interactions; no unexpected external requests or JS errors.")
