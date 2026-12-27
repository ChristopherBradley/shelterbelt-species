"""Open the built page from disk (file://) in a headless browser, work the controls, save screenshots and print any page errors.

Usage: PLAYWRIGHT_BROWSERS_PATH=/scratch/xe2/cb8590/envs/ms-playwright <playwright python> check_app.py page.html outdir "Suburb name"
"""
import os, sys
from playwright.sync_api import sync_playwright
page, out, suburb = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--disable-dev-shm-usage"])
    pg = b.new_page(viewport={"width": 1300, "height": 820})
    errs, bad = [], []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.on("requestfailed", lambda r: bad.append(r.url[:140]))
    pg.goto("file://" + page); pg.wait_for_timeout(9000); pg.screenshot(path=f"{out}/1_all.png")
    print("errors on opening", errs[:5])
    print("decoded", pg.evaluate("[APP.SETS.R.f.length, APP.SETS.N.f.length, APP.lonlat(692500, 6095500)]"))
    pg.select_option("#suburb", label=suburb); pg.wait_for_timeout(9000); pg.screenshot(path=f"{out}/2_suburb.png")
    print("stats", pg.inner_text("#stats").replace("\n", " "))
    pg.click("#next"); pg.wait_for_timeout(8000); pg.screenshot(path=f"{out}/3_removed.png"); print("pick", pg.inner_text("#pick"))
    g = pg.locator("#grip").bounding_box(); pg.mouse.move(g["x"] + 20, g["y"] + 20); pg.mouse.down(); pg.mouse.move(g["x"] - 180, g["y"] + 30, steps=6); pg.mouse.up()
    pg.click("#next"); pg.wait_for_timeout(7000); pg.screenshot(path=f"{out}/4_dragged.png"); print("bar", pg.evaluate("document.getElementById('bar').style.left"))
    pg.check("#stepN"); pg.click("#next"); pg.wait_for_timeout(7000); pg.screenshot(path=f"{out}/5_new.png"); print("pick", pg.inner_text("#pick"))
    pg.mouse.click(800, 420); pg.wait_for_timeout(500)
    pg.evaluate("document.getElementById('hmin').value = 12; document.getElementById('hmin').dispatchEvent(new Event('input')); document.getElementById('hmin').dispatchEvent(new Event('change'))")
    print("after height filter", pg.inner_text("#pos")); pg.set_viewport_size({"width": 420, "height": 800}); pg.wait_for_timeout(3000); pg.screenshot(path=f"{out}/6_narrow.png")
    print("errors", errs[:10]); print("failed requests", len(bad), bad[:4]); b.close()
