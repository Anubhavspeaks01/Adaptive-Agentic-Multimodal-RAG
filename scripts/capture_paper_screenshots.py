"""Automated script to capture pristine high-resolution Streamlit screenshots for the research paper."""

import time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUTPUT_DIR = Path("/Users/anubhavsingh/Adaptive-Agentic-Multimodal-RAG")
PAPER_FIGURES_DIR = OUTPUT_DIR / "paper_figures"
CHATBOT_DIR = Path("/Users/anubhavsingh/chatbot_medical")

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def capture_screenshots():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME_PATH,
            headless=True,
            args=["--disable-web-security", "--allow-running-insecure-content"]
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 960},
            device_scale_factor=2,  # 2x Retina resolution
        )
        page = context.new_page()

        print("1. Loading Streamlit on http://localhost:8501...")
        page.goto("http://localhost:8501", wait_until="networkidle", timeout=45000)
        time.sleep(3)

        # Inject CSS to clean up UI (remove agent popover, deploy button, github corner)
        clean_css = """
        [data-testid="stToolbar"], 
        [data-testid="stDecoration"], 
        .stDeployButton, 
        [class*="Toast"], 
        [class*="popover"], 
        div:has(> button:has-text("Don't show again")),
        div:has(> p:has-text("Help agents write better apps")) { 
            display: none !important; 
        }
        """
        page.add_style_tag(content=clean_css)
        time.sleep(1)

        # -------------------------------------------------------------
        # Screenshot 1: screenshot_ui.png (Fig. 3)
        # -------------------------------------------------------------
        print("2. Capturing screenshot_ui.png (Fig. 3)...")
        sample_query = "Compare the efficiency in Table 1 on page 4 with the architecture in Figure 2."
        text_input = page.locator("input[aria-label='Ask a question about the document:']")
        text_input.click()
        text_input.fill(sample_query)
        time.sleep(1)

        ui_path = OUTPUT_DIR / "screenshot_ui.png"
        page.screenshot(path=str(ui_path), full_page=False)
        page.screenshot(path=str(PAPER_FIGURES_DIR / "screenshot_ui.png"), full_page=False)
        page.screenshot(path=str(CHATBOT_DIR / "screenshot_ui.png"), full_page=False)
        print(f"   ✔ Saved screenshot_ui.png ({ui_path.stat().st_size} bytes)")

        # -------------------------------------------------------------
        # Execute Query
        # -------------------------------------------------------------
        print("3. Executing Ask Question for agentic verification...")
        ask_btn = page.locator("button:has-text('Ask Question')")
        ask_btn.click()

        # Wait for pipeline to finish
        page.wait_for_selector(".vcs-box", timeout=90000)
        time.sleep(2)
        print("   Pipeline complete!")

        # Re-inject clean CSS just in case
        page.add_style_tag(content=clean_css)

        # -------------------------------------------------------------
        # Screenshot 3: screenshot_verification.png (Fig. 5)
        # -------------------------------------------------------------
        print("4. Capturing screenshot_verification.png (Fig. 5)...")
        # Scroll to focus on VCS score, Status, Response, and Claims table
        page.evaluate("window.scrollTo(0, 240);")
        time.sleep(1)

        verif_path = OUTPUT_DIR / "screenshot_verification.png"
        page.screenshot(path=str(verif_path), full_page=False)
        page.screenshot(path=str(PAPER_FIGURES_DIR / "screenshot_verification.png"), full_page=False)
        page.screenshot(path=str(CHATBOT_DIR / "screenshot_verification.png"), full_page=False)
        print(f"   ✔ Saved screenshot_verification.png ({verif_path.stat().st_size} bytes)")

        # -------------------------------------------------------------
        # Screenshot 2: screenshot_evidence.png (Fig. 4)
        # -------------------------------------------------------------
        print("5. Capturing screenshot_evidence.png (Fig. 4)...")
        # Scroll down to Grounded Evidence Trail
        page.evaluate("window.scrollTo(0, 650);")
        time.sleep(1)
        expander = page.locator("text=Grounded Evidence Trail")
        if expander.count() > 0:
            expander.first.click()
            time.sleep(2)
            page.evaluate("window.scrollTo(0, 720);")
            time.sleep(1)

        ev_path = OUTPUT_DIR / "screenshot_evidence.png"
        page.screenshot(path=str(ev_path), full_page=False)
        page.screenshot(path=str(PAPER_FIGURES_DIR / "screenshot_evidence.png"), full_page=False)
        page.screenshot(path=str(CHATBOT_DIR / "screenshot_evidence.png"), full_page=False)
        print(f"   ✔ Saved screenshot_evidence.png ({ev_path.stat().st_size} bytes)")

        browser.close()
        print("🎉 All 3 pristine UI screenshots captured!")

if __name__ == "__main__":
    capture_screenshots()
