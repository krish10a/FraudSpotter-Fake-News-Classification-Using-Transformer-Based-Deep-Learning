"""
Visual QA and Screenshot Automation Script for FraudSpotter Research Console.
Captures high-resolution, full-page screenshots of all pages, interaction states,
and evaluation charts into artifacts/ui_screenshots/.
"""

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "artifacts" / "ui_screenshots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://localhost:8501"


def capture_all():
    print(f"[Visual QA] Starting capture run targeting {BASE_URL}...")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 900})
        page = context.new_page()

        # -------------------------------------------------------------
        # 1. Overview Page
        # -------------------------------------------------------------
        print("  -> Loading Overview page...")
        page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
        time.sleep(3)
        page.screenshot(path=str(OUTPUT_DIR / "overview.png"))
        print("     [SAVED] overview.png")

        # -------------------------------------------------------------
        # 2. News Classifier (Empty State)
        # -------------------------------------------------------------
        print("  -> Navigating to News Classifier...")
        # Click sidebar nav item
        nav_clf = page.locator("text=News Classifier").first
        if nav_clf.is_visible():
            nav_clf.click()
        else:
            page.goto(f"{BASE_URL}/Classifier", wait_until="networkidle")
        time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "classifier_empty.png"))
        print("     [SAVED] classifier_empty.png")

        # -------------------------------------------------------------
        # 3. News Classifier (Result State)
        # -------------------------------------------------------------
        print("  -> Testing single article prediction...")
        # Click preset button
        btn_sample = page.locator("button:has-text('Sample: WELFake Labelled REAL')").first
        if btn_sample.is_visible():
            btn_sample.click()
            time.sleep(1)

        # Submit form
        btn_analyze = page.locator("button:has-text('Analyze Article')").first
        if btn_analyze.is_visible():
            btn_analyze.click()
            # Wait for prediction result card
            time.sleep(4)
        page.screenshot(path=str(OUTPUT_DIR / "classifier_result.png"))
        print("     [SAVED] classifier_result.png")

        # -------------------------------------------------------------
        # 4. Batch Classifier Tab
        # -------------------------------------------------------------
        print("  -> Switching to Batch Classification tab...")
        tab_batch = page.locator("button[role='tab']:has-text('Batch Classification')").first
        if tab_batch.is_visible():
            tab_batch.click()
            time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "batch_classifier.png"))
        print("     [SAVED] batch_classifier.png")

        # -------------------------------------------------------------
        # 5. Explainability Studio (Input State)
        # -------------------------------------------------------------
        print("  -> Navigating to Explainability Studio...")
        nav_exp = page.locator("text=Explainability Studio").first
        if nav_exp.is_visible():
            nav_exp.click()
        else:
            page.goto(f"{BASE_URL}/Explainability", wait_until="networkidle")
        time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "explainability_input.png"))
        print("     [SAVED] explainability_input.png")

        # -------------------------------------------------------------
        # 6. Explainability Studio (Result State)
        # -------------------------------------------------------------
        print("  -> Computing Captum Integrated Gradients explanation...")
        btn_compute = page.locator("button:has-text('Compute Token Attributions')").first
        if btn_compute.is_visible():
            btn_compute.click()
            # Wait for Captum computation (~5-8s)
            time.sleep(8)
        page.screenshot(path=str(OUTPUT_DIR / "explainability_result.png"))
        print("     [SAVED] explainability_result.png")

        # -------------------------------------------------------------
        # 7. Model Insights (CPU Performance)
        # -------------------------------------------------------------
        print("  -> Navigating to Model Insights...")
        nav_ins = page.locator("text=Model Insights").first
        if nav_ins.is_visible():
            nav_ins.click()
        else:
            page.goto(f"{BASE_URL}/Model_Insights", wait_until="networkidle")
        time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "model_insights_cpu.png"))
        print("     [SAVED] model_insights_cpu.png")

        # -------------------------------------------------------------
        # 8. Model Insights (Calibration)
        # -------------------------------------------------------------
        print("  -> Switching to Probability Calibration tab...")
        tab_calib = page.locator("button[role='tab']:has-text('Probability Calibration')").first
        if tab_calib.is_visible():
            tab_calib.click()
            time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "model_insights_calibration.png"))
        print("     [SAVED] model_insights_calibration.png")

        # -------------------------------------------------------------
        # 9. Model Insights (INT8 Parity)
        # -------------------------------------------------------------
        print("  -> Switching to INT8 Parity tab...")
        tab_parity = page.locator("button[role='tab']:has-text('INT8 Numerical Parity')").first
        if tab_parity.is_visible():
            tab_parity.click()
            time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "model_insights_int8.png"))
        print("     [SAVED] model_insights_int8.png")

        # -------------------------------------------------------------
        # 10. Experiments (Model Comparison)
        # -------------------------------------------------------------
        print("  -> Navigating to Experiments Registry...")
        nav_exp_reg = page.locator("text=Experiments").first
        if nav_exp_reg.is_visible():
            nav_exp_reg.click()
        else:
            page.goto(f"{BASE_URL}/Experiments", wait_until="networkidle")
        time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "experiments_comparison.png"))
        print("     [SAVED] experiments_comparison.png")

        # -------------------------------------------------------------
        # 11. Experiments (Shortcut-Robustness)
        # -------------------------------------------------------------
        print("  -> Switching to Shortcut-Robustness tab...")
        tab_rob = page.locator("button[role='tab']:has-text('Shortcut-Robustness')").first
        if tab_rob.is_visible():
            tab_rob.click()
            time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "experiments_robustness.png"))
        print("     [SAVED] experiments_robustness.png")

        # -------------------------------------------------------------
        # 12. About & Architecture
        # -------------------------------------------------------------
        print("  -> Navigating to About & Architecture...")
        nav_abt = page.locator("text=About & Architecture").first
        if nav_abt.is_visible():
            nav_abt.click()
        else:
            page.goto(f"{BASE_URL}/About", wait_until="networkidle")
        time.sleep(2)
        page.screenshot(path=str(OUTPUT_DIR / "about_architecture.png"))
        print("     [SAVED] about_architecture.png")

        browser.close()
        print("\n[SUCCESS] All 12 visual QA screenshots captured successfully!")


if __name__ == "__main__":
    capture_all()
