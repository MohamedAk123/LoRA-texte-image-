"""Capture the running Streamlit interface for the project report."""

from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
assets = root / "assets"
assets.mkdir(parents=True, exist_ok=True)

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        headless=True,
        args=["--no-sandbox"],
    )
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded", timeout=30000)
    page.get_by_text("Découvrez le zellige marocain").wait_for(timeout=30000)
    page.screenshot(path=str(assets / "01_accueil.png"), full_page=True)
    page.locator(".st-key-nav_generator button").click()
    page.get_by_text("Décrivez votre création").wait_for(timeout=30000)
    page.locator('[data-testid="stSelectbox"]').first.wait_for(state="visible", timeout=30000)
    page.screenshot(path=str(assets / "02_generateur.png"), full_page=True)
    browser.close()

print("Captures enregistrées : accueil et générateur.")
