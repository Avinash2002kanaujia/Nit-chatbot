"""Inspect the NIT JSR placement overview page and its sub-nav links."""
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(user_agent=(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ))

    # Load home first
    print("Loading home...")
    page.goto("https://www.nitjsr.ac.in/", timeout=60000, wait_until="domcontentloaded")
    page.wait_for_timeout(5000)

    # Navigate to placements overview via click
    print("Clicking Placements nav link...")
    page.click("text=Placements", timeout=5000)
    page.wait_for_timeout(4000)
    for _ in range(4):
        page.mouse.wheel(0, 1500)
        page.wait_for_timeout(300)
    page.wait_for_timeout(1000)

    print(f"Current URL: {page.url}")
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    print("\nAll links:")
    for a in soup.find_all("a"):
        href = a.get("href", "")
        text = a.get_text(strip=True)
        if text and href:
            print(f"  [{text[:60]}] -> {href}")

    print("\n--- Content (first 3000 chars) ---")
    lines = [l.strip() for l in soup.get_text(separator="\n", strip=True).splitlines() if l.strip()]
    print("\n".join(lines[:80]))

    browser.close()

