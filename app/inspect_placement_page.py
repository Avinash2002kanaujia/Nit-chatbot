from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(user_agent=(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ))
    page.goto("https://www.nitjsr.ac.in/", timeout=60000, wait_until="domcontentloaded")
    page.wait_for_timeout(5000)
    page.goto("https://www.nitjsr.ac.in/Students/Placements", timeout=60000, wait_until="domcontentloaded")
    page.wait_for_timeout(5000)
    for _ in range(5):
        page.mouse.wheel(0, 1600)
        page.wait_for_timeout(400)

    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    print("URL:", page.url)
    print("\nBUTTONS:")
    for button in soup.find_all(["button"]):
        text = button.get_text(" ", strip=True)
        if text:
            print("BUTTON:", text[:120])

    print("\nANCHORS:")
    for a in soup.find_all("a"):
        text = a.get_text(" ", strip=True)
        href = a.get("href", "")
        if text or href:
            print(f"A: {text[:80]} -> {href}")

    print("\nHEADINGS:")
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        text = tag.get_text(" ", strip=True)
        if text:
            print(tag.name.upper() + ":", text)

    browser.close()
