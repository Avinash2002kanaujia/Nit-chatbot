"""
Scrape all placement data from NIT Jamshedpur official website.
NIT JSR is a React SPA - must load home first then navigate client-side.
Saves results to placement_data.json and merges into combined_scraped_data.json.
Deletes old chroma_db directory to force a fresh vector DB rebuild.
"""

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json, time, os, shutil

from data_paths import ensure_scraped_data_dir, scraped_data_path

BASE_DIR         = os.path.dirname(__file__)
OUT_FILE         = scraped_data_path("placement_data.json")
COMBINED_FILE    = scraped_data_path("combined_scraped_data.json")
CHROMA_DB_DIR    = os.path.join(BASE_DIR, "chroma_db")

HOME_URL = "https://www.nitjsr.ac.in/"

# All official NIT JSR placement pages to scrape
# NOTE: The site is a React SPA. Home page must be loaded first.
# After home is loaded, navigate to each sub-path via page.goto().
PLACEMENT_PAGES = [
    ("https://www.nitjsr.ac.in/Students/Placements",                     "placement_overview"),
    ("https://www.nitjsr.ac.in/Students/Placements/Placement_Stats",     "placement_statistics"),
    ("https://www.nitjsr.ac.in/Students/Placements/Our_Recruiters",      "placement_recruiters"),
    ("https://www.nitjsr.ac.in/Students/Placements/Top_Recruiter",       "placement_top_recruiters"),
    ("https://www.nitjsr.ac.in/Students/Placements/Placement_Procedure", "placement_procedure"),
    ("https://www.nitjsr.ac.in/Students/Placements/Placement_Brochure",  "placement_brochure"),
    ("https://www.nitjsr.ac.in/Students/Placements/Summer_Internship",   "placement_internship"),
    ("https://www.nitjsr.ac.in/Students/Placements/Training_and_Placement", "placement_contact"),
    ("https://www.nitjsr.ac.in/Students/Placements/Alumni_Speak",        "placement_alumni"),
]

# Additional pages that sometimes contain placement info
EXTRA_PAGES = [
    ("https://www.nitjsr.ac.in/Students/",                               "placement_student_info"),
]



def table_to_text(tables: list) -> str:
    """Convert extracted tables to readable text."""
    lines = []
    for tbl in tables:
        if tbl.get("headers"):
            lines.append("Headers: " + " | ".join(tbl["headers"]))
        lines.append(tbl["text"])
        lines.append("")
    return "\n".join(lines)


def navigate_and_scrape(page, url: str, category: str) -> dict | None:
    """Navigate to URL from current page context (SPA routing), scrape content."""
    try:
        page.goto(url, timeout=60000, wait_until="domcontentloaded")
        page.wait_for_timeout(4000)
        # Scroll to trigger lazy loading
        for _ in range(5):
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(400)
        page.wait_for_timeout(1000)

        html = page.content()
        soup = BeautifulSoup(html, "html.parser")

        # Remove nav/footer/script noise
        for tag in soup.select("nav, footer, script, style, header"):
            tag.decompose()

        # Extract tables before removing them
        tables = []
        for tbl_idx, table in enumerate(soup.find_all("table")):
            rows = []
            headers = [th.get_text(strip=True) for th in table.find_all("th")]
            for tr in table.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if any(cells):
                    rows.append(cells)
            if rows:
                tables.append({
                    "table_index": tbl_idx,
                    "headers": headers,
                    "rows": rows,
                    "text": "\n".join([" | ".join(r) for r in rows])
                })

        # Check for "Page not found" error
        page_text = soup.get_text(separator="\n", strip=True)
        if "Page not found" in page_text and len(page_text) < 1000:
            print(f"    ✗ Page not found (SPA 404)")
            return None

        # Get main content
        main = soup.select_one("main, #main-content, .main-content, .content-area, article, .page-content, #content")
        if main:
            text_content = main.get_text(separator="\n", strip=True)
        else:
            text_content = page_text

        lines = [ln.strip() for ln in text_content.splitlines() if ln.strip()]
        text_content = "\n".join(lines)

        # Append table text
        table_text = table_to_text(tables)
        if table_text.strip():
            text_content += "\n\n--- Tables ---\n" + table_text

        return {
            "url": url,
            "category": category,
            "content": text_content,
            "tables": tables,
            "char_count": len(text_content.strip()),
        }
    except Exception as exc:
        print(f"    Error: {exc}")
        return None


def run():
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = ctx.new_page()

        # ── CRITICAL: Load home page first to initialize the React SPA ──
        print("=== Loading home page to initialize React SPA ===")
        page.goto(HOME_URL, timeout=60000, wait_until="domcontentloaded")
        page.wait_for_timeout(5000)
        print(f"  Home loaded: {len(page.content())} chars")

        all_pages = PLACEMENT_PAGES + EXTRA_PAGES
        print(f"\n=== Scraping {len(all_pages)} placement pages ===")

        for url, category in all_pages:
            print(f"\n  [{category}] {url}")
            result = navigate_and_scrape(page, url, category)

            if result and result["char_count"] > 300:
                results.append(result)
                print(f"    ✓ Saved ({result['char_count']} chars, {len(result['tables'])} table(s))")
            elif result:
                print(f"    ✗ Too short ({result['char_count']} chars), skipping")

        browser.close()

    # Save raw placement data
    ensure_scraped_data_dir()
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Saved {len(results)} entries to scraped_data/placement_data.json")

    # ── Merge into combined_scraped_data.json ────────────────────────
    print("\n=== Merging into scraped_data/combined_scraped_data.json ===")
    if os.path.exists(COMBINED_FILE):
        with open(COMBINED_FILE, "r", encoding="utf-8") as f:
            combined = json.load(f)
    else:
        combined = []

    existing_urls = {entry.get("url", "") for entry in combined}
    new_count = 0
    for entry in results:
        if entry["url"] not in existing_urls:
            combined.append({
                "url": entry["url"],
                "category": entry["category"],
                "content": entry["content"],
            })
            existing_urls.add(entry["url"])
            new_count += 1
        else:
            # Update existing entry with fresh content
            for existing in combined:
                if existing.get("url") == entry["url"]:
                    existing["content"] = entry["content"]
                    existing["category"] = entry["category"]
                    break

    with open(COMBINED_FILE, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"✓ Merged {new_count} new entries ({len(combined)} total in combined file)")

    # ── Delete chroma_db to force rebuild ───────────────────────────
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)
        print(f"✓ Deleted {CHROMA_DB_DIR} (will rebuild on next app start)")
    else:
        print(f"  chroma_db not found (already clean)")

    print("\n=== Done! Restart Streamlit to load new placement data ===")
    return results


if __name__ == "__main__":
    run()
