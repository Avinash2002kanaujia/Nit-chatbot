"""
Scrape NIT Jamshedpur distance/campus data using DuckDuckGo (no CAPTCHA).
Merges curated facts + scraped data into combined_scraped_data.json.
Deletes old chroma_db to force a fresh vector DB rebuild.
"""

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json, time, os, shutil

from data_paths import ensure_scraped_data_dir, resolve_scraped_data_path, scraped_data_path

CURATED_FACTS_FILE = resolve_scraped_data_path("nit_jsr_distance_facts.json")
COMBINED_FILE      = scraped_data_path("combined_scraped_data.json")
CHROMA_DB_DIR      = os.path.join(os.path.dirname(__file__), "chroma_db")
OUT_FILE           = scraped_data_path("distance_scraped_ddg.json")

# DuckDuckGo HTML endpoint – returns plain HTML snippets, no JS required
DDG_URL = "https://html.duckduckgo.com/html/?q={query}"

QUERIES = [
    # External distances
    "NIT Jamshedpur distance from Tatanagar railway station km",
    "NIT Jamshedpur distance from Adityapur railway station km",
    "NIT Jamshedpur distance from Ranchi airport km",
    "NIT Jamshedpur distance from Kolkata km",
    "NIT Jamshedpur distance from Ranchi km",
    "NIT Jamshedpur nearest railway station distance",
    "NIT Jamshedpur nearest airport",
    "how to reach NIT Jamshedpur from Tatanagar station",
    "NIT Jamshedpur Adityapur location address",
    "Tatanagar Junction to NIT Jamshedpur auto fare",
    # Campus layout
    "NIT Jamshedpur campus area acres",
    "NIT Jamshedpur hostel names campus",
    "NIT Jamshedpur campus map buildings",
    "NIT Jamshedpur academic block location campus",
    "NIT Jamshedpur central library location",
    "NIT Jamshedpur sports complex location campus",
    "NIT Jamshedpur canteen mess location",
    "NIT Jamshedpur health center hospital location",
    "NIT Jamshedpur auditorium location",
    "NIT Jamshedpur hostel distance from academic block",
    "NIT Jamshedpur Shivalik Vindhyachal Satpura hostel",
    "NIT Jamshedpur campus walking distance buildings",
    "NIT JSR campus infrastructure facilities buildings",
    "NIT Jamshedpur departments location campus",
]

OFFICIAL_PAGES = [
    ("https://www.nitjsr.ac.in/Institute/How_to_Reach",       "distance_and_directions"),
    ("https://www.nitjsr.ac.in/Students/Hostel-Management",   "campus_buildings_and_distances"),
    ("https://www.nitjsr.ac.in/Students/Life-@NIT-JSR",       "campus_buildings_and_distances"),
    ("https://www.nitjsr.ac.in/facilities/Transport",         "distance_and_directions"),
    ("https://www.nitjsr.ac.in/facilities/Medical_Facilities","campus_buildings_and_distances"),
    ("https://www.nitjsr.ac.in/facilities/Guest_House",       "campus_buildings_and_distances"),
    ("https://www.nitjsr.ac.in/facilities/Central_Library",   "campus_buildings_and_distances"),
    ("https://www.nitjsr.ac.in/facilities/Computer_Center",   "campus_buildings_and_distances"),
]


def ddg_search(page, query):
    url = DDG_URL.format(query=query.replace(" ", "+"))
    try:
        page.goto(url, timeout=30000, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)
        html = page.content()
        soup = BeautifulSoup(html, "html.parser")

        snippets = []
        # DuckDuckGo result snippets are in .result__snippet and .result__title
        for el in soup.select(".result__snippet, .result__title a, .result__url"):
            t = el.get_text(separator=" ", strip=True)
            if t:
                snippets.append(t)
        if not snippets:
            # fallback: grab all visible text
            for el in soup.select(".result"):
                t = el.get_text(separator=" ", strip=True)
                if t:
                    snippets.append(t)
        return "\n".join(snippets[:15])
    except Exception as e:
        print(f"  DDG error: {e}")
        return ""


def scrape_official(page, url):
    try:
        page.goto(url, timeout=60000, wait_until="networkidle")
        page.wait_for_timeout(2000)
        for _ in range(3):
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(300)
        soup = BeautifulSoup(page.content(), "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except Exception as e:
        print(f"  Official page error {url}: {e}")
        return ""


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

        # ── 1. Official NITJSR pages ──────────────────────────────────
        print("\n=== Official NITJSR pages ===")
        for url, cat in OFFICIAL_PAGES:
            print(f"  {url}")
            text = scrape_official(page, url)
            if text.strip():
                results.append({
                    "url": url,
                    "text": text,
                    "source": "official_website",
                    "category": cat,
                })
                print(f"    Saved ({len(text)} chars)")
            time.sleep(1)

        # ── 2. DuckDuckGo queries ─────────────────────────────────────
        print("\n=== DuckDuckGo searches ===")
        for q in QUERIES:
            print(f"  Searching: {q}")
            text = ddg_search(page, q)
            if text.strip():
                results.append({
                    "url": DDG_URL.format(query=q.replace(" ", "+")),
                    "text": f"DuckDuckGo Search Query: {q}\n\n{text}",
                    "source": "duckduckgo_search",
                    "category": "distance_and_directions",
                    "query": q,
                })
                print(f"    Saved ({len(text)} chars)")
            else:
                print("    No content.")
            time.sleep(1.2)

        browser.close()

    # ── Save scrape output ────────────────────────────────────────────
    ensure_scraped_data_dir()
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\nSaved {len(results)} scraped entries to scraped_data/{os.path.basename(OUT_FILE)}")

    # ── Load curated facts ────────────────────────────────────────────
    with open(CURATED_FACTS_FILE, encoding="utf-8") as f:
        curated = json.load(f)
    print(f"Loaded {len(curated)} curated fact entries")

    # ── Merge everything into combined_scraped_data.json ─────────────
    if os.path.exists(COMBINED_FILE):
        with open(COMBINED_FILE, encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    existing_urls = {e.get("url") for e in existing}
    all_new = curated + results
    new_entries = [r for r in all_new if r["url"] not in existing_urls]
    existing.extend(new_entries)

    with open(COMBINED_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=4, ensure_ascii=False)
    print(f"Merged {len(new_entries)} new entries → scraped_data/combined_scraped_data.json")

    # ── Delete old chroma_db to force re-embedding ────────────────────
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)
        print(f"Deleted old chroma_db — will rebuild with full data on next app start")
    else:
        print("No existing chroma_db found (will be created fresh on app start)")

    print("\nDone! Restart the Streamlit app to re-embed all data.")


if __name__ == "__main__":
    run()
