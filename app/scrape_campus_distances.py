"""
Scrape intra-campus distance data for NIT Jamshedpur.
Covers distances / walking times between major campus buildings:
  - Academic Blocks, Departments, Hostels, Library, Admin, Canteen,
    Sports Complex, Auditorium, Health Center, Gates, etc.

Sources:
  1. Official NITJSR website pages (campus map, facilities, hostel, departments)
  2. Google Maps search results for building-to-building distances
  3. Google search snippets for campus layout queries

Saves to:
  campus_distances.json          (standalone)
  combined_scraped_data.json     (merged)
"""

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json
import time
import os

from data_paths import ensure_scraped_data_dir, scraped_data_path

# ------------------------------------------------------------------ #
#  Known NIT JSR campus buildings / landmarks
# ------------------------------------------------------------------ #
BUILDINGS = [
    "Main Gate NIT Jamshedpur",
    "Academic Block 1 NIT Jamshedpur",
    "Academic Block 2 NIT Jamshedpur",
    "Academic Block 3 NIT Jamshedpur",
    "Central Library NIT Jamshedpur",
    "Administrative Block NIT Jamshedpur",
    "Computer Center NIT Jamshedpur",
    "CSE Department NIT Jamshedpur",
    "ECE Department NIT Jamshedpur",
    "Mechanical Engineering Department NIT Jamshedpur",
    "Civil Engineering Department NIT Jamshedpur",
    "Electrical Engineering Department NIT Jamshedpur",
    "Metallurgy Department NIT Jamshedpur",
    "Chemistry Department NIT Jamshedpur",
    "Physics Department NIT Jamshedpur",
    "Mathematics Department NIT Jamshedpur",
    "Humanities Department NIT Jamshedpur",
    "Shivalik Hostel NIT Jamshedpur",
    "Vindhyachal Hostel NIT Jamshedpur",
    "Satpura Hostel NIT Jamshedpur",
    "Aravalli Hostel NIT Jamshedpur",
    "Nilgiri Hostel NIT Jamshedpur",
    "Karakoram Hostel NIT Jamshedpur",
    "Himadri Hostel NIT Jamshedpur",
    "Girls Hostel NIT Jamshedpur",
    "Mess NIT Jamshedpur",
    "Canteen NIT Jamshedpur",
    "Sports Complex NIT Jamshedpur",
    "Football Ground NIT Jamshedpur",
    "Basketball Court NIT Jamshedpur",
    "Swimming Pool NIT Jamshedpur",
    "Auditorium NIT Jamshedpur",
    "Seminar Hall NIT Jamshedpur",
    "Health Center NIT Jamshedpur",
    "Guest House NIT Jamshedpur",
    "Director Residence NIT Jamshedpur",
    "Faculty Quarters NIT Jamshedpur",
    "NIT Jamshedpur campus map",
]

# Building-to-building pairs to query on Google Maps
BUILDING_PAIRS = [
    ("Main Gate", "Central Library"),
    ("Main Gate", "Academic Block 1"),
    ("Main Gate", "Administrative Block"),
    ("Main Gate", "Shivalik Hostel"),
    ("Main Gate", "Girls Hostel"),
    ("Main Gate", "Sports Complex"),
    ("Academic Block 1", "Central Library"),
    ("Academic Block 1", "Academic Block 2"),
    ("Academic Block 1", "Academic Block 3"),
    ("Academic Block 1", "Computer Center"),
    ("Academic Block 1", "Canteen"),
    ("Academic Block 1", "Shivalik Hostel"),
    ("Academic Block 2", "Central Library"),
    ("Academic Block 2", "Canteen"),
    ("Academic Block 3", "Central Library"),
    ("Central Library", "Administrative Block"),
    ("Central Library", "Computer Center"),
    ("Central Library", "Canteen"),
    ("Central Library", "Shivalik Hostel"),
    ("Administrative Block", "Director Residence"),
    ("Administrative Block", "Guest House"),
    ("Computer Center", "CSE Department"),
    ("Shivalik Hostel", "Vindhyachal Hostel"),
    ("Shivalik Hostel", "Satpura Hostel"),
    ("Shivalik Hostel", "Mess"),
    ("Shivalik Hostel", "Canteen"),
    ("Shivalik Hostel", "Sports Complex"),
    ("Shivalik Hostel", "Swimming Pool"),
    ("Girls Hostel", "Academic Block 1"),
    ("Girls Hostel", "Canteen"),
    ("Girls Hostel", "Central Library"),
    ("Girls Hostel", "Main Gate"),
    ("Health Center", "Main Gate"),
    ("Health Center", "Shivalik Hostel"),
    ("Auditorium", "Academic Block 1"),
    ("Auditorium", "Administrative Block"),
    ("Sports Complex", "Main Gate"),
    ("Sports Complex", "Shivalik Hostel"),
    ("Guest House", "Main Gate"),
    ("Guest House", "Director Residence"),
    ("Canteen", "Central Library"),
    ("Canteen", "Academic Block 1"),
]

# Official website pages with campus layout / facility info
OFFICIAL_PAGES = [
    "https://www.nitjsr.ac.in/Institute/How_to_Reach",
    "https://www.nitjsr.ac.in/Students/Hostel-Management",
    "https://www.nitjsr.ac.in/facilities/Central_Library",
    "https://www.nitjsr.ac.in/facilities/Computer_Center",
    "https://www.nitjsr.ac.in/facilities/Medical_Facilities",
    "https://www.nitjsr.ac.in/facilities/Guest_House",
    "https://www.nitjsr.ac.in/facilities/Transport",
    "https://www.nitjsr.ac.in/Students/Life-@NIT-JSR",
    "https://www.nitjsr.ac.in/Students/Health-and-Welfare",
]

# General campus layout search queries
GENERAL_QUERIES = [
    "NIT Jamshedpur campus layout buildings map",
    "NIT Jamshedpur campus area size acres",
    "NIT Jamshedpur hostel names list location campus",
    "NIT Jamshedpur departments location in campus",
    "NIT Jamshedpur campus walking distance between buildings",
    "NIT JSR campus map buildings distance",
    "NIT Jamshedpur academic block location campus",
    "NIT Jamshedpur central library location campus",
    "NIT Jamshedpur sports complex location campus",
    "NIT Jamshedpur auditorium location campus",
    "NIT Jamshedpur canteen mess location campus",
    "NIT Jamshedpur main gate to library distance",
    "NIT Jamshedpur campus tour buildings",
    "NIT JSR campus infrastructure facilities",
    "NIT Jamshedpur hostels distance from academic block",
    "NIT Jamshedpur boys hostel girls hostel location",
    "how big is NIT Jamshedpur campus",
    "NIT Jamshedpur campus Google Maps",
]


def scrape_google_result(page, query):
    """Return text snippets from a Google search."""
    url = f"https://www.google.com/search?q={query.replace(' ', '+')}&hl=en"
    try:
        page.goto(url, timeout=30000, wait_until="domcontentloaded")
        page.wait_for_timeout(1800)
        html = page.content()
        soup = BeautifulSoup(html, "html.parser")

        texts = []
        for sel in [
            "div.kp-blk", "div.ifM9O", "div.xpdopen", "div.LGOjhe",
            "div.Z0LcW", "span.hgKElc", "div.wDYxhc", "div.IZ6rdc",
            "div.r0bn4c", "div.yDYNvb", "div.VwiC3b", "div.IsZvec", "span.st",
        ]:
            for el in soup.select(sel):
                t = el.get_text(separator=" ", strip=True)
                if t:
                    texts.append(t)

        combined = "\n".join(texts[:10])
        if not combined.strip():
            combined = soup.get_text(separator="\n", strip=True)[:2000]
        return combined
    except Exception as e:
        print(f"  Error: {e}")
        return ""


def scrape_official_page(page, url):
    """Scrape a fully-rendered NITJSR website page."""
    try:
        page.goto(url, timeout=60000, wait_until="networkidle")
        page.wait_for_timeout(2000)
        for _ in range(3):
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(300)
        html = page.content()
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except Exception as e:
        print(f"  Error scraping {url}: {e}")
        return ""


def run():
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        # ── 1. Official NITJSR facility & campus pages ────────────────
        print("\n=== Scraping official NITJSR campus pages ===")
        for url in OFFICIAL_PAGES:
            print(f"Scraping: {url}")
            text = scrape_official_page(page, url)
            if text.strip():
                results.append({
                    "url": url,
                    "text": text,
                    "source": "official_website",
                    "category": "campus_buildings_and_distances",
                })
                print(f"  Saved ({len(text)} chars)")
            time.sleep(1)

        # ── 2. General campus layout Google queries ────────────────────
        print("\n=== Searching general campus layout queries ===")
        for query in GENERAL_QUERIES:
            print(f"Searching: {query}")
            text = scrape_google_result(page, query)
            if text.strip():
                results.append({
                    "url": f"https://www.google.com/search?q={query.replace(' ', '+')}",
                    "text": f"Google Search: {query}\n\n{text}",
                    "source": "google_search",
                    "category": "campus_buildings_and_distances",
                    "query": query,
                })
                print(f"  Saved ({len(text)} chars)")
            else:
                print("  No content.")
            time.sleep(1.5)

        # ── 3. Individual building Google searches ─────────────────────
        print("\n=== Searching individual campus buildings ===")
        for building in BUILDINGS:
            query = f"{building} location distance"
            print(f"Searching: {query}")
            text = scrape_google_result(page, query)
            if text.strip():
                results.append({
                    "url": f"https://www.google.com/search?q={query.replace(' ', '+')}",
                    "text": f"Google Search: {query}\n\n{text}",
                    "source": "google_search",
                    "category": "campus_buildings_and_distances",
                    "query": query,
                    "building": building,
                })
                print(f"  Saved ({len(text)} chars)")
            else:
                print("  No content.")
            time.sleep(1.2)

        # ── 4. Building-to-building pair queries ───────────────────────
        print("\n=== Searching building-to-building distances ===")
        for (src, dst) in BUILDING_PAIRS:
            query = f"distance from {src} to {dst} NIT Jamshedpur campus"
            print(f"Searching: {query}")
            text = scrape_google_result(page, query)
            if text.strip():
                results.append({
                    "url": f"https://www.google.com/search?q={query.replace(' ', '+')}",
                    "text": f"Google Search: {query}\n\n{text}",
                    "source": "google_search",
                    "category": "campus_buildings_and_distances",
                    "query": query,
                    "from": src,
                    "to": dst,
                })
                print(f"  Saved ({len(text)} chars)")
            else:
                print("  No content.")
            time.sleep(1.2)

        browser.close()

    # ── Save standalone file ─────────────────────────────────────────
    ensure_scraped_data_dir()
    out_path = scraped_data_path("campus_distances.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\nSaved {len(results)} entries to scraped_data/campus_distances.json")

    # ── Merge into combined_scraped_data.json ────────────────────────
    combined_path = scraped_data_path("combined_scraped_data.json")
    if os.path.exists(combined_path):
        with open(combined_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    existing_urls = {entry.get("url") for entry in existing}
    new_entries = [r for r in results if r["url"] not in existing_urls]
    existing.extend(new_entries)

    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=4, ensure_ascii=False)

    print(f"Merged {len(new_entries)} new entries into scraped_data/combined_scraped_data.json")
    print("Done!")


if __name__ == "__main__":
    run()
