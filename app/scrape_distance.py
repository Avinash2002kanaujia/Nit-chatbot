"""
Scrape distance-related data for NIT Jamshedpur from Google Search.
Uses playwright to render JavaScript and extract structured distance information.
Results are saved to distance_data.json and merged into combined_scraped_data.json.
"""

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json
import time
import os
from pathlib import Path


SCRAPED_DATA_DIR = Path(__file__).resolve().parent / "scraped_data"


def ensure_scraped_data_dir() -> Path:
    SCRAPED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return SCRAPED_DATA_DIR


def scraped_data_path(filename: str) -> Path:
    return SCRAPED_DATA_DIR / filename

# ---- Queries to search on Google ----
DISTANCE_QUERIES = [
    # Airports
    "distance from Sonari Airport to NIT Jamshedpur",
    "distance from Ranchi Airport to NIT Jamshedpur",
    "how to reach NIT Jamshedpur from Sonari Airport Jamshedpur",
    "how to reach NIT Jamshedpur from Ranchi Airport",

    # Railway Stations
    "distance from Tatanagar railway station to NIT Jamshedpur",
    "distance from Jamshedpur railway station to NIT Jamshedpur",
    "Tatanagar station to NIT Jamshedpur distance travel time",
    "how to reach NIT Jamshedpur from Tatanagar station",

    # Major Cities
    "distance from Ranchi to NIT Jamshedpur",
    "distance from Dhanbad to NIT Jamshedpur",
    "distance from Kolkata to NIT Jamshedpur",
    "distance from Patna to NIT Jamshedpur",
    "distance from Delhi to NIT Jamshedpur",
    "distance from Mumbai to NIT Jamshedpur",
    "distance from Chennai to NIT Jamshedpur",
    "distance from Bangalore to NIT Jamshedpur",
    "distance from Bhubaneswar to NIT Jamshedpur",

    # Local landmarks
    "NIT Jamshedpur location address",
    "NIT Jamshedpur how to reach by road",
    "NIT Jamshedpur how to reach by train",
    "NIT Jamshedpur how to reach by air",
    "NIT Jamshedpur nearest railway station",
    "NIT Jamshedpur nearest airport",
    "NIT Jamshedpur distance from Jamshedpur city center",
    "NIT Jamshedpur distance from Bistupur",
    "NIT Jamshedpur distance from Sakchi",
    "NIT Jamshedpur transportation bus route",
    "Jamshedpur to NIT JSR distance km",

    # How-to-reach page specifically
    "site:nitjsr.ac.in how to reach",
]

# ---- How to Reach page on NITJSR website ----
HOW_TO_REACH_URL = "https://www.nitjsr.ac.in/Institute/How_to_Reach"


def scrape_google_result(page, query):
    """Search Google and extract the plain-text snippet for a query."""
    search_url = f"https://www.google.com/search?q={query.replace(' ', '+')}&hl=en"
    try:
        page.goto(search_url, timeout=30000, wait_until="domcontentloaded")
        page.wait_for_timeout(2000)

        html = page.content()
        soup = BeautifulSoup(html, "html.parser")

        # Collect text from common result snippets
        texts = []

        # Featured snippets / answer boxes
        for sel in ["div.kp-blk", "div.ifM9O", "div.xpdopen", "div.LGOjhe",
                    "div.Z0LcW", "span.hgKElc", "div.wDYxhc", "div.IZ6rdc",
                    "div.r0bn4c", "div.yDYNvb"]:
            for el in soup.select(sel):
                t = el.get_text(separator=" ", strip=True)
                if t:
                    texts.append(t)

        # Organic result snippets
        for el in soup.select("div.VwiC3b, div.IsZvec, span.st"):
            t = el.get_text(separator=" ", strip=True)
            if t:
                texts.append(t)

        combined = "\n".join(texts[:8])  # top 8 snippets

        if not combined.strip():
            combined = soup.get_text(separator="\n", strip=True)[:2000]

        return combined

    except Exception as e:
        print(f"  Error scraping '{query}': {e}")
        return ""


def scrape_how_to_reach_page(page):
    """Scrape the official How to Reach page from NITJSR website."""
    try:
        page.goto(HOW_TO_REACH_URL, timeout=60000, wait_until="networkidle")
        page.wait_for_timeout(2000)
        for _ in range(3):
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(300)
        html = page.content()
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        return text
    except Exception as e:
        print(f"  Error scraping How to Reach page: {e}")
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

        # 1. Official How to Reach page
        print("Scraping official How-to-Reach page...")
        text = scrape_how_to_reach_page(page)
        if text:
            results.append({
                "url": HOW_TO_REACH_URL,
                "text": text,
                "source": "official_website",
                "category": "distance_and_directions",
            })
            print(f"  Saved How-to-Reach page ({len(text)} chars)")

        # 2. Google search queries
        for query in DISTANCE_QUERIES:
            print(f"Searching: {query}")
            text = scrape_google_result(page, query)
            if text.strip():
                results.append({
                    "url": f"https://www.google.com/search?q={query.replace(' ', '+')}",
                    "text": f"Google Search: {query}\n\n{text}",
                    "source": "google_search",
                    "category": "distance_and_directions",
                    "query": query,
                })
                print(f"  Saved ({len(text)} chars)")
            else:
                print(f"  No content found.")
            time.sleep(1.5)  # polite delay

        browser.close()

    # ---- Save standalone file ----
    ensure_scraped_data_dir()
    out_path = scraped_data_path("distance_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\nSaved {len(results)} entries to scraped_data/distance_data.json")

    # ---- Merge into combined_scraped_data.json ----
    combined_path = scraped_data_path("combined_scraped_data.json")
    if os.path.exists(combined_path):
        with open(combined_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    # Avoid duplicates by URL
    existing_urls = {entry.get("url") for entry in existing}
    new_entries = [r for r in results if r["url"] not in existing_urls]
    existing.extend(new_entries)

    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=4, ensure_ascii=False)
    print(f"Merged {len(new_entries)} new entries into scraped_data/combined_scraped_data.json")
    print("Done!")


if __name__ == "__main__":
    run()
