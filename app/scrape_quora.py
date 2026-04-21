from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import json
import time
import re

from data_paths import ensure_scraped_data_dir, scraped_data_path

def scrape_quora_search(page, search_query, max_scrolls=10):
    """Search Quora for specific topic and extract Q&A"""
    search_url = f"https://www.quora.com/search?q={search_query.replace(' ', '%20')}"
    
    print(f"Searching Quora for: {search_query}")
    page.goto(search_url, timeout=60000, wait_until="networkidle")
    time.sleep(3)
    
    # Scroll to load more content
    for i in range(max_scrolls):
        page.mouse.wheel(0, 3000)
        time.sleep(2)
        print(f"Scrolling... {i+1}/{max_scrolls}")
    
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")
    
    # Extract all text content
    text = soup.get_text(separator="\n", strip=True)
    
    return {
        "url": search_url,
        "query": search_query,
        "text": text
    }

def scrape_quora_topic(page, topic_url):
    """Scrape a specific Quora topic page"""
    print(f"Scraping topic: {topic_url}")
    
    try:
        page.goto(topic_url, timeout=60000, wait_until="networkidle")
        time.sleep(3)
        
        # Scroll to load more questions
        for i in range(8):
            page.mouse.wheel(0, 3000)
            time.sleep(2)
        
        html = page.content()
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        
        return {
            "url": topic_url,
            "text": text
        }
    except Exception as e:
        print(f"Error scraping {topic_url}: {e}")
        return None

def scrape_quora_nit_jamshedpur():
    """Main function to scrape all NIT Jamshedpur related content from Quora"""
    
    search_queries = [
        "NIT Jamshedpur",
        "NIT JSR",
        "National Institute of Technology Jamshedpur",
        "NIT Jamshedpur review",
        "NIT Jamshedpur placement",
        "NIT Jamshedpur hostel",
        "NIT Jamshedpur fees",
        "NIT Jamshedpur campus life",
        "NIT Jamshedpur admission",
        "NIT Jamshedpur cutoff",
        "NIT Jamshedpur vs other NITs",
        "NIT Jamshedpur faculty",
        "NIT Jamshedpur infrastructure",
        "NIT Jamshedpur CSE",
        "NIT Jamshedpur ECE",
        "NIT Jamshedpur mechanical",
        "NIT Jamshedpur electrical",
        "NIT Jamshedpur metallurgy",
        "NIT Jamshedpur civil",
        "How is NIT Jamshedpur",
        "Should I join NIT Jamshedpur",
        "Life at NIT Jamshedpur",
        "NIT Jamshedpur college experience",
        "NIT Jamshedpur worth it",
        "NIT Jamshedpur facilities",
    ]
    
    # Direct topic URLs if they exist
    topic_urls = [
        "https://www.quora.com/topic/National-Institute-of-Technology-Jamshedpur",
    ]
    
    scraped_data = []
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = context.new_page()
        
        # Scrape topic pages first
        print("\n=== Scraping Quora Topic Pages ===")
        for url in topic_urls:
            data = scrape_quora_topic(page, url)
            if data:
                scraped_data.append(data)
        
        # Scrape search results
        print("\n=== Scraping Quora Search Results ===")
        for query in search_queries:
            try:
                data = scrape_quora_search(page, query, max_scrolls=8)
                scraped_data.append(data)
                time.sleep(2)  # Rate limiting
            except Exception as e:
                print(f"Error searching '{query}': {e}")
                continue
        
        browser.close()
    
    return scraped_data

if __name__ == "__main__":
    print("Starting Quora scraper for NIT Jamshedpur...")
    print("=" * 60)
    
    scraped_data = scrape_quora_nit_jamshedpur()
    
    # Save to JSON
    ensure_scraped_data_dir()
    output_file = scraped_data_path("quora_nit_jsr_data.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(scraped_data, f, indent=4, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print(f"✅ Scraping completed!")
    print(f"📊 Total searches/pages scraped: {len(scraped_data)}")
    print("💾 Saved to: scraped_data/quora_nit_jsr_data.json")
    print("=" * 60)
