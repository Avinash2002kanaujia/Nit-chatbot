import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
import time
import os
import requests

SAVE_DIR = "faculty_images"
os.makedirs(SAVE_DIR, exist_ok=True)

faculty_list_url = "https://www.nitjsr.ac.in/people/Faculty"

options = webdriver.ChromeOptions()
options.add_argument('--headless')
options.add_argument('--no-sandbox')
options.add_argument('--disable-dev-shm-usage')

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
driver.get(faculty_list_url)
time.sleep(5)  # Wait for JS to load

profile_links = []
anchors = driver.find_elements(By.TAG_NAME, "a")
for a in anchors:
    href = a.get_attribute("href")
    if href and ("/people/profile/" in href or "/People/profile/" in href):
        if not href.startswith("http"):
            href = "https://www.nitjsr.ac.in" + href
        profile_links.append(href)
print(f"Found {len(profile_links)} faculty profile links.")


import json
all_faculty_details = []
name_code_map = {}
for link in profile_links:
    print(f"Processing profile: {link}")
    driver.get(link)
    time.sleep(2)
    html = driver.page_source
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    # Extract faculty code from URL
    code = link.split("/")[-1]
    # Robust faculty name extraction
    faculty_name = None
    # Try widget block
    widget = soup.find("div", class_="widget-user-about")
    if widget:
        print(f"[DEBUG] Widget block text for {code}: {widget.get_text(' | ', strip=True)}")
        # Try <b>, <h4>, or direct text
        for tag in ["b", "h4", "strong"]:
            elem = widget.find(tag)
            if elem and elem.text.strip():
                faculty_name = elem.text.strip()
                break
        if not faculty_name:
            # Fallback: get first non-empty text in widget
            texts = [t.strip() for t in widget.stripped_strings if t.strip()]
            if texts:
                faculty_name = texts[0]
    # Fallback: previous methods
    if not faculty_name:
        tried_tags = ["h1", "h2", "h3", "title", "strong", "span"]
        for tag in tried_tags:
            elem = soup.find(tag)
            if elem and elem.text.strip():
                faculty_name = elem.text.strip()
                break
    # Fallback: find first text block with likely name pattern
    if not faculty_name:
        for tag in ["div", "p"]:
            for elem in soup.find_all(tag):
                text = elem.get_text(" ", strip=True)
                if text and ("Mr " in text or "Ms " in text or "Dr " in text or "Prof " in text) and len(text.split()) <= 8:
                    faculty_name = text
                    break
            if faculty_name:
                break
    # Extra fallback: find first text block with 2-5 words (likely a name)
    if not faculty_name:
        for tag in ["div", "p"]:
            for elem in soup.find_all(tag):
                text = elem.get_text(" ", strip=True)
                if text and 2 <= len(text.split()) <= 5:
                    faculty_name = text
                    break
            if faculty_name:
                break
    # Regex fallback: search for likely name pattern in raw HTML
    if not faculty_name:
        import re
        match = re.search(r'(Mr|Ms|Dr|Prof)\.? [A-Z][a-zA-Z\s.]+', html)
        if match:
            faculty_name = match.group(0).strip()
    print(f"Extracted faculty name: {faculty_name} for code: {code}")
    # Extract department, designation, email, phone, etc.
    details = {"profile_url": link, "faculty_code": code, "faculty_name": faculty_name}
    # Try to extract details from visible text blocks
    # Look for <p> or <div> tags with key info
    for p in soup.find_all(["p", "div"]):
        text = p.get_text(" ", strip=True)
        if not text:
            continue
        # Heuristics for common fields
        if "Department" in text and "department" not in details:
            details["department"] = text
        if "Designation" in text and "designation" not in details:
            details["designation"] = text
        if "Email" in text and "email" not in details:
            details["email"] = text
        if "Phone" in text and "phone" not in details:
            details["phone"] = text
        if "Research" in text and "research" not in details:
            details["research"] = text
    # Save mapping for UI
    if faculty_name:
        name_code_map[faculty_name] = code
    # Save image as before
    imgs = driver.find_elements(By.TAG_NAME, "img")
    found_image = False
    for img in imgs:
        src = img.get_attribute("src")
        if src and "/backend/uploads/Faculty/" in src and src.lower().endswith((".jpg", ".jpeg", ".png")):
            found_image = True
            img_name = code + os.path.splitext(src)[1]
            img_path = os.path.join(SAVE_DIR, img_name)
            try:
                img_data = requests.get(src).content
                with open(img_path, "wb") as f:
                    f.write(img_data)
                details["image_file"] = img_name
                print(f"Saved {img_name}")
            except Exception as e:
                print(f"Failed to save {src}: {e}")
            break
    if not found_image:
        print(f"No faculty image found for {link}")
    all_faculty_details.append(details)

# Save all details and name-code mapping
with open(os.path.join(SAVE_DIR, "faculty_details.json"), "w", encoding="utf-8") as f:
    json.dump(all_faculty_details, f, ensure_ascii=False, indent=2)
with open(os.path.join(SAVE_DIR, "faculty_name_code_map.json"), "w", encoding="utf-8") as f:
    json.dump(name_code_map, f, ensure_ascii=False, indent=2)

driver.quit()
import requests
from bs4 import BeautifulSoup
import os

SAVE_DIR = "faculty_images"
os.makedirs(SAVE_DIR, exist_ok=True)

pages = [
    ("Director", "https://www.nitjsr.ac.in/Administration/Director"),
    ("Deans", "https://www.nitjsr.ac.in/Administration/Deans"),
    ("Registrar", "https://www.nitjsr.ac.in/Administration/Registrar"),
    ("Heads", "https://www.nitjsr.ac.in/Administration/Heads")
]

for title, url in pages:
    response = requests.get(url)
    soup = BeautifulSoup(response.text, "html.parser")
    # Find all image tags
    img_tags = soup.find_all("img")
    for img_tag in img_tags:
        img_url = img_tag.get("src")
        if img_url and (".jpg" in img_url or ".png" in img_url):
            if not img_url.startswith("http"):
                if img_url.startswith("/"):
                    img_url = "https://www.nitjsr.ac.in" + img_url
                else:
                    img_url = "https://www.nitjsr.ac.in/" + img_url
            # Try to get name from alt or nearby text
            name = img_tag.get("alt") or title
            img_name = name.replace(" ", "_").replace("/", "_") + os.path.splitext(img_url)[1]
            img_path = os.path.join(SAVE_DIR, img_name)
            try:
                img_data = requests.get(img_url).content
                with open(img_path, "wb") as f:
                    f.write(img_data)
                print(f"Saved {img_name}")
            except Exception as e:
                print(f"Failed to save {img_url}: {e}")
