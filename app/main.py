import logging
from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components
from htmlTemplates import css, bot_template, user_template
# from generate import QuestionAnsweringModel
# import pandas as pd
from deep_translator import GoogleTranslator
from langdetect import detect

from embed_data import save_to_vector_db
from qa_bot import create_qa_bot
from data_paths import resolve_scraped_data_path
import json
import os
import re
from functools import lru_cache
from difflib import SequenceMatcher

def _strip_faculty_boilerplate(text):
    """Remove scraped webpage boilerplate from faculty profile text for clean display."""
    if not text:
        return text
    # Remove breadcrumb navigation
    text = re.sub(
        r'^.*?Home\s*/\s*People\s*/\s*Faculty\s*/.*?/\s*Preview\s+',
        '', text, flags=re.DOTALL | re.IGNORECASE
    )
    # Remove NIT address block and everything after (footer/links)
    text = re.sub(
        r'National Institute of Technology Jamshedpur\s+Adityapur.*$',
        '', text, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r'Facebook Link.*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'Quick Links.*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'VISITORS\s+\d+.*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Replace section-tab labels with a clean header
    text = re.sub(
        r'\s*Research Area\s+Teachings\s+Research Publications\s+Responsibilities\s+Thesis Supervised\s+Other Academic Achievements\s+Contact\s*',
        '\n\n**Research Areas:** ',
        text, flags=re.IGNORECASE
    )
    return text.strip()


def _resolve_faculty_assets_dir():
    """Resolve faculty image/mapping directory across legacy and project data locations."""
    app_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(app_dir, 'faculty_images'),
        os.path.join(os.path.dirname(app_dir), 'data', 'faculty_images'),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return candidates[-1]


def _load_faculty_assets():
    """Load faculty mapping and details with safe fallbacks."""
    faculty_images_dir = _resolve_faculty_assets_dir()
    mapping_path = os.path.join(faculty_images_dir, 'faculty_name_code_map.json')
    details_path = os.path.join(faculty_images_dir, 'faculty_details.json')

    try:
        with open(mapping_path, 'r', encoding='utf-8') as f:
            name_code_map = json.load(f)
    except Exception:
        name_code_map = {}

    try:
        with open(details_path, 'r', encoding='utf-8') as f:
            faculty_details = json.load(f)
    except Exception:
        faculty_details = []

    details_by_code = {}
    for row in faculty_details:
        code = str(row.get('faculty_code', '')).strip().upper()
        if code and code not in details_by_code:
            details_by_code[code] = row

    faculty_records = []
    for row in faculty_details:
        code = str(row.get('faculty_code', '')).strip().upper()
        if not code:
            continue
        faculty_name = str(row.get('faculty_name', '')).strip() or next(
            (name for name, mapped_code in name_code_map.items() if str(mapped_code).strip().upper() == code),
            ''
        )
        if not faculty_name:
            continue

        image_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            candidate = os.path.join(faculty_images_dir, code + ext)
            if os.path.exists(candidate):
                image_path = candidate
                break

        faculty_records.append({
            'name': faculty_name,
            'code': code,
            'department': row.get('department', ''),
            'research': row.get('research', ''),
            'image': image_path,
            'detail': row,
        })

    return faculty_images_dir, name_code_map, faculty_details, details_by_code, faculty_records


def _normalize_person_name(name):
    if not name:
        return ''
    name = re.sub(r"\b(dr|prof|mr|ms)\.?\s*", ' ', name, flags=re.IGNORECASE)
    name = re.sub(r'[^a-zA-Z0-9\s]', ' ', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip().lower()


def _build_faculty_aliases(faculty_name):
    """Build searchable aliases including initial-based forms like 'dk shaw'."""
    normalized = _normalize_person_name(faculty_name)
    if not normalized:
        return set()

    tokens = normalized.split()
    aliases = {normalized}

    if len(tokens) >= 2:
        surname = tokens[-1]
        leading = tokens[:-1]
        initials = ''.join(token[0] for token in leading if token)

        if initials:
            aliases.add(f"{initials} {surname}")
            aliases.add(f"{' '.join(initials)} {surname}")

        aliases.add(f"{tokens[0]} {surname}")
        if len(tokens) >= 3:
            aliases.add(f"{tokens[-2]} {surname}")

    return {alias.strip() for alias in aliases if alias.strip()}


def _contains_alias(text_normalized, alias):
    if not text_normalized or not alias:
        return False
    pattern = r'\b' + r'\s+'.join(re.escape(part) for part in alias.split()) + r'\b'
    return re.search(pattern, text_normalized) is not None


DEPARTMENT_KEYWORDS = {
    'CS': ['computer science', 'cse', ' cs '],
    'CA': ['computer application', 'mca', ' ca '],
    'EC': ['electronics and communication', 'electronics', 'communication', 'ece', ' ec '],
    'EE': ['electrical', 'power systems', ' ee '],
    'ME': ['mechanical', 'thermodynamics', ' me '],
    'CE': ['civil', 'structural', 'transportation', ' geotech', ' ce '],
    'PI': ['production', 'industrial', 'manufacturing', ' pi '],
    'MA': ['mathematics', 'maths', ' math'],
    'PH': ['physics', ' ph '],
    'CH': ['chemistry', ' ch '],
    'MN': ['metallurgy', 'metallurgical', 'mining', ' mn '],
    'BT': ['biotechnology', 'biotech', ' bt '],
}


def _extract_department_hints(query_text):
    """Extract department code hints from free-text query."""
    normalized = f" {_normalize_person_name(query_text)} "
    if not normalized.strip():
        return set()

    hints = set()
    for dept_code, keywords in DEPARTMENT_KEYWORDS.items():
        for keyword in keywords:
            keyword_norm = f" {_normalize_person_name(keyword)} "
            if keyword_norm.strip() and keyword_norm in normalized:
                hints.add(dept_code)
                break
    return hints


def _record_department_codes(record):
    """Infer department code(s) for a faculty record from code prefix and department text."""
    dept_codes = set()

    code = str(record.get('code', '')).strip().upper()
    if len(code) >= 2:
        dept_codes.add(code[:2])

    dept_text = f" {_normalize_person_name(record.get('department', ''))} "
    for dept_code, keywords in DEPARTMENT_KEYWORDS.items():
        for keyword in keywords:
            keyword_norm = f" {_normalize_person_name(keyword)} "
            if keyword_norm.strip() and keyword_norm in dept_text:
                dept_codes.add(dept_code)
                break

    return dept_codes


def _faculty_match_score(search_text, faculty_name):
    """Return a score for how strongly a query matches a faculty name/alias."""
    search_norm = _normalize_person_name(search_text)
    faculty_norm = _normalize_person_name(faculty_name)
    if not search_norm or not faculty_norm:
        return 0

    if _contains_alias(search_norm, faculty_norm):
        return 300 + len(faculty_norm)

    best = 0
    aliases = _build_faculty_aliases(faculty_name)
    for alias in aliases:
        if alias == faculty_norm:
            continue
        if _contains_alias(search_norm, alias):
            score = 180 + len(alias)
            if len(alias.split()) >= 2:
                score += 10
            best = max(best, score)

    return best


def _find_best_faculty_match(query_text, faculty_records, min_score=190):
    """Find the best faculty match for a free-text query."""
    dept_hints = _extract_department_hints(query_text)
    best_match = None
    best_score = 0
    for record in faculty_records:
        faculty_name = record['name']
        code = record['code']
        score = _faculty_match_score(query_text, faculty_name)

        if score > 0 and dept_hints:
            record_dept_codes = _record_department_codes(record)
            if record_dept_codes.intersection(dept_hints):
                score += 35
            else:
                score -= 20

        if score > best_score:
            best_score = score
            best_match = {
                'name': faculty_name,
                'code': code,
                'score': score,
            }
    if best_match and best_score >= min_score:
        return best_match

    # Fallback: allow unique partial-name matches (e.g., "who is pampa").
    query_tokens = [
        tok for tok in _normalize_person_name(query_text).split()
        if len(tok) >= 4 and tok not in {
            'who', 'what', 'tell', 'about', 'professor', 'faculty', 'profile',
            'details', 'information', 'research', 'contact', 'email', 'phone',
            'dr', 'mr', 'ms', 'prof'
        }
    ]
    if not query_tokens:
        return None

    common_name_tokens = {
        'kumar', 'singh', 'raj', 'anil', 'ajay', 'amit', 'sanjay',
        'prasad', 'sharma', 'yadav'
    }

    def _best_fuzzy_name_overlap(tokens_a, tokens_b):
        """Return best fuzzy token match ratio for transliterated name variants."""
        best_ratio = 0.0
        for tok_a in tokens_a:
            if len(tok_a) < 5 or tok_a in common_name_tokens:
                continue
            for tok_b in tokens_b:
                if len(tok_b) < 5 or tok_b in common_name_tokens:
                    continue
                ratio = SequenceMatcher(None, tok_a, tok_b).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
        return best_ratio

    candidates = []
    for record in faculty_records:
        faculty_name = record['name']
        code = record['code']
        if dept_hints:
            record_dept_codes = _record_department_codes(record)
            if not record_dept_codes.intersection(dept_hints):
                continue
        name_tokens = set(_normalize_person_name(faculty_name).split())
        overlap = [
            tok for tok in query_tokens
            if tok in name_tokens and tok not in common_name_tokens
        ]
        if overlap:
            score = (max(len(tok) for tok in overlap) * 10) + (len(overlap) * 5)
        else:
            # Handle transliteration drift, e.g. "kaushalendra" vs "koushlendra".
            fuzzy_ratio = _best_fuzzy_name_overlap(query_tokens, name_tokens)
            if fuzzy_ratio < 0.82:
                continue
            score = int(fuzzy_ratio * 100)
        candidates.append((score, faculty_name, code))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_score = candidates[0][0]
    top_candidates = [c for c in candidates if c[0] == top_score]
    if len(top_candidates) != 1:
        return None

    _, faculty_name, code = top_candidates[0]
    return {
        'name': faculty_name,
        'code': code,
        'score': max(190, top_score),
    }


def _is_faculty_profile_question(question):
    """Detect if user is directly asking about a specific faculty profile."""
    if not question:
        return False
    q = question.lower()
    triggers = [
        'who is', 'tell me about', 'profile', 'details', 'information about',
        'about professor', 'about faculty', 'faculty details', 'what about',
        'research', 'publication', 'publications', 'contact', 'email',
        'phone', 'department', 'designation', 'biography', 'bio',
        'experience', 'expertise', 'specialization'
    ]
    return any(trigger in q for trigger in triggers)


def _has_usable_profile_text(text):
    if not text:
        return False
    compact = re.sub(r'\s+', ' ', text).strip()
    if len(compact) < 80:
        return False
    low = compact.lower()
    return low not in {'nothing found', 'na', 'n/a'}


@lru_cache(maxsize=1)
def _load_faculty_profile_index():
    """Build faculty profile text index by faculty code from scraped data."""
    profile_by_code = {}
    data_path = resolve_scraped_data_path("combined_scraped_data.json")
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            scraped_data = json.load(f)
    except Exception:
        return profile_by_code

    for item in scraped_data:
        url = str(item.get('url') or item.get('source') or '').strip()
        raw_text = item.get('text') or item.get('content') or ''
        if not url or not raw_text:
            continue

        match = re.search(r'/people/profile/([A-Za-z0-9]+)', url)
        if not match:
            continue
        code = match.group(1).upper()

        cleaned = _strip_faculty_boilerplate(raw_text)
        if not cleaned:
            continue

        if len(cleaned) > len(profile_by_code.get(code, '')):
            profile_by_code[code] = cleaned

    return profile_by_code


def _faculty_profile_text(details_row, faculty_code=None):
    """Get cleaned full profile text from faculty details row."""
    raw_text = ''
    if details_row:
        raw_text = details_row.get('research') or details_row.get('department') or ''
    cleaned = _strip_faculty_boilerplate(raw_text)
    if _has_usable_profile_text(cleaned):
        return cleaned

    if faculty_code:
        profile_by_code = _load_faculty_profile_index()
        fallback = _strip_faculty_boilerplate(profile_by_code.get(str(faculty_code).upper(), ''))
        if fallback:
            return fallback

    return cleaned


def _faculty_display_text(record):
    """Build the text displayed for a faculty profile."""
    if not record:
        return ''
    detail = record.get('detail') or {}
    faculty_code = record.get('code')
    cleaned = _faculty_profile_text(detail, faculty_code)
    if _has_usable_profile_text(cleaned):
        return cleaned

    parts = [
        record.get('name', '').strip(),
        detail.get('department', '').strip(),
        detail.get('research', '').strip(),
    ]
    return _strip_faculty_boilerplate(' '.join(part for part in parts if part))


def _should_use_full_faculty_profile(question, answer, matched_faculty):
    """Decide whether to replace model answer with full faculty profile text."""
    if not matched_faculty:
        return False
    if matched_faculty.get('score', 0) < 190:
        return False
    if _is_faculty_profile_question(question):
        return True

    compact_answer = re.sub(r'\s+', ' ', (answer or '')).strip().lower()
    if not compact_answer:
        return True
    if "don't have enough information" in compact_answer:
        return True
    if len(compact_answer) < 220:
        return True
    return False


# Cache the vector DB creation to avoid recreating it on every rerun
@st.cache_resource
def initialize_qa_bot():
    """Initialize QA bot with cached vector database"""
    data_path = resolve_scraped_data_path("combined_scraped_data.json")
    with open(data_path, "r", encoding="utf-8") as f:
        scraped_data = json.load(f)
    # Create vector DB (cached)
    vectordb = save_to_vector_db(scraped_data)
    # Create QA Chatbot
    return create_qa_bot(vectordb)

class ChatBot:
    def __init__(self):
        self.conversation = None
        self.history = None
        self.qa_bot = None

    def run(self):
        self.main()

    def main(self):
        logging.basicConfig(level=logging.INFO)
        logging.info("Starting app...")

        load_dotenv()

        st.set_page_config(page_title='Nit Jsr Chatbot',
                           page_icon='./static/robot.jpg', initial_sidebar_state='auto')
        
        # Initialize QA bot after set_page_config
        if self.qa_bot is None:
            self.qa_bot = initialize_qa_bot()

        # Initialize language selection
        if "selected_language" not in st.session_state:
            st.session_state.selected_language = "English"

        if "history" not in st.session_state:
            # Welcome message based on selected language
            welcome_messages = {
                "English": "Hello, I am an NIT Jamshedpur Query Expert. How can I help you?",
                "Hindi (हिंदी)": "नमस्ते, मैं NIT जमशेदपुर का एक विशेषज्ञ हूं। मैं आपकी कैसे मदद कर सकता हूं?",
                "Bengali (বাংলা)": "হ্যালো, আমি একজন NIT জামশেদপুর বিশেষজ্ঞ। আমি কিভাবে আপনাকে সাহায্য করতে পারি?",
                "Telugu (తెలుగు)": "హలో, నేను NIT జంషెడ్‌పూర్ నిపుణుడిని. నేను మీకు ఎలా సహాయం చేయగలనొ?",
                "Marathi (मराठी)": "नमस्कार, मी NIT जमशेदपूर तज्ञ आहे. मी तुम्हाला कशी मदत करू शकतो?",
                "Tamil (தமிழ்)": "வணக்கம், நான் ஒரு NIT ஜம்ஷெட்பூர் வல்லுநர். நான் உங்களுக்கு எப்படி உதவ முடியும்?",
                "Urdu (اردو)": "ہیلو، میں NIT جمشید پور کا ماہر ہوں۔ میں آپ کی کیسے مدد کر سکتا ہوں؟",
                "Gujarati (ગુજરાતી)": "હેલો, હું NIT જમશેદપુર નિષ્ણાત છું. હું તમને કેવી રીતે મદદ કરી શકું?",
                "Kannada (ಕನ್ನಡ)": "ಹಲೋ, ನಾನು NIT ಜಮ್ಶೆಡ್‌ಪುರ್ ತಜ್ಞ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
                "Malayalam (മലയാളം)": "ഹലോ, ഞാൻ ഒരു NIT ജംഷഡ്‌പൂർ വിദഗ്ധനാണ്. എനിക്ക് നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
                "Punjabi (ਪੰਜਾਬੀ)": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ NIT ਜਮਸ਼ੇਦਪੁਰ ਮਾਹਰ ਹਾਂ। ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?",
                "Odia (ଓଡ଼ିଆ)": "ହେଲୋ, ମୁଁ NIT ଜାମସେଡପୁର ବିଶେଷଜ୍ଞ। ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
                "Assamese (অসমীয়া)": "নমস্কাৰ, মই NIT জামশ্বেদপুৰৰ বিশেষজ্ঞ। মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?",
                "Nepali (नेपाली)": "नमस्ते, म NIT जमशेदपुर विशेषज्ञ हुँ। म तपाईंलाई कसरी मद्दत गर्न सक्छु?"
            }
            welcome_msg = welcome_messages.get(st.session_state.selected_language, welcome_messages["English"])
            st.session_state.history = [
                {
                    "role": "bot",
                    "content": welcome_msg,
                    "trust_metrics": {}
                }
            ]

        self.load_ui()

    def generate_response(self, user_question):
        matched_faculty = None
        try:
            logging.info(f"Generating response for question: {user_question}")
            _, _, _, details_by_code, faculty_records = _load_faculty_assets()
            matched_faculty = _find_best_faculty_match(user_question, faculty_records)

            response = self.qa_bot(user_question)
            logging.info(f"QA bot response received")
            if isinstance(response, dict):
                answer = response.get("answer", "")
                trust_metrics = response.get("trust_metrics", {})
            else:
                answer = str(response or "")
                trust_metrics = {}

            # For professor-focused queries, prefer complete profile text.
            if _should_use_full_faculty_profile(user_question, answer, matched_faculty):
                row = details_by_code.get(matched_faculty['code'])
                full_profile = _faculty_profile_text(row, matched_faculty['code'])
                if full_profile:
                    answer = full_profile
                    logging.info(
                        f"Using full faculty profile for {matched_faculty['name']} ({matched_faculty['code']})"
                    )
            
            # Check if answer is the default "no information" message
            if not answer or answer.strip() == "" or "don't have enough information" in answer.lower():
                logging.warning("Empty or default answer received, checking for faculty data")

                if matched_faculty:
                    row = details_by_code.get(matched_faculty['code'])
                    full_profile = _faculty_profile_text(row, matched_faculty['code'])
                    if full_profile:
                        answer = full_profile
                        logging.info(
                            f"Recovered faculty profile for {matched_faculty['name']} ({matched_faculty['code']})"
                        )
                
                # Try to find faculty information directly
                import json
                data_path = resolve_scraped_data_path("combined_scraped_data.json")
                try:
                    with open(data_path, 'r', encoding='utf-8') as f:
                        scraped_data = json.load(f)
                    
                    # Search for faculty name in scraped data
                    for item in scraped_data:
                        raw_text = item.get('text') or item.get('content') or ''
                        text = raw_text.lower()
                        query_lower = user_question.lower()
                        
                        # Check if this text contains the faculty name being searched
                        if any(name_part in text for name_part in query_lower.split() if len(name_part) > 3):
                            if 'professor' in text or 'faculty' in text:
                                # Return cleaned full faculty content instead of truncating.
                                full_text = _strip_faculty_boilerplate(raw_text)
                                if full_text:
                                    answer = full_text
                                    logging.info(f"Found faculty data directly: {answer[:100]}")
                                    break
                except Exception as e:
                    logging.error(f"Error searching scraped data: {e}")
            
            if not answer or answer.strip() == "":
                logging.warning("Still no answer after fallback")
                answer = "I apologize, but I couldn't generate a response. Please try rephrasing your question."
                return {
                    "answer": answer,
                    "trust_metrics": trust_metrics,
                    "faculty_match": matched_faculty
                }
            
            if matched_faculty and _should_use_full_faculty_profile(user_question, answer, matched_faculty):
                row = details_by_code.get(matched_faculty['code'])
                full_profile = _faculty_profile_text(row, matched_faculty['code'])
                if full_profile:
                    answer = full_profile

            logging.info(f"Answer length: {len(answer)} characters")
        except Exception as e:
            logging.error(f"Error in generate_response: {e}")
            return {
                "answer": "An error occurred while generating the response. Please try again.",
                "trust_metrics": {},
                "faculty_match": matched_faculty
            }
        
        # Strip any residual boilerplate (breadcrumb, footer, links)
        import re
        import os
        import json
        
        answer = _strip_faculty_boilerplate(answer)
        
        # Try to append faculty code if a faculty name is detected in the answer
        _, name_code_map, _, _, faculty_records = _load_faculty_assets()
        matched_code = matched_faculty['code'] if matched_faculty else None
        if not matched_code:
            for record in faculty_records:
                clean_name = _normalize_person_name(record['name'])
                if clean_name and clean_name in answer.lower():
                    matched_code = record['code']
                    break
        if matched_code and re.search(rf'\b{re.escape(str(matched_code))}\b', answer) is None:
            answer = f"{answer} ({matched_code})"
        return {
            "answer": answer,
            "trust_metrics": trust_metrics,
            "faculty_match": matched_faculty
        }

    def load_css_styles(self):
        st.write(css, unsafe_allow_html=True)

    def display_sidebar(self):
        st.sidebar.title("NIT JSR AI Desk")
        
        # Language selector
        st.sidebar.markdown("### 🌐 Select Language / भाषा चुनें")
        
        # All Indian languages with language codes
        language_map = {
            "English": "en",
            "Hindi (हिंदी)": "hi",
            "Bengali (বাংলা)": "bn",
            "Telugu (తెలుగు)": "te",
            "Marathi (मराठी)": "mr",
            "Tamil (தமிழ்)": "ta",
            "Urdu (اردو)": "ur",
            "Gujarati (ગુજરાતી)": "gu",
            "Kannada (ಕನ್ನಡ)": "kn",
            "Malayalam (മലയാളം)": "ml",
            "Punjabi (ਪੰਜਾਬੀ)": "pa",
            "Odia (ଓଡ଼ିଆ)": "or",
            "Assamese (অসমীয়া)": "as",
            "Nepali (नेपाली)": "ne"
        }
        
        selected_language = st.sidebar.selectbox(
            "Choose your preferred language:",
            options=list(language_map.keys()),
            index=list(language_map.keys()).index(st.session_state.selected_language) if st.session_state.selected_language in language_map else 0,
            key="language_selector"
        )
        
        # Update session state if language changed
        if selected_language != st.session_state.selected_language:
            st.session_state.selected_language = selected_language
            # Update welcome message
            welcome_messages = {
                "English": "Hello, I am an NIT Jamshedpur Query Expert. How can I help you?",
                "Hindi (हिंदी)": "नमस्ते, मैं NIT जमशेदपुर का एक विशेषज्ञ हूं। मैं आपकी कैसे मदद कर सकता हूं?",
                "Bengali (বাংলা)": "হ্যালো, আমি একজন NIT জামশেদপুর বিশেষজ্ঞ। আমি কিভাবে আপনাকে সাহায্য করতে পারি?",
                "Telugu (తెలుగు)": "హలో, నేను NIT జంషెడ్‌పూర్ నిపుణుడిని. నేను మీకు ఎలా సహాయం చేయగలనొ?",
                "Marathi (मराठी)": "नमस्कार, मी NIT जमशेदपूर तज्ञ आहे. मी तुम्हाला कशी मदत करू शकतो?",
                "Tamil (தமிழ்)": "வணக்கம், நான் ஒரு NIT ஜம்ஷெட்பூர் வல்லுநர். நான் உங்களுக்கு எப்படி உதவ முடியும்?",
                "Urdu (اردو)": "ہیلو، میں NIT جمشید پور کا ماہر ہوں۔ میں آپ کی کیسے مدد کر سکتا ہوں؟",
                "Gujarati (ગુજરાતી)": "હેલો, હું NIT જમશેદપુર નિષ્ણાત છું. હું તમને કેવી રીતે મદદ કરી શકું?",
                "Kannada (ಕನ್ನಡ)": "ಹಲೋ, ನಾನು NIT ಜಮ್ಶೆಡ್‌ಪುರ್ ತಜ್ಞ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
                "Malayalam (മലയാളം)": "ഹലോ, ഞാൻ ഒരു NIT ജംഷഡ്‌പൂർ വിദഗ്ധനാണ്. എനിക്ക് നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
                "Punjabi (ਪੰਜਾਬੀ)": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ NIT ਜਮਸ਼ੇਦਪੁਰ ਮਾਹਰ ਹਾਂ। ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?",
                "Odia (ଓଡ଼ିଆ)": "ହେଲୋ, ମୁଁ NIT ଜାମସେଡପୁର ବିଶେଷଜ୍ଞ। ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
                "Assamese (অসমীয়া)": "নমস্কাৰ, মই NIT জামশ্বেদপুৰৰ বিশেষজ্ঞ। মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?",
                "Nepali (नेपाली)": "नमस्ते, म NIT जमशेदपुर विशेषज्ञ हुँ। म तपाईंलाई कसरी मद्दत गर्न सक्छु?"
            }
            st.session_state.history[0]["content"] = welcome_messages.get(selected_language, welcome_messages["English"])
            st.rerun()
        
        st.sidebar.markdown("---")
        st.sidebar.markdown(
            """
            ### About

            Fast answers for admissions, faculty, placements, academics, and campus life.

            - Official NIT JSR sources are prioritized.
            - Trust score is shown as a percentage.
            - Supports multilingual questions and responses.
            """
        )

        if st.sidebar.button("Reset Chat", use_container_width=True):
            welcome_messages = {
                "English": "Hello, I am an NIT Jamshedpur Query Expert. How can I help you?",
                "Hindi (हिंदी)": "नमस्ते, मैं NIT जमशेदपुर का एक विशेषज्ञ हूं। मैं आपकी कैसे मदद कर सकता हूं?",
                "Bengali (বাংলা)": "হ্যালো, আমি একজন NIT জামশেদপুর বিশেষজ্ঞ। আমি কিভাবে আপনাকে সাহায্য করতে পারি?",
                "Telugu (తెలుగు)": "హలో, నేను NIT జంషెడ్‌పూర్ నిపుణుడిని. నేను మీకు ఎలా సహాయం చేయగలనొ?",
                "Marathi (मराठी)": "नमस्कार, मी NIT जमशेदपूर तज्ञ आहे. मी तुम्हाला कशी मदत करू शकतो?",
                "Tamil (தமிழ்)": "வணக்கம், நான் ஒரு NIT ஜம்ஷெட்பூர் வல்லுநர். நான் உங்களுக்கு எப்படி உதவ முடியும்?",
                "Urdu (اردو)": "ہیلو، میں NIT جمشید پور کا ماہر ہوں۔ میں آپ کی کیسے مدد کر سکتا ہوں؟",
                "Gujarati (ગુજરાતી)": "હેલો, હું NIT જમશેદપુર નિષ્ણાત છું. હું તમને કેવી રીતે મદદ કરી શકું?",
                "Kannada (ಕನ್ನಡ)": "ಹಲೋ, ನಾನು NIT ಜಮ್ಶೆಡ್‌ಪುರ್ ತಜ್ಞ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
                "Malayalam (മലയാളം)": "ഹലോ, ഞാൻ ഒരു NIT ജംഷഡ്‌പൂർ വിദഗ്ധനാണ്. എനിക്ക് നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
                "Punjabi (ਪੰਜਾਬੀ)": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ NIT ਜਮਸ਼ੇਦਪੁਰ ਮਾਹਰ ਹਾਂ। ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?",
                "Odia (ଓଡ଼ିଆ)": "ହେଲୋ, ମୁଁ NIT ଜାମସେଡପୁର ବିଶେଷଜ୍ଞ। ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
                "Assamese (অসমীয়া)": "নমস্কাৰ, মই NIT জামশ্বেদপুৰৰ বিশেষজ্ঞ। মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?",
                "Nepali (नेपाली)": "नमस्ते, म NIT जमशेदपुर विशेषज्ञ हुँ। म तपाईंलाई कसरी मद्दत गर्न सक्छु?"
            }
            st.session_state.history = [
                {
                    "role": "bot",
                    "content": welcome_messages.get(st.session_state.selected_language, welcome_messages["English"]),
                    "trust_metrics": {}
                }
            ]
            st.rerun()
        
        # Store language code for translation
        st.session_state.language_code = language_map[selected_language]

    def display_messages(self, history):
        import os
        import re
        import json
        faculty_images_dir, _, faculty_details, _, faculty_records = _load_faculty_assets()
        # Always match latest user query to faculty mapping and show image if found
        def normalize_name(name):
            return _normalize_person_name(name)

        def extract_clean_dept(raw_dept_text):
            """Extract just the department name from raw scraped faculty page text."""
            if not raw_dept_text:
                return ''
            m = re.search(
                r'(?:Assistant Professor|Associate Professor|Professor)\s+'
                r'((?:[A-Z][A-Za-z&()/ ]+?))'
                r'(?=\s+[A-Z][a-z]|\s+Nothing Found|\s*$)',
                raw_dept_text
            )
            if m:
                return m.group(1).strip()
            # Fallback: look for known department patterns
            dm = re.search(
                r'(Computer Science and Engineering|Electrical Engineering|'
                r'Electronics and Communication Engineering|Mechanical Engineering|'
                r'Civil Engineering|Department of Physics|Department of Chemistry|'
                r'Department of Mathematics|Metallurgical [A-Za-z ]+Engineering|'
                r'Production [A-Za-z ]+Engineering|[A-Za-z& ]+ Engineering)',
                raw_dept_text
            )
            return dm.group(1).strip() if dm else ''

        # Department prefix → keywords for disambiguating same-name faculty
        dept_disambig = {
            'CS': ['computer science', 'cse', ' cs '],
            'CA': ['computer application', ' ca '],
            'EC': ['electronics', 'communication', 'ece', ' ec '],
            'EE': ['electrical', ' ee '],
            'ME': ['mechanical', ' me '],
            'CE': ['civil', ' ce '],
            'PI': ['production', 'industrial', ' pi '],
            'MA': ['mathematics', 'maths', ' math'],
            'PH': ['physics', ' ph '],
            'CH': ['chemistry', ' ch '],
            'MN': ['mining', 'metallurgy', 'metallurgical', ' mn '],
            'BT': ['biotechnology', 'biotech', ' bt '],
        }

        def build_image_record(faculty_match):
            if not faculty_match:
                return None
            code = str(faculty_match.get('code', '')).strip().upper()
            if not code:
                return None
            for record in faculty_records:
                if record['code'] == code:
                    if record.get('image'):
                        return {
                            'name': record['name'],
                            'code': record['code'],
                            'department': extract_clean_dept(record.get('department', '')),
                            'img': record['image'],
                        }
            return None

        # Show chat history
        for i, message in enumerate(history):
            if message['role'] == 'user':
                st.markdown(user_template.replace(
                    '{{MSG}}', message['content']), unsafe_allow_html=True)
            else:
                answer = message['content']
                # Strip any residual boilerplate that slipped through
                answer = _strip_faculty_boilerplate(answer)

                faculty_match = message.get('faculty_match')
                image_record = build_image_record(faculty_match)
                if image_record:
                    logging.info(f"Displaying image for faculty reply: {image_record['name']} ({image_record['code']}) at {image_record['img']}")
                    if os.path.exists(image_record['img']):
                        caption = f"{image_record['name']} ({image_record['code']})"
                        if image_record['department']:
                            caption += f"\n{image_record['department']}"
                        st.image(image_record['img'], caption=caption, width=300)

                # Display trust metrics
                trust_metrics = message.get('trust_metrics', {})
                trust_badge_html = ""

                if trust_metrics and trust_metrics.get('overall_score', 0) > 0:
                    score = trust_metrics.get('overall_score', 0)
                    score_pct = trust_metrics.get('overall_score_percentage', score * 100)
                    confidence = trust_metrics.get('confidence_level', 'Medium')

                    # Determine badge color class
                    if confidence == 'Very High':
                        badge_class = 'trust-very-high'
                        emoji = '🟢'
                    elif confidence == 'High':
                        badge_class = 'trust-high'
                        emoji = '🔵'
                    elif confidence == 'Medium':
                        badge_class = 'trust-medium'
                        emoji = '🟡'
                    elif confidence == 'Low':
                        badge_class = 'trust-low'
                        emoji = '🟠'
                    else:
                        badge_class = 'trust-very-low'
                        emoji = '🔴'

                    trust_badge_html = f'''
<div class="trust-badge {badge_class}">
    {emoji} Trust: {score_pct:.1f}%
</div>
'''

                st.markdown(bot_template.replace('{{MSG}}', answer).replace('{{TRUST_BADGE}}', trust_badge_html), unsafe_allow_html=True)

    def _translate_query_to_english(self, question, language_code):
        """Translate user question to English for canonical retrieval/answering."""
        if not question:
            return ""
        if language_code == 'en':
            return question

        try:
            detected_lang = detect(question)
        except Exception:
            detected_lang = language_code or 'auto'

        try:
            source_lang = detected_lang if detected_lang else 'auto'
            return GoogleTranslator(source=source_lang, target='en').translate(question)
        except Exception as e:
            logging.error(f"Question translation to English failed: {e}")
            return question

    def _is_low_confidence_english_answer(self, answer, trust_metrics):
        """Detect weak English answers that should trigger verification retry."""
        text = (answer or '').strip().lower()
        trust_score = float((trust_metrics or {}).get('overall_score', 0.0) or 0.0)

        if not text:
            return True
        if trust_score < 0.62:
            return True
        weak_markers = [
            "don't have enough information",
            "not available in the provided sources",
            "not confident enough",
            "couldn't generate a response",
            "please try rephrasing",
        ]
        if any(marker in text for marker in weak_markers):
            return True
        return False

    def _verify_english_response(self, english_question, primary_response):
        """Run an English verification pass and choose the more reliable English answer."""
        primary_answer = primary_response.get("answer", "")
        primary_trust = primary_response.get("trust_metrics", {})
        primary_score = float(primary_trust.get("overall_score", 0.0) or 0.0)

        verify_question = (
            "Provide a precise and factual answer in English using only NIT Jamshedpur sources: "
            f"{english_question}"
        )
        verified_response = self.generate_response(verify_question)
        verified_answer = verified_response.get("answer", "")
        verified_trust = verified_response.get("trust_metrics", {})
        verified_score = float(verified_trust.get("overall_score", 0.0) or 0.0)
        verified_is_weak = self._is_low_confidence_english_answer(verified_answer, verified_trust)

        # Prefer verified result when it improves trust and is non-empty.
        if verified_answer and verified_score >= primary_score:
            return {
                "answer": verified_answer,
                "trust_metrics": verified_trust,
                "faculty_match": verified_response.get("faculty_match") or primary_response.get("faculty_match"),
            }

        # If primary is weak, only replace it with a meaningfully stronger verified result.
        if (
            self._is_low_confidence_english_answer(primary_answer, primary_trust)
            and verified_answer
            and not verified_is_weak
            and verified_score >= (primary_score + 0.03)
        ):
            return {
                "answer": verified_answer,
                "trust_metrics": verified_trust,
                "faculty_match": verified_response.get("faculty_match") or primary_response.get("faculty_match"),
            }

        return primary_response

    def handle_user_input(self, user_question):
        if user_question and user_question.strip():
            try:
                language_code = st.session_state.get('language_code', 'en')
                
                # Add user question to history in original language
                st.session_state.history.append({
                    "role": "user",
                    "content": user_question
                })
                
                # Canonical flow: query -> English -> answer/verify in English -> translate back.
                translated_question = self._translate_query_to_english(user_question, language_code)
                
                # Generate response in English
                logging.info(f"Calling generate_response with: {translated_question}")
                response_data = self.generate_response(translated_question)
                response_data = self._verify_english_response(translated_question, response_data)
                response_content = response_data.get("answer", "")
                trust_metrics = response_data.get("trust_metrics", {})
                faculty_match = response_data.get("faculty_match")
                logging.info(f"Response content: {response_content[:100]}...")
                
                if not response_content or response_content.strip() == "":
                    response_content = "I couldn't generate a response. Please try asking differently."
                
                # Translate response back to selected language
                if language_code != 'en':
                    try:
                        final_answer = GoogleTranslator(source='en', target=language_code).translate(response_content)
                    except Exception as trans_err:
                        logging.error(f"Translation failed: {trans_err}")
                        final_answer = response_content  # Use English if translation fails
                else:
                    final_answer = response_content
                
                # Add bot response to history in selected language
                st.session_state.history.append({
                    "role": "bot",
                    "content": final_answer,
                    "trust_metrics": trust_metrics,
                    "faculty_match": faculty_match
                })
                logging.info(f"Added response to history: {final_answer[:100]}...")
                
            except Exception as e:
                # Fallback to English if translation fails
                logging.error(f"Translation error: {e}")
                if "user" not in [h["role"] for h in st.session_state.history[-1:]]:
                    st.session_state.history.append({
                        "role": "user",
                        "content": user_question
                    })
                language_code = st.session_state.get('language_code', 'en')
                translated_question = self._translate_query_to_english(user_question, language_code)
                user_response_data = self.generate_response(translated_question)
                user_response_data = self._verify_english_response(translated_question, user_response_data)
                fallback_answer = user_response_data.get("answer", "")
                if language_code != 'en' and fallback_answer:
                    try:
                        fallback_answer = GoogleTranslator(source='en', target=language_code).translate(fallback_answer)
                    except Exception as trans_err:
                        logging.error(f"Fallback response translation failed: {trans_err}")
                st.session_state.history.append({
                    "role": "bot",
                    "content": fallback_answer,
                    "trust_metrics": user_response_data.get("trust_metrics", {}),
                    "faculty_match": user_response_data.get("faculty_match")
                })

    def load_ui(self):
        self.load_css_styles()

        self.display_sidebar()

        # Title in selected language
        titles = {
            "English": "Hello, I am an AI Chatbot for NIT Jamshedpur 👩🏻‍🦰",
            "Hindi (हिंदी)": "नमस्ते, मैं NIT जमशेदपुर के लिए एक AI चैटबॉट हूं 👩🏻‍🦰",
            "Bengali (বাংলা)": "হ্যালো, আমি NIT জামশেদপুরের জন্য একটি AI চ্যাটবট 👩🏻‍🦰",
            "Telugu (తెలుగు)": "హలో, నేను NIT జంషెడ్‌పూర్ కోసం AI చాట్‌బాట్ 👩🏻‍🦰",
            "Marathi (मराठी)": "नमस्कार, मी NIT जमशेदपूर साठी AI चॅटबॉट आहे 👩🏻‍🦰",
            "Tamil (தமிழ்)": "வணக்கம், நான் NIT ஜம்ஷெட்பூருக்கான AI சாட்பாட் 👩🏻‍🦰",
            "Urdu (اردو)": "ہیلو، میں NIT جمشید پور کے لیے AI چیٹ بوٹ ہوں 👩🏻‍🦰",
            "Gujarati (ગુજરાતી)": "હેલો, હું NIT જમશેદપુર માટે AI ચેટબોટ છું 👩🏻‍🦰",
            "Kannada (ಕನ್ನಡ)": "ಹಲೋ, ನಾನು NIT ಜಮ್ಶೆಡ್‌ಪೂರ್‌ಗಾಗಿ AI ಚಾಟ್‌ಬಾಟ್ 👩🏻‍🦰",
            "Malayalam (മലയാളം)": "ഹലോ, ഞാൻ NIT ജംഷഡ്‌പൂരിനായി ഒരു AI ചാറ്റ്ബോട്ട് ആണ് 👩🏻‍🦰",
            "Punjabi (ਪੰਜਾਬੀ)": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ NIT ਜਮਸ਼ੇਦਪੁਰ ਲਈ AI ਚੈਟਬੋਟ ਹਾਂ 👩🏻‍🦰",
            "Odia (ଓଡ଼ିଆ)": "ହେଲୋ, ମୁଁ NIT ଜାମସେଡପୁର ପାଇଁ ଏକ AI ଚାଟବଟ୍ 👩🏻‍🦰",
            "Assamese (অসমীয়া)": "নমস্কাৰ, মই NIT জামশ্বেদপুৰৰ বাবে এটা AI চেটবট 👩🏻‍🦰",
            "Nepali (नेपाली)": "नमस्ते, म NIT जमशेदपुरको लागि AI च्याटबोट हुँ 👩🏻‍🦰"
        }
        
        placeholders = {
            "English": "Ask a question about NIT Jamshedpur...",
            "Hindi (हिंदी)": "NIT जमशेदपुर के बारे में सवाल पूछें...",
            "Bengali (বাংলা)": "NIT জামশেদপুর সম্পর্কে একটি প্রশ্ন জিজ্ঞাসা করুন...",
            "Telugu (తెలుగు)": "NIT జంషెడ్‌పూర్ గురించి ఒక ప్రశ్న అడగండి...",
            "Marathi (मराठी)": "NIT जमशेदपूर बद्दल प्रश्न विचारा...",
            "Tamil (தமிழ்)": "NIT ஜம்ஷெட்பூரைப் பற்றி ஒரு கேள்வி கேளுங்கள்...",
            "Urdu (اردو)": "NIT جمشید پور کے بارے میں سوال پوچھیں...",
            "Gujarati (ગુજરાતી)": "NIT જમશેદપુર વિશે પ્રશ્ન પૂછો...",
            "Kannada (ಕನ್ನಡ)": "NIT ಜಮ್ಶೆಡ್‌ಪೂರ್ ಬಗ್ಗೆ ಪ್ರಶ್ನೆ ಕೇಳಿ...",
            "Malayalam (മലയാളം)": "NIT ജംഷഡ്‌പൂരിനെക്കുറിച്ച് ഒരു ചോദ്യം ചോദിക്കുക...",
            "Punjabi (ਪੰਜਾਬੀ)": "NIT ਜਮਸ਼ੇਦਪੁਰ ਬਾਰੇ ਸਵਾਲ ਪੁੱਛੋ...",
            "Odia (ଓଡ଼ିଆ)": "NIT ଜାମସେଡପୁର ବିଷୟରେ ଏକ ପ୍ରଶ୍ନ ପଚାରନ୍ତୁ...",
            "Assamese (অসমীয়া)": "NIT জামশ্বেদপুৰৰ বিষয়ে এটা প্ৰশ্ন সোধক...",
            "Nepali (नेपाली)": "NIT जमशेदपुरको बारेमा प्रश्न सोध्नुहोस्..."
        }
        
        selected_lang = st.session_state.get('selected_language', 'English')
        title_text = titles.get(selected_lang, titles['English'])

        total_questions = sum(1 for msg in st.session_state.history if msg.get('role') == 'user')
        trust_values = []
        for msg in st.session_state.history:
            if msg.get('role') != 'bot':
                continue
            score = msg.get('trust_metrics', {}).get('overall_score', 0)
            if score and score > 0:
                trust_values.append(score * 100)
        avg_trust = (sum(trust_values) / len(trust_values)) if trust_values else 0

        st.markdown(
            f"""
            <div class="app-hero">
                <h1>{title_text}</h1>
                <p>Ask naturally. Get grounded answers with clear trust percentage.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="stats-strip">
                <div class="stat-pill">
                    <span class="stat-label">Conversations</span>
                    <span class="stat-value">{total_questions}</span>
                </div>
                <div class="stat-pill">
                    <span class="stat-label">Average Trust</span>
                    <span class="stat-value">{avg_trust:.1f}%</span>
                </div>
                <div class="stat-pill">
                    <span class="stat-label">Language</span>
                    <span class="stat-value">{selected_lang}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        quick_actions = {
            "English": [
                ("Admissions", "What is the admission process for B.Tech at NIT Jamshedpur?"),
                ("Placements", "What are the latest placement highlights of NIT Jamshedpur?"),
                ("Faculty", "Tell me about CSE faculty research areas at NIT Jamshedpur."),
                ("Hostel", "What hostel facilities are available at NIT Jamshedpur?")
            ]
        }
        default_actions = quick_actions["English"]
        language_actions = quick_actions.get(selected_lang, default_actions)

        st.markdown('<div class="quick-title">Popular Questions</div>', unsafe_allow_html=True)
        action_cols = st.columns(4)
        for idx, (label, prompt) in enumerate(language_actions):
            if action_cols[idx].button(label, key=f"quick_action_{idx}", use_container_width=True):
                self.handle_user_input(prompt)
                st.rerun()

        # ── Text input ───────────────────────────────────────────────────────
        st.markdown("### Ask Your Question")
        with st.form(key="text_input_form", clear_on_submit=True):
            user_question = st.text_input(
                'Question:',
                placeholder=placeholders.get(selected_lang, placeholders['English']),
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send ➤")

        if submitted and user_question and user_question.strip():
            self.handle_user_input(user_question)

        # ── Chat history ─────────────────────────────────────────────────────
        self.display_messages(st.session_state.history)

if __name__ == "__main__":
    chatbot = ChatBot()
    chatbot.run()


# https://www.shiksha.com/college/nit-jamshedpur-national-institute-of-technology-24366/questions-15?sort_by=relevance
# https://education.indianexpress.com/engineering-university/national-institute-of-technology-nit-jamshedpur#faqs
# https://www.indcareer.com/en/nit-jamshedpur-admission/#Frequently_Asked_Questions_FAQs
# https://www.collegedekho.com/colleges/nit-jamshedpur-qna
# https://www.careers360.com/university/national-institute-of-technology-jamshedpur/all-questions?page=15
# https://www.upgrad.com/universities/nit-jamshedpur/admissions/
# https://collegedunia.com/qna?college=25584
