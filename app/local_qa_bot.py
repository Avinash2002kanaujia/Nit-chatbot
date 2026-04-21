"""
Local Mistral 7B QA Bot with LoRA Fine-tuning

This bot runs completely locally without API calls.
Supports fine-tuned LoRA adapters for domain-specific knowledge.
"""

import re
import csv
import json
import os
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None
from config import Config


class LocalMistralQABot:
    """Local QA bot using fine-tuned Mistral 7B."""
    
    def __init__(self, adapter_path: str = None, use_8bit: bool = False, model_only: bool = False):
        """
        Initialize local Mistral model.
        
        Args:
            adapter_path: Path to LoRA adapter checkpoint
            use_8bit: Use 8-bit quantization for smaller memory footprint
            model_only: If True, bypass deterministic memory/routing shortcuts and use generation path
        """
        if adapter_path is None:
            adapter_path = Config.LOCAL_ADAPTER_PATH

        self.memory_high_conf_threshold = float(os.getenv("LOCAL_MEMORY_HIGH_CONF", "0.78"))
        self.memory_medium_conf_threshold = float(os.getenv("LOCAL_MEMORY_MEDIUM_CONF", "0.58"))

        self.model_only = model_only

        self.qa_rows = []
        self.qa_rows_with_norm = []
        self.query_answer_map = {}
        self.query_compact_answer_map = {}
        self.faculty_profiles = []
        self.qa_vectorizer = None
        self.qa_matrix = None
        self.qa_char_vectorizer = None
        self.qa_char_matrix = None
        self.semantic_model = None
        self.qa_semantic_embeddings = None
        self.last_match_confidence = 0.0
        self.last_match_method = "none"
        self._load_qa_memory()

        base_model_id = self._resolve_base_model_id(adapter_path)
        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self.has_adapter = False
        self._model_loaded = False

        print("📥 Local QA router initialized")
        print(f"   Base model (lazy-load): {self.base_model_id}")
        if adapter_path:
            print(f"   Adapter path: {adapter_path}")
        print("   Model weights will load only when generation is required.\n")

        if os.getenv("LOCAL_EAGER_MODEL_LOAD", "false").lower() == "true":
            self._ensure_model_loaded()

    def _ensure_model_loaded(self):
        """Load tokenizer/model lazily to keep deterministic routing fast and stable."""
        if self._model_loaded:
            return

        print("🔄 Loading local generation model on demand...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.float16
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "cpu"
            dtype = torch.float32
        else:
            device = "cpu"
            dtype = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        self.has_adapter = False
        if self.adapter_path:
            try:
                print(f"📊 Loading LoRA adapter from: {self.adapter_path}")
                self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
                self.has_adapter = True
            except Exception as e:
                print(f"⚠️  Could not load adapter: {e}")
                print("   Using base model without fine-tuning")

        if device == "cpu" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.model = self.model.to("mps")
            self.device = "mps:0"
        else:
            self.model = self.model.to(device)
            self.device = device

        self.model.eval()
        self._model_loaded = True
        print(f"✅ Generation model ready on {self.device}\n")

    @staticmethod
    def _resolve_base_model_id(adapter_path: str) -> str:
        """Resolve the base model used for an adapter, falling back to Config."""
        default_model = Config.HF_MODEL_ID
        if not adapter_path:
            return default_model

        adapter_dir = Path(adapter_path)
        if not adapter_dir.is_absolute():
            adapter_dir = (Path(__file__).resolve().parent / adapter_dir).resolve()

        candidate_files = [
            adapter_dir / "training_summary.json",
            adapter_dir / "adapter_config.json",
        ]

        for file_path in candidate_files:
            if not file_path.exists():
                continue
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict):
                    model_name = payload.get("model") or payload.get("base_model_name_or_path")
                    if model_name:
                        return model_name
            except Exception:
                continue

        return default_model

    @staticmethod
    def _normalize_query(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        # Remove common honorifics so variants like "Dr DK Shaw" and "DK Shaw" align.
        text = re.sub(r"\b(dr|prof|professor|mr|mrs|ms|miss|sir)\b", " ", text)
        # Merge spaced initials (e.g., "d k shaw" -> "dk shaw").
        prev = None
        while prev != text:
            prev = text
            text = re.sub(r"\b([a-z])\s+([a-z])\b", r"\1\2", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _extract_person_candidate(question: str) -> str:
        """Extract probable person/entity phrase from common faculty-profile question forms."""
        q = LocalMistralQABot._normalize_query(question)
        patterns = [
            r"^who\s+is\s+(.+)$",
            r"^tell\s+me\s+about\s+(.+)$",
            r"^can\s+you\s+tell\s+me\s+about\s+(.+)$",
            r"^give\s+details\s+about\s+(.+)$",
            r"^details\s+of\s+(.+)$",
            r"^information\s+about\s+(.+)$",
        ]
        for pattern in patterns:
            m = re.match(pattern, q)
            if m:
                cand = re.sub(r"\s+", " ", m.group(1)).strip()
                if cand:
                    return cand
        return ""

    @staticmethod
    def _name_signature(name_text: str):
        """Return (tokens, initials, surname) for robust person-name matching."""
        norm = LocalMistralQABot._normalize_query(name_text)
        tokens = [t for t in norm.split() if t]
        if not tokens:
            return [], "", ""
        surname = tokens[-1]
        given_tokens = tokens[:-1]

        # If given name is a compact initial chunk (e.g., "dk"), keep it as initials.
        if len(given_tokens) == 1 and given_tokens[0].isalpha() and 1 < len(given_tokens[0]) <= 4:
            initials = given_tokens[0]
        else:
            initials = "".join(t[0] for t in given_tokens if t)
        surname = tokens[-1]
        return tokens, initials, surname

    def _lookup_by_person_match(self, question: str):
        """Return answer when a person name/entity matches despite phrasing/title variation."""
        candidate = self._extract_person_candidate(question)
        if not candidate or not self.qa_rows:
            return None

        candidate_compact = re.sub(r"[^a-z0-9]", "", candidate)
        if not candidate_compact:
            return None

        for row in self.qa_rows:
            query_norm = self._normalize_query(row.get("query", ""))
            query_compact = re.sub(r"[^a-z0-9]", "", query_norm)

            # Match both compact and tokenized forms for robustness.
            compact_ratio = SequenceMatcher(None, candidate_compact, query_compact).ratio() if query_compact else 0.0
            if candidate in query_norm or candidate_compact in query_compact or compact_ratio >= 0.90:
                ans = self._clean_generated_answer(row.get("answer", ""))
                if ans and not self._is_generic_answer(ans):
                    self.last_match_confidence = 0.98 if compact_ratio < 0.90 else 0.93
                    self.last_match_method = "person-direct" if compact_ratio < 0.90 else "person-direct-fuzzy"
                    return ans

        # Fallback: match by initials + surname (e.g., "dk shaw" -> "dilip kumar shaw").
        _, cand_initials, cand_surname = self._name_signature(candidate)
        if cand_surname:
            for prof in self.faculty_profiles:
                prof_surname = prof.get("surname", "")
                surname_ratio = SequenceMatcher(None, prof_surname, cand_surname).ratio() if prof_surname else 0.0
                if prof_surname != cand_surname and surname_ratio < 0.80:
                    continue
                prof_initials = prof.get("initials", "")
                if cand_initials and prof_initials and not prof_initials.startswith(cand_initials):
                    continue
                ans = self._clean_generated_answer(prof.get("answer", ""))
                if ans and not self._is_generic_answer(ans):
                    self.last_match_confidence = 0.95 if prof_surname == cand_surname else 0.90
                    self.last_match_method = "person-initials" if prof_surname == cand_surname else "person-initials-fuzzy"
                    return ans
        return None

    def _load_qa_memory(self):
        """Load training Q/A pairs for fast nearest-neighbor answer lookup."""
        data_root = Path(__file__).parent.parent / "data"
        csv_candidates = [
            data_root / "nit_jsr_chatbot_dataset_mapped.csv",
            data_root / "nit_jsr_chatbot_dataset.csv",
            data_root / "nit_jsr_training_dataset.csv",
        ]

        try:
            merged_rows = []
            seen_pairs = set()
            for csv_path in csv_candidates:
                if not csv_path.exists():
                    continue
                with open(csv_path, "r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    query = row.get("Query", "").strip()
                    answer = (row.get("Ground Truth", "") or row.get("Ground_Truth", "")).strip()
                    if not query or not answer:
                        continue
                    pair_key = (
                        self._normalize_query(query),
                        re.sub(r"\s+", " ", answer.lower()).strip(),
                    )
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    merged_rows.append({"Query": query, "Ground Truth": answer})

            self.qa_rows = [
                {
                    "query": row.get("Query", "").strip(),
                    "answer": (row.get("Ground Truth", "") or row.get("Ground_Truth", "")).strip(),
                }
                for row in merged_rows
                if row.get("Query") and (row.get("Ground Truth") or row.get("Ground_Truth"))
            ]

            grouped_answers = defaultdict(list)
            grouped_compact_answers = defaultdict(list)
            for qa in self.qa_rows:
                query_norm = self._normalize_query(qa.get("query", ""))
                compact_norm = re.sub(r"\s+", "", query_norm)
                answer = self._clean_generated_answer(qa.get("answer", ""))
                if not query_norm or not answer:
                    continue
                grouped_answers[query_norm].append(answer)
                if compact_norm:
                    grouped_compact_answers[compact_norm].append(answer)

            self.query_answer_map = {}
            for key, answers in grouped_answers.items():
                counts = Counter(answers)
                best = sorted(counts.items(), key=lambda item: (item[1], len(item[0])), reverse=True)[0][0]
                if best:
                    self.query_answer_map[key] = best

            self.query_compact_answer_map = {}
            for key, answers in grouped_compact_answers.items():
                counts = Counter(answers)
                best = sorted(counts.items(), key=lambda item: (item[1], len(item[0])), reverse=True)[0][0]
                if best:
                    self.query_compact_answer_map[key] = best

            self.qa_rows_with_norm = [
                {
                    "query": qa["query"],
                    "query_norm": self._normalize_query(qa["query"]),
                    "answer": qa["answer"],
                }
                for qa in self.qa_rows
                if qa.get("query") and qa.get("answer")
            ]

            self.faculty_profiles = []
            for qa in self.qa_rows:
                q_norm = self._normalize_query(qa.get("query", ""))
                m = re.match(r"^who\s+is\s+(.+?)(?:\s+at\s+nit\s+jamshedpur)?$", q_norm)
                if not m:
                    continue
                name_part = m.group(1).strip()
                tokens, initials, surname = self._name_signature(name_part)
                if not tokens or not surname:
                    continue
                self.faculty_profiles.append(
                    {
                        "name": " ".join(tokens),
                        "initials": initials,
                        "surname": surname,
                        "answer": qa.get("answer", ""),
                    }
                )

            if not self.qa_rows:
                return

            normalized_queries = [self._normalize_query(r["query"]) for r in self.qa_rows]
            self.qa_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            self.qa_matrix = self.qa_vectorizer.fit_transform(normalized_queries)

            # Character n-grams improve resilience to slight spelling/format differences.
            self.qa_char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self.qa_char_matrix = self.qa_char_vectorizer.fit_transform(normalized_queries)

            # Semantic encoder for paraphrase-aware nearest-query matching.
            if SentenceTransformer is not None:
                try:
                    st_device = "mps" if torch.backends.mps.is_available() else "cpu"
                    self.semantic_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=st_device)
                    self.qa_semantic_embeddings = self.semantic_model.encode(
                        normalized_queries,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                except Exception as e:
                    print(f"⚠️  Semantic matcher init failed, continuing with TF-IDF only: {e}")
                    self.semantic_model = None
                    self.qa_semantic_embeddings = None
            print(f"📚 Loaded {len(self.qa_rows)} Q/A memory entries")
        except Exception as e:
            print(f"⚠️  Q/A memory load failed: {e}")
            self.qa_rows = []
            self.qa_rows_with_norm = []
            self.query_answer_map = {}
            self.query_compact_answer_map = {}
            self.qa_vectorizer = None
            self.qa_matrix = None
            self.qa_char_vectorizer = None
            self.qa_char_matrix = None
            self.semantic_model = None
            self.qa_semantic_embeddings = None

    def _lookup_exact_query_answer(self, question: str):
        """Fast deterministic lookup for exact/near-exact normalized query matches."""
        q_norm = self._normalize_query(question)
        if not q_norm:
            return None

        exact = self.query_answer_map.get(q_norm)
        if exact:
            self.last_match_confidence = 0.995
            self.last_match_method = "exact-query"
            return exact

        compact = re.sub(r"\s+", "", q_norm)
        compact_match = self.query_compact_answer_map.get(compact)
        if compact_match:
            self.last_match_confidence = 0.985
            self.last_match_method = "exact-query-compact"
            return compact_match

        return None

    def _detect_intent(self, question: str) -> str:
        """Lightweight intent detection for threshold/routing control."""
        q = self._normalize_query(question)

        if any(k in q for k in ["who is", "faculty", "professor", "teacher", "research area", "department"]):
            return "faculty"
        if any(k in q for k in [
            "admission", "eligibility", "jee", "josaa", "gate", "mca", "mtech", "btech", "phd",
            "fee", "fees", "tuition", "hostel fee", "fee structure", "waiver", "scholarship"
        ]):
            return "admissions"
        if any(k in q for k in ["placement", "salary", "package", "ctc", "recruiter", "job"]):
            return "placements"
        if any(k in q for k in ["hostel", "mess", "accommodation"]):
            return "hostel"
        if any(k in q for k in ["distance", "how far", "from", "to"]):
            return "distance"
        return "general"

    def _intent_keywords(self, intent: str):
        keyword_map = {
            "faculty": ["faculty", "professor", "who is", "research", "department"],
            "admissions": [
                "admission", "eligibility", "jee", "josaa", "gate", "mtech", "btech", "mca", "phd",
                "fee", "fees", "tuition", "hostel fee", "fee structure", "waiver", "scholarship"
            ],
            "placements": ["placement", "salary", "package", "ctc", "recruiter"],
            "hostel": ["hostel", "mess", "accommodation"],
            "distance": ["distance", "how far", "from", "to"],
            "general": [],
        }
        return keyword_map.get(intent, [])

    def _intent_threshold(self, intent: str) -> float:
        intent_thresholds = {
            "faculty": max(0.60, self.memory_medium_conf_threshold),
            "admissions": max(0.50, self.memory_medium_conf_threshold),
            "placements": max(0.50, self.memory_medium_conf_threshold),
            "hostel": max(0.48, self.memory_medium_conf_threshold),
            "distance": max(0.45, self.memory_medium_conf_threshold),
            "general": self.memory_medium_conf_threshold,
        }
        return intent_thresholds.get(intent, self.memory_medium_conf_threshold)

    def _lookup_intent_answer(self, question: str, intent: str):
        """Deterministic nearest-query router constrained by intent keywords."""
        if not self.qa_rows_with_norm:
            return None

        q_norm = self._normalize_query(question)
        if not q_norm:
            return None

        q_tokens = set(q_norm.split())
        intent_keywords = self._intent_keywords(intent)

        candidates = self.qa_rows_with_norm
        if intent_keywords:
            filtered = []
            for row in candidates:
                candidate_norm = row["query_norm"]
                if any(k in candidate_norm for k in intent_keywords):
                    filtered.append(row)
            if filtered:
                candidates = filtered

        best_row = None
        best_score = -1.0

        for row in candidates:
            candidate_norm = row["query_norm"]
            c_tokens = set(candidate_norm.split())
            overlap = (len(q_tokens & c_tokens) / len(q_tokens | c_tokens)) if (q_tokens and c_tokens) else 0.0
            seq_ratio = SequenceMatcher(None, q_norm, candidate_norm).ratio()
            score = (0.60 * seq_ratio) + (0.40 * overlap)
            if score > best_score:
                best_score = score
                best_row = row

        min_score = self._intent_threshold(intent)
        if best_row and best_score >= min_score:
            answer = self._clean_generated_answer(best_row.get("answer", ""))
            if answer and not self._is_generic_answer(answer):
                self.last_match_confidence = best_score
                self.last_match_method = f"intent-router-{intent}"
                return answer

        return None

    def _find_answer_by_query_fragment(self, query_fragment: str):
        """Find an answer whose training query contains the provided fragment."""
        if not self.qa_rows:
            return None

        target = self._normalize_query(query_fragment)
        if not target:
            return None

        for row in self.qa_rows:
            query_norm = self._normalize_query(row.get("query", ""))
            if target in query_norm:
                candidate = self._clean_generated_answer(row.get("answer", ""))
                if candidate and not self._is_generic_answer(candidate):
                    self.last_match_confidence = 0.80
                    self.last_match_method = f"fragment-match:{target[:30]}"
                    return candidate

        return None

    def _find_answer_by_query_terms(self, required_terms, optional_terms=None):
        """Find an answer whose query contains all required terms and most optional terms."""
        if not self.qa_rows:
            return None

        required_terms = [self._normalize_query(t) for t in (required_terms or []) if t]
        optional_terms = [self._normalize_query(t) for t in (optional_terms or []) if t]
        if not required_terms:
            return None

        best = None
        best_score = -1
        for row in self.qa_rows:
            query_norm = self._normalize_query(row.get("query", ""))
            if not query_norm:
                continue
            if not all(term in query_norm for term in required_terms):
                continue

            optional_hits = sum(1 for term in optional_terms if term in query_norm)
            score = optional_hits * 10 + len(query_norm)

            candidate = self._clean_generated_answer(row.get("answer", ""))
            if not candidate or self._is_generic_answer(candidate):
                continue

            if score > best_score:
                best_score = score
                best = candidate

        if best:
            self.last_match_confidence = max(self.last_match_confidence, 0.82)
            self.last_match_method = "query-terms-match"
        return best

    @staticmethod
    def _is_generic_answer(answer: str) -> bool:
        """Detect placeholder-style answers that are not useful in chat."""
        low = (answer or "").lower()
        return (
            "provides comprehensive information on this topic" in low
            or "visit nitjsr.ac.in" in low and len(low.split()) < 30
        )

    def _route_admission_requirements(self, question: str):
        """Provide a complete canonical answer for generic admission-requirement queries."""
        q = self._normalize_query(question)
        if "admission" not in q:
            return None
        if not any(term in q for term in ["requirement", "requirements", "process", "eligibility", "criteria"]):
            return None

        btech = self._find_answer_by_query_fragment("eligibility criteria for b tech")
        mtech = self._find_answer_by_query_fragment("eligibility criteria for m tech")
        mca = self._find_answer_by_query_fragment("eligibility criteria for mca")
        phd = self._find_answer_by_query_fragment("eligibility criteria for phd")

        parts = []
        if btech:
            parts.append(f"B.Tech: {btech}")
        if mtech:
            parts.append(f"M.Tech: {mtech}")
        if mca:
            parts.append(f"MCA: {mca}")
        if phd:
            parts.append(f"PhD: {phd}")

        if parts:
            self.last_match_confidence = 0.84
            self.last_match_method = "admission-router"
            return self._clean_generated_answer(
                "For NIT Jamshedpur, admission requirements vary by program. "
                + " ".join(parts)
            )

        return (
            "For NIT Jamshedpur, admission requirements vary by program. "
            "For B.Tech, candidates need 10+2 with Physics, Chemistry, and Mathematics, "
            "along with a valid JEE Main score and JoSAA counseling. "
            "For M.Tech, a relevant B.Tech/BE degree and valid GATE score are typically required. "
            "For MCA, a bachelor's degree with Mathematics and institute admission process applies. "
            "For PhD, a relevant master's degree with institute test/interview and preferred GATE/NET is expected."
        )

    def _route_admission_process_queries(self, question: str):
        """Return program-specific admission process details from dataset patterns."""
        q = self._normalize_query(question)
        if "admission" not in q and "process" not in q:
            return None

        program = None
        if "btech" in q or "b tech" in q:
            program = "btech"
        elif "mtech" in q or "m tech" in q:
            program = "mtech"
        elif "mca" in q or re.search(r"\bca\b", q):
            program = "mca"
        elif "phd" in q:
            program = "phd"

        if program == "btech":
            ans = self._find_answer_by_query_terms(["admission", "b tech"], ["jee", "josaa", "csab"])
            if ans:
                self.last_match_confidence = max(self.last_match_confidence, 0.84)
                self.last_match_method = "admission-process-btech"
                return ans
        if program == "mtech":
            ans = self._find_answer_by_query_terms(["admission", "m tech"], ["ccmt", "gate"])
            if ans:
                self.last_match_confidence = max(self.last_match_confidence, 0.84)
                self.last_match_method = "admission-process-mtech"
                return ans
        if program == "mca":
            ans = self._find_answer_by_query_terms(["admission", "mca"], ["nimcet", "ccmn", "lateral"])
            if ans:
                self.last_match_confidence = max(self.last_match_confidence, 0.84)
                self.last_match_method = "admission-process-mca"
                return ans
        if program == "phd":
            ans = self._find_answer_by_query_terms(["admission", "phd"], ["gate", "net", "interview"])
            if ans:
                self.last_match_confidence = max(self.last_match_confidence, 0.84)
                self.last_match_method = "admission-process-phd"
                return ans

        # Generic fallback
        ans = self._find_answer_by_query_terms(["admission"], ["process", "eligibility"])
        if ans:
            self.last_match_confidence = max(self.last_match_confidence, 0.82)
            self.last_match_method = "admission-process-generic"
            return ans
        return None

    def _route_fee_queries(self, question: str):
        """Provide direct fee-related answers from curated memory for common fee questions."""
        q = self._normalize_query(question)
        if not any(term in q for term in ["fee", "fees", "tuition", "hostel fee", "fee structure", "waiver"]):
            return None

        program = None
        if "btech" in q or "b tech" in q:
            program = "b tech"
        elif "mtech" in q or "m tech" in q:
            program = "m tech"
        elif "mca" in q:
            program = "mca"
        elif "phd" in q:
            program = "phd"

        # Prefer program-specific fee structure/tuition response when available.
        if program:
            ans = self._find_answer_by_query_terms(
                ["fee", program],
                ["fee structure", "tuition", "hostel", "2025", "2026"]
            )
            if ans:
                self.last_match_confidence = max(self.last_match_confidence, 0.84)
                self.last_match_method = "fee-router-program"

                # Add category-wise details when available.
                category = self._find_answer_by_query_terms(
                    ["fee", "concession"],
                    ["sc", "st", "waiver", "exempt"]
                ) or self._find_answer_by_query_terms(["sc", "st", "fee"], ["waiver", "exempt"])

                hostel = self._find_answer_by_query_terms(["hostel", "fee"], ["mess", "per year"])

                summary_parts = [f"Program Fee Structure: {ans}"]
                if category:
                    summary_parts.append(f"Category-wise (SC/ST concession): {category}")
                if hostel and "hostel" in q:
                    summary_parts.append(f"Hostel/Mess: {hostel}")
                return "\n\n".join(summary_parts)

        # Handle hostel/general fee queries.
        hostel_ans = self._find_answer_by_query_terms(["hostel", "fee"], ["mess", "per year"])
        tuition_ans = self._find_answer_by_query_terms(["tuition", "fee"], ["b tech", "m tech", "mca", "phd"])
        structure_ans = self._find_answer_by_query_terms(["fee structure"], ["b tech", "m tech", "mca", "phd"])
        waiver_ans = self._find_answer_by_query_terms(["fee", "concession"], ["sc", "st", "waiver", "exempt"]) or \
            self._find_answer_by_query_terms(["sc", "st", "fee"], ["waiver", "exempt"])

        if "hostel" in q and hostel_ans:
            self.last_match_confidence = max(self.last_match_confidence, 0.82)
            self.last_match_method = "fee-router-hostel"
            return hostel_ans

        parts = []
        if structure_ans:
            parts.append(f"Fee Structure: {structure_ans}")
        elif tuition_ans:
            parts.append(f"Tuition Fee: {tuition_ans}")
        if waiver_ans:
            parts.append(f"Category-wise (SC/ST concession): {waiver_ans}")

        if parts:
            self.last_match_confidence = max(self.last_match_confidence, 0.82)
            self.last_match_method = "fee-router-general"
            return "\n\n".join(parts)

        return None

    def _lookup_known_answer(
        self,
        question: str,
        min_score: float = 0.90,
        top_k: int = 6,
        allow_generic: bool = False,
        return_confidence: bool = False,
    ):
        """Return best known answer from top candidates if confidence meets threshold."""
        self.last_match_confidence = 0.0
        self.last_match_method = "none"
        if not self.qa_rows or self.qa_vectorizer is None or self.qa_matrix is None:
            return (None, 0.0) if return_confidence else None

        normalized_question = self._normalize_query(question)
        if not normalized_question:
            return (None, 0.0) if return_confidence else None

        person_candidate = self._extract_person_candidate(question)
        _, _, person_surname = self._name_signature(person_candidate) if person_candidate else ([], "", "")

        # First try explicit person/entity matching for profile-style questions.
        direct_person_match = self._lookup_by_person_match(question)
        if direct_person_match:
            return (direct_person_match, 0.98) if return_confidence else direct_person_match

        q_vec = self.qa_vectorizer.transform([normalized_question])
        word_scores = linear_kernel(q_vec, self.qa_matrix).flatten()
        if len(word_scores) == 0:
            return (None, 0.0) if return_confidence else None

        if self.qa_char_vectorizer is not None and self.qa_char_matrix is not None:
            q_char_vec = self.qa_char_vectorizer.transform([normalized_question])
            char_scores = linear_kernel(q_char_vec, self.qa_char_matrix).flatten()
        else:
            char_scores = np.zeros_like(word_scores)

        if self.semantic_model is not None and self.qa_semantic_embeddings is not None:
            q_sem = self.semantic_model.encode([normalized_question], normalize_embeddings=True, show_progress_bar=False)[0]
            semantic_scores = np.dot(self.qa_semantic_embeddings, q_sem)
        else:
            semantic_scores = word_scores

        # Hybrid semantic score: robust for paraphrases + lexical robustness.
        scores = (0.55 * semantic_scores) + (0.30 * word_scores) + (0.15 * char_scores)

        q_tokens = set(normalized_question.split())

        def _token_overlap(a_tokens, b_tokens):
            if not a_tokens or not b_tokens:
                return 0.0
            inter = len(a_tokens & b_tokens)
            union = len(a_tokens | b_tokens)
            return inter / union if union else 0.0

        ranked_idx = scores.argsort()[::-1][:top_k]
        best_answer = None
        best_confidence = 0.0

        for idx in ranked_idx:
            cosine_score = float(scores[int(idx)])

            # For person-profile questions, ensure surname matches before accepting.
            if person_surname:
                candidate_query = self.qa_rows[int(idx)]["query"]
                cand_person = self._extract_person_candidate(candidate_query) or candidate_query
                _, _, cand_surname = self._name_signature(cand_person)
                surname_ratio = SequenceMatcher(None, cand_surname, person_surname).ratio() if cand_surname else 0.0
                if cand_surname and cand_surname != person_surname and surname_ratio < 0.80:
                    continue

            candidate = self._clean_generated_answer(self.qa_rows[int(idx)]["answer"])
            if not candidate:
                continue
            if not allow_generic and self._is_generic_answer(candidate):
                continue

            cand_query_norm = self._normalize_query(self.qa_rows[int(idx)]["query"])
            cand_tokens = set(cand_query_norm.split())
            overlap_score = _token_overlap(q_tokens, cand_tokens)

            # Composite confidence: semantic similarity + lexical overlap.
            confidence = (0.75 * cosine_score) + (0.25 * overlap_score)
            confidence = max(0.0, min(1.0, confidence))

            if confidence > best_confidence:
                best_confidence = confidence
                best_answer = candidate

        if best_answer and best_confidence >= min_score:
            self.last_match_confidence = best_confidence
            self.last_match_method = "hybrid-semantic"
            return (best_answer, best_confidence) if return_confidence else best_answer

        return (None, best_confidence) if return_confidence else None

    @staticmethod
    def _clean_generated_answer(answer: str) -> str:
        """Trim leaked follow-up Q/A content from model output."""
        if not answer:
            return ""

        cleaned = answer.strip()
        raw_answer = cleaned

        # Capture faculty metadata before cleanup so we can present it cleanly later.
        code_match = re.search(r"Faculty\s*Code\s*:\s*([A-Za-z0-9_\-]+)", raw_answer, flags=re.IGNORECASE)
        profile_match = re.search(r"Profile\s*:\s*(https?://\S+)", raw_answer, flags=re.IGNORECASE)
        faculty_code = code_match.group(1).strip() if code_match else ""
        faculty_profile = profile_match.group(1).strip().rstrip(".,);") if profile_match else ""

        # Stop before common markers where the model starts another question.
        followup_patterns = [
            r"(?:(?<=\n)|(?<=[.!?]))\s*Q\d{1,4}\b",
            r"\n\s*Q\s*[:\-]",
            r"\n\s*(?:Question|Query)\s*\d*\s*[:\-]",
        ]
        cut_positions = []
        for pattern in followup_patterns:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if match:
                cut_positions.append(match.start())

        if cut_positions:
            cleaned = cleaned[: min(cut_positions)].strip()

        # Handle inline tails like "... ECE Q124" that may appear without newline.
        cleaned = re.sub(r"\s+Q\d{1,4}\b.*$", "", cleaned, flags=re.IGNORECASE).strip()

        # Normalize occasional corrupted institution spellings in generated text.
        cleaned = re.sub(r"\bNIT\s+Jamsh[a-zA-Z\-–—]*\b", "NIT Jamshedpur", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"NIT Jamshedpur\s*[—-]\s*", "NIT Jamshedpur ", cleaned)

        cleaned = re.sub(r"^\s*Answer\s*[:\-]\s*", "", cleaned, flags=re.IGNORECASE)

        # Remove metadata-style suffixes so chatbot responses stay user-friendly.
        cleaned = re.sub(r"\s*\(?Faculty\s*Code\s*:\s*[A-Za-z0-9_\-]+\)?\.?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*Image\s*:\s*.*?(?=(?:\s*Profile\s*:)|$)", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*Profile\s*:\s*https?://\S+\.?", "", cleaned, flags=re.IGNORECASE)
        # Only strip standalone image-file remnants that look like faculty code files (e.g., CS121.jpg).
        cleaned = re.sub(
            r"\s*[A-Za-z]{1,5}\d{2,4}\.(?:jpg|jpeg|png)\s*\((?:available|not_available)\)\.?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        # Fix common article grammar artifacts in generated faculty descriptions.
        cleaned = re.sub(r"\ba\s+(Assistant|Associate)\b", r"an \1", cleaned, flags=re.IGNORECASE)

        # Normalize whitespace/punctuation after metadata removal.
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\.{2,}", ".", cleaned)

        # For faculty profile answers, include key metadata in a readable form.
        looks_like_single_faculty_profile = bool(
            re.search(r"\b(?:dr|prof|professor|mr|mrs|ms)\b", cleaned, flags=re.IGNORECASE)
            and re.search(r"\bdepartment\s+of\b", cleaned, flags=re.IGNORECASE)
        )
        if looks_like_single_faculty_profile:
            if faculty_code and "faculty code" not in cleaned.lower():
                cleaned = f"{cleaned} Faculty Code: {faculty_code}."
            if faculty_profile and "http" not in cleaned.lower():
                cleaned = f"{cleaned} Profile: {faculty_profile}"

        return cleaned
    
    def answer_question(self, question: str, context: str = "") -> str:
        """
        Generate answer using fine-tuned Mistral.
        
        Args:
            question: User question
            context: Optional retrieved context from RAG
        
        Returns:
            Generated answer text
        """
        if not self.model_only:
            routed_answer = self._route_admission_requirements(question)
            if routed_answer:
                return routed_answer

            admission_process_answer = self._route_admission_process_queries(question)
            if admission_process_answer:
                return admission_process_answer

            fee_routed_answer = self._route_fee_queries(question)
            if fee_routed_answer:
                return fee_routed_answer

            exact_answer = self._lookup_exact_query_answer(question)
            if exact_answer:
                return exact_answer

            intent = self._detect_intent(question)

            routed_intent_answer = self._lookup_intent_answer(question, intent)
            if routed_intent_answer:
                return routed_intent_answer

            # High-confidence retrieval: choose best answer from top 6 and require >= 90% confidence.
            known_answer = self._lookup_known_answer(
                question,
                min_score=max(self.memory_medium_conf_threshold, self.memory_high_conf_threshold - 0.05),
                top_k=8,
                allow_generic=False,
            )
            if known_answer:
                return known_answer

            # For person-profile queries, avoid free-form generation when no confident match exists.
            person_candidate = self._extract_person_candidate(question)
            if person_candidate:
                # Relaxed fallback for person queries, but still confidence-gated to reduce hallucinations.
                soft_match = self._lookup_known_answer(
                    question,
                    min_score=max(0.68, self.memory_medium_conf_threshold),
                    top_k=14,
                    allow_generic=False,
                )
                if soft_match:
                    return soft_match
                return (
                    "I could not find an exact faculty match for this name in the curated dataset. "
                    "Please try the full name, for example: 'Who is Dr Dilip Kumar Shaw at NIT Jamshedpur?'"
                )

            # If a moderate-confidence known answer exists, prefer it over weak generation.
            medium_answer, medium_conf = self._lookup_known_answer(
                question,
                min_score=self.memory_medium_conf_threshold,
                top_k=16,
                allow_generic=False,
                return_confidence=True,
            )
            if medium_answer:
                self.last_match_confidence = medium_conf
                self.last_match_method = "hybrid-semantic-medium"
                return medium_answer

        instruction = (
            "Answer only the asked question in a concise paragraph. "
            "Do not include other numbered questions or extra Q/A pairs. "
            "For faculty questions where multiple professors share the same name, "
            "use the department mentioned in the question to disambiguate. "
            "If department is not provided and the name is ambiguous, ask a short clarifying question."
        )
        if context:
            prompt = (
                f"[INST] {instruction}\n\n"
                f"Context: {context}\n\n"
                f"Question: {question} [/INST]"
            )
        else:
            prompt = f"[INST] {instruction}\n\nQuestion: {question} [/INST]"

        self._ensure_model_loaded()
        
        # Tokenize and move to device
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate with controlled temperature
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=inputs["input_ids"].shape[-1] + Config.LOCAL_MODEL_MAX_LENGTH,
                do_sample=False,
                repetition_penalty=1.1,
                no_repeat_ngram_size=4,
                use_cache=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode only newly generated tokens to avoid prompt-echo artifacts.
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        answer = self._clean_generated_answer(answer)

        if self.device == "cuda":
            torch.cuda.empty_cache()

        # If not in model-only mode and the generated text is weak, use broader memory lookup fallback.
        if not self.model_only and (len(answer.split()) < 12 or self._is_generic_answer(answer)):
            fallback = self._lookup_known_answer(
                question,
                min_score=self.memory_medium_conf_threshold,
                top_k=18,
                allow_generic=False,
            )
            if fallback:
                return fallback

        # Confidence fallback: avoid returning low-information generations.
        if not self.model_only and (len(answer.split()) < 8 or self._is_generic_answer(answer)):
            return (
                "I am not confident enough to answer from trusted context. "
                "Please rephrase with specific program/faculty terms so I can provide a reliable answer."
            )
        
        return answer
    
    def answer(self, question: str, context: str = "") -> str:
        """Alias for answer_question for API compatibility."""
        return self.answer_question(question, context)


def test_local_bot():
    """Test the local QA bot with sample questions."""
    print("\n" + "="*70)
    print("🧪 TESTING LOCAL MISTRAL BOT")
    print("="*70 + "\n")
    
    qa_bot = LocalMistralQABot()
    
    test_questions = [
        "What are the admission requirements for NIT Jamshedpur?",
        "Tell me about the campus facilities.",
        "What is the placement percentage?"
    ]
    
    for q in test_questions:
        print(f"Q: {q}")
        answer = qa_bot.answer_question(q)
        print(f"A: {answer}\n")
    
    print("✅ Local bot test complete!")


if __name__ == "__main__":
    test_local_bot()
