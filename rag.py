# rag.py — Complete RAG backend with Intelligent Alert System + Auto Satisfaction Detection
from __future__ import annotations

import os
import re
import uuid
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from google.oauth2.service_account import Credentials
import gspread
from difflib import SequenceMatcher
from io import BytesIO

# Environment / Config
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "llama-3.1-8b-instant")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
GOOGLE_CREDS_FILE = os.getenv("GOOGLE_CREDS_FILE", "Credentials.json")
ALERT_EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM", "")
ALERT_EMAIL_PASSWORD = os.getenv("ALERT_EMAIL_PASSWORD", "")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))  # Lowered from 0.35
DUPLICATE_QUERY_THRESHOLD = 3
KNOWLEDGE_BASE_MIN_LENGTH = int(os.getenv("KNOWLEDGE_BASE_MIN_LENGTH", "50"))
SERVICE_ACCOUNT_FILE = "Credentials.json"
SCOPES = ["https://www.googleapis.com/auth/spreadsheets",
          "https://www.googleapis.com/auth/drive"]

# Groq Client Setup
_groq_client = None

def _init_groq():
    global _groq_client
    if GROQ_API_KEY:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=GROQ_API_KEY)
        except Exception:
            _groq_client = None

_init_groq()

def groq_chat_messages(messages: List[Dict[str, str]],
                        model: str = GROQ_CHAT_MODEL,
                        max_tokens: int = 512,
                        temperature: float = 0.6) -> str:
    """Chat with Groq LLM using message format"""
    if _groq_client is None:
        return "I apologize, but I'm having trouble processing your request right now. Please try again in a moment."
    try:
        resp = _groq_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content
    except Exception:
        return "I'm experiencing some technical difficulties. Please try asking your question again."

def groq_chat(prompt: str, max_tokens: int = 512, temperature: float = 0.6) -> str:
    """Simple chat with Groq LLM"""
    return groq_chat_messages([{"role": "user", "content": prompt}],
                               max_tokens=max_tokens,
                               temperature=temperature)

# LangChain Components
try:
    from langchain.tools import Tool
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False
    Tool = None

# ==================== IMPROVED SENTIMENT DETECTION ====================
def detect_sentiment(text: str) -> str:
    """
    IMPROVED Sentiment Detection with TextBlob and enhanced fallback
    Returns: Positive, Negative, or Neutral
    """
    if not text or not text.strip():
        return "Neutral"
    
    try:
        from textblob import TextBlob
        blob = TextBlob(text)
        pol = blob.sentiment.polarity
        if pol > 0.05:
            return "Positive"
        elif pol < -0.05:
            return "Negative"
        else:
            return "Neutral"
    except Exception:
        t = text.lower()
        positive_words = {
            "great": 2, "thanks": 1, "thank you": 2, "good": 1, "awesome": 2,
            "helpful": 2, "excellent": 2, "amazing": 2, "perfect": 2, "wonderful": 2,
            "love": 2, "appreciate": 2, "satisfied": 2, "happy": 2, "pleased": 2,
            "fantastic": 2, "brilliant": 2, "nice": 1, "best": 2, "super": 1,
            "glad": 1, "delighted": 2, "resolved": 1, "working": 1
        }
        negative_words = {
            "bad": 2, "angry": 2, "upset": 2, "terrible": 3, "not working": 3,
            "awful": 3, "worst": 3, "hate": 3, "disappointed": 2, "frustrated": 2,
            "poor": 2, "useless": 3, "horrible": 3, "disgusting": 3, "annoying": 2,
            "confused": 1, "problem": 2, "issue": 1, "broken": 3, "error": 2,
            "fail": 2, "wrong": 2, "slow": 1, "never": 1, "unhappy": 2
        }
        positive_score = sum(weight for word, weight in positive_words.items() if word in t)
        negative_score = sum(weight for word, weight in negative_words.items() if word in t)
        
        negation_pattern = r'\b(not|no|never|don\'t|doesn\'t|didn\'t|won\'t|can\'t)\s+(\w+)'
        negations = re.findall(negation_pattern, t)
        for neg_word, target_word in negations:
            if target_word in positive_words:
                positive_score -= positive_words[target_word]
                negative_score += 1
            elif target_word in negative_words:
                negative_score -= negative_words[target_word]
                positive_score += 1
        
        if positive_score > negative_score:
            return "Positive"
        elif negative_score > positive_score:
            return "Negative"
        else:
            return "Neutral"

# Tavily Integration
_tavily = None
_tavily_status = "❌ Disconnected"

def _init_tavily():
    global _tavily, _tavily_status
    if not TAVILY_API_KEY:
        _tavily_status = "⚠️ No Tavily key"
        return
    try:
        from tavily import TavilyClient
        _tavily = TavilyClient(api_key=TAVILY_API_KEY)
        _tavily_status = "✅ Connected"
    except Exception as e:
        _tavily = None
        _tavily_status = f"❌ Error: {e}"

_init_tavily()

def get_tavily_status() -> str:
    """Get Tavily connection status"""
    return _tavily_status

def web_search_query(query: str) -> str:
    """Search the web using Tavily"""
    if _tavily is None:
        return ""
    try:
        results = _tavily.search(query, max_results=3)
        snippets = []
        for r in results.get("results", []):
            snippets.append(r.get("content", "")[:200])
        return "\n\n".join(snippets)
    except Exception:
        return ""

# Embeddings / VectorStore
class _FallbackEmbeddings:
    """Minimal local embedding fallback"""
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]
    
    def embed_query(self, text: str) -> List[float]:
        import math
        h = abs(hash(text)) % (10**6)
        return [(h % 97) / 97.0, (h % 193) / 193.0, (h % 389) / 389.0,
                math.sin(h % 100), math.cos(h % 100)]

_embeddings = None
_FAISS = None

def _init_vector_libs():
    global _embeddings, _FAISS
    try:
        from sentence_transformers import SentenceTransformer
        from langchain_community.vectorstores import FAISS
        from langchain.schema.embeddings import Embeddings
        
        class LocalEmbeddings(Embeddings):
            def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
                self.model = SentenceTransformer(model_name)
            
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                return vecs.tolist()
            
            def embed_query(self, text: str) -> List[float]:
                vec = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
                return vec.tolist()
        
        _embeddings = LocalEmbeddings()
        _FAISS = FAISS
    except Exception:
        _embeddings = _FallbackEmbeddings()
        _FAISS = None

_init_vector_libs()

class VectorStoreManager:
    """Singleton manager for vector stores"""
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self.vectorstores: Dict[str, Any] = {}
        self._load_all()
        self._initialized = True
    
    def _load_all(self):
        paths = {
            "catalog": "hm_index",
            "policy": "policy_index",
            "technical": "technical_index",
            "billing": "billing_index",
        }
        for name, path in paths.items():
            self.vectorstores[name] = self._try_load(path)
    
    def _try_load(self, path: str):
        if _FAISS is None:
            return None
        try:
            return _FAISS.load_local(path, _embeddings, allow_dangerous_deserialization=True)
        except Exception:
            return None
    
    def get(self, name: str):
        return self.vectorstores.get(name)
    
    def reload(self, name: str):
        """Reload a specific vectorstore"""
        paths = {
            "catalog": "hm_index",
            "policy": "policy_index",
            "technical": "technical_index",
            "billing": "billing_index",
        }
        path = paths.get(name)
        if path:
            self.vectorstores[name] = self._try_load(path)

_vs = VectorStoreManager()

# Category & Classification
CATEGORY_SET = [
    "Product Info", "Availability", "Return/Refund", "Order & Shipping",
    "Feature Request", "Billing", "Technical", "Other"
]

CATEGORY_VECTORSTORE_MAP = {
    "Product Info": "catalog",
    "Availability": "catalog",
    "Feature Request": "catalog",
    "Return/Refund": "policy",
    "Order & Shipping": "policy",
    "Billing": "billing",
    "Technical": "technical",
    "Other": "catalog",
}

_ALIAS_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r'\b(return|refund|exchange|returns|refunded|warranty|guarantee)\b', re.I), "Return/Refund"),
    (re.compile(r'\b(ship|shipping|delivery|deliver|tracking|shipped|dispatch)\b', re.I), "Order & Shipping"),
    (re.compile(r'\b(availability|available|in stock|stock|restock)\b', re.I), "Availability"),
    (re.compile(r'\b(request|feature|suggest|recommend)\b', re.I), "Feature Request"),
    (re.compile(r'\b(bill|billing|invoice|payment|charge|transaction)\b', re.I), "Billing"),
    (re.compile(r'\b(error|bug|issue|problem|login|password|crash|timeout|server|database|404|500)\b', re.I), "Technical"),
]

# ==================== SATISFACTION DETECTION ====================
def is_satisfied_message(message: str) -> bool:
    """
    Detect if user is satisfied/done with conversation
    Returns True for thank you + goodbye patterns
    """
    m = (message or "").strip().lower()
    if not m:
        return False
    
    # Satisfaction patterns
    satisfaction_patterns = [
        r'^(ok|okay|alright),?\s*(thanks|thank you|thx|ty)',
        r'^(thanks|thank you|thx|ty)\s*(,)?\s*(bye|goodbye|see you)',
        r'^(that\'s|thats)\s*(all|everything|it|perfect|great)',
        r'^(perfect|great|awesome|excellent),?\s*(thanks|thank you)',
        r'^(got it|understood),?\s*(thanks|thank you)',
        r'^(thanks|thank you)\s*for\s*(your|the)\s*help',
        r'^(i\'m|im)\s*(good|all set|done|satisfied)',
        r'^(that|this)\s*helps?\s*(,)?\s*(thanks|thank you)',
        r'^(appreciate|appreciated)\s*(it|your help)',
        r'^no\s*(more|other|further)\s*questions?',
        r'^(all|i\'m|im)\s*done',
        r'^(goodbye|bye|see you)',
        r'(thanks|thank you).*(help|assistance|support)',
        r'(resolved|solved|fixed).*(thanks|thank you)',
        r'(problem|issue)\s*is\s*(resolved|solved|fixed)',
    ]
    
    for pattern in satisfaction_patterns:
        if re.search(pattern, m):
            return True
    
    return False

def is_dissatisfied_message(message: str) -> bool:
    """
    Detect if user is dissatisfied/frustrated
    Returns True for negative feedback patterns
    """
    m = (message or "").strip().lower()
    if not m:
        return False
    
    # Dissatisfaction patterns
    dissatisfaction_patterns = [
        r'(not|didn\'t|doesnt|doesn\'t)\s*(help|helpful|work|solve)',
        r'(still|not)\s*(working|solved|fixed|resolved)',
        r'(this|that)\s*(doesn\'t|doesnt|isn\'t|isnt)\s*(help|work)',
        r'(waste|wasting)\s*(of)?\s*time',
        r'(useless|pointless|unhelpful)',
        r'(frustrated|angry|upset|disappointed)',
        r'(terrible|awful|horrible|bad)\s*(service|support|experience)',
        r'need\s*(real|human|actual)\s*(person|agent|help)',
        r'(talk|speak)\s*to\s*(human|person|agent|someone)',
        r'escalate',
        r'not\s*satisfied',
        r'makes?\s*no\s*sense',
        r'doesn\'t\s*understand',
        r'same\s*(answer|response)',
    ]
    
    for pattern in dissatisfaction_patterns:
        if re.search(pattern, m):
            return True
    
    return False

# ==================== CASUAL CONVERSATION HANDLING ====================
def is_casual_message(message: str) -> bool:
    """Check if message is casual greeting/acknowledgment"""
    m = (message or "").strip().lower()
    if not m:
        return False
    
    basic_casual = [
        "hi", "hello", "hey", "ok", "okay", "k", "kk",
        "yes", "no", "sure", "yep", "nope", "got it", "understood",
        "alright", "cool", "fine", "right"
    ]
    
    if len(m.split()) <= 3 and any(m == word for word in basic_casual):
        return True
    
    casual_patterns = [
        r'^(good morning|good afternoon|good evening|good night)$',
        r'^how are you\??$',
        r'^(i\'m|im) (fine|good|ok|okay|well)$',
        r'^what can you (do|help with)\??$',
        r'^(can|could) you help( me)?\??$',
        r'^tell me about yourself$',
        r'^who are you\??$',
        r'^nice to (meet|talk to) you$',
        r'^(have a|good) (day|night|evening)$',
        r'^(perfect|great|nice|awesome)$',
        r'^sounds good$',
        r'^that works$',
        r'^no (worries|problem)$',
        r'^i see$',
        r'^makes sense$',
    ]
    
    for pattern in casual_patterns:
        if re.match(pattern, m):
            return True
    
    return False

def normalize_feedback_value(feedback: str) -> str:
    """Ensure feedback is normalized ONLY when writing to sheet"""
    if not feedback or str(feedback).strip() == "":
        return ""
    feedback_lower = str(feedback).lower().strip()
    if feedback_lower in ['helpful', 'positive', 'good', 'thumbs_up', '👍', 'satisfied']:
        return "helpful"
    elif feedback_lower in ['not helpful', 'negative', 'bad', 'thumbs_down', '👎', 'dissatisfied']:
        return "not helpful"
    else:
        return ""

def handle_casual_message(message: str) -> Dict[str, Any]:
    """Handle casual messages with appropriate responses"""
    m = (message or "").strip().lower()
    
    # Greetings
    if re.match(r'^(hi|hello|hey)', m):
        return {
            "response": "Hello! 👋 How can I help you today?",
            "category": "Greeting",
            "needs_classification": False
        }
    
    # Good morning/afternoon/evening
    if re.match(r'^good (morning|afternoon|evening|night)', m):
        time_greeting = re.search(r'good (morning|afternoon|evening|night)', m).group(0)
        return {
            "response": f"{time_greeting.title()}! ☀️ How can I assist you today?",
            "category": "Greeting",
            "needs_classification": False
        }
    
    # How are you
    if re.match(r'^how are you', m):
        return {
            "response": "I'm doing great, thank you for asking! 😊 I'm here to help you with any questions you have. What can I assist you with?",
            "category": "Greeting",
            "needs_classification": False
        }
    
    # What can you do / Can you help
    if re.match(r'^what can you', m) or re.match(r'^(can|could) you help', m):
        return {
            "response": "I'm here to help you with:\n\n• Product information and availability\n• Returns, refunds, and exchanges\n• Order tracking and shipping\n• Billing and payment questions\n• Technical support\n• Viewing your previous tickets\n\nWhat would you like to know more about?",
            "category": "Help",
            "needs_classification": False
        }
    
    # About yourself
    if "about yourself" in m or "who are you" in m:
        return {
            "response": "I'm your AI support assistant! 🤖 I'm here to help answer your questions quickly and accurately. I can search through product catalogs, policies, and your ticket history to provide you with the best support possible. How can I help you today?",
            "category": "About",
            "needs_classification": False
        }
    
    # Acknowledgments
    if re.match(r'^(i\'m|im) (fine|good|ok|okay|well)', m) or re.match(r'^(got it|understood)', m):
        return {
            "response": "Great! Is there anything else I can help you with? 😊",
            "category": "Acknowledgment",
            "needs_classification": False
        }
    
    # Perfect/Great/Nice
    if re.match(r'^(perfect|great|nice|cool|awesome|sounds good|that works)$', m):
        return {
            "response": "Glad I could help! Is there anything else you'd like to know? 😊",
            "category": "Acknowledgment",
            "needs_classification": False
        }
    
    # Default casual response
    return {
        "response": "Got it! What can I help you with? 😊",
        "category": "Casual",
        "needs_classification": False
    }

def classify_ticket(query: str) -> str:
    """Classify ticket into category"""
    q = (query or "")
    for pat, cat in _ALIAS_PATTERNS:
        if pat.search(q):
            return cat
    if any(k in q.lower() for k in ["refund", "return"]):
        return "Return/Refund"
    return "Other"

# Duplicate Query Detection
def queries_are_similar(query1: str, query2: str, threshold: float = 0.8) -> bool:
    """Check if two queries are similar using sequence matching"""
    q1 = query1.lower().strip()
    q2 = query2.lower().strip()
    ratio = SequenceMatcher(None, q1, q2).ratio()
    return ratio >= threshold

# Google Sheets Integration
_sheet_connections: Dict[str, Any] = {}
_sheet_lock = threading.Lock()

def connect_google_sheet(sheet_name: str, worksheet_name: str = None):
    """Connect to Google Sheet with caching"""
    cache_key = f"{sheet_name}:{worksheet_name}" if worksheet_name else sheet_name
    
    with _sheet_lock:
        if cache_key in _sheet_connections:
            return _sheet_connections[cache_key]
        
        try:
            creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
            client = gspread.authorize(creds)
            spreadsheet = client.open(sheet_name)
            
            if worksheet_name:
                try:
                    sheet = spreadsheet.worksheet(worksheet_name)
                except gspread.exceptions.WorksheetNotFound:
                    sheet = spreadsheet.add_worksheet(title=worksheet_name, rows=1000, cols=10)
            else:
                sheet = spreadsheet.sheet1
            
            _sheet_connections[cache_key] = sheet
            return sheet
        except Exception as e:
            print(f"Error connecting to Google Sheet {sheet_name}: {e}")
            return None

def find_ticket_row(sheet, ticket_id: str) -> Optional[int]:
    """Find row number for a ticket_id"""
    if sheet is None:
        return None
    try:
        records = sheet.get_all_records()
        for idx, rec in enumerate(records, start=2):
            if str(rec.get("ticket_id", "")).strip() == str(ticket_id).strip():
                return idx
        return None
    except Exception:
        return None

def update_ticket_cells(sheet, ticket_id: str, updates: Dict[str, Any]) -> bool:
    """Update specific cells in a ticket row"""
    if sheet is None:
        return False
    try:
        row_num = find_ticket_row(sheet, ticket_id)
        if row_num is None:
            return False
        
        headers = sheet.row_values(1)
        for col_name, value in updates.items():
            if col_name in headers:
                col_idx = headers.index(col_name) + 1
                sheet.update_cell(row_num, col_idx, value)
        return True
    except Exception as e:
        print(f"Error updating ticket cells: {e}")
        return False

def append_ticket_row(
    sheet,
    ticket_id: str,
    ticket_by: str,
    ticket_category: str,
    ticket_content: str,
    ticket_status: str,
    suggested_article: str,
    feedback: str,
    sentiment: str,
    ticket_timestamp: Optional[str] = None,
):
    """Append new ticket row"""
    try:
        existing_row = find_ticket_row(sheet, ticket_id)
        if existing_row is not None:
            print(f"⚠️ Ticket {ticket_id} already exists at row {existing_row}")
            return False
        
        normalized_feedback = normalize_feedback_value(feedback)
        
        if ticket_timestamp is None:
            ticket_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if not sentiment or sentiment.strip() == "":
            sentiment = "Neutral"
        
        row = [
            ticket_id,
            ticket_by,
            ticket_category,
            ticket_content,
            ticket_status,
            ticket_timestamp,
            suggested_article,
            normalized_feedback,
            sentiment,
        ]
        
        sheet.append_row(row, value_input_option='USER_ENTERED')
        print(f"✅ New ticket row appended: {ticket_id} with sentiment: {sentiment}")
        return True
    except Exception as e:
        print(f"❌ Failed to append ticket row: {e}")
        return False

def query_tickets_from_sheet(sheet, ticket_id: Optional[str] = None,
                            user_email: Optional[str] = None,
                            category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Query tickets from sheet"""
    try:
        records = sheet.get_all_records()
        results = []
        for rec in records:
            match = True
            if ticket_id and str(rec.get("ticket_id", "")).strip() != str(ticket_id).strip():
                match = False
            if user_email and str(rec.get("ticket_by", "")).strip().lower() != str(user_email).strip().lower():
                match = False
            if category and str(rec.get("ticket_category", "")).strip() != str(category).strip():
                match = False
            if match:
                results.append(rec)
        return results
    except Exception as e:
        print(f"Error querying tickets: {e}")
        return []

def update_ticket_status(sheet, ticket_id: str, new_status: str) -> bool:
    """Update ticket status"""
    return update_ticket_cells(sheet, ticket_id, {"ticket_status": new_status})

# Article Functions
def generate_smart_article_title(context: str, query: str) -> str:
    """Generate smart article title using LLM"""
    snippet = (context or "").split()
    base = " ".join(snippet[:6]) if snippet else "Support Article"
    prompt = f"Create a short article title (<=6 words) for: {query}\nContext: {context[:200]}"
    title = groq_chat(prompt, max_tokens=24, temperature=0.3)
    title = (title or "").strip().replace('"', "").replace("'", "")
    return title[:60] if title else base

def get_article_recommendations_names_only(ticket_content: str, ticket_category: str, k: int = 3) -> List[str]:
    """Get article recommendation names only"""
    vs_name = CATEGORY_VECTORSTORE_MAP.get(ticket_category, "catalog")
    vs = _vs.get(vs_name) or _vs.get("catalog")
    if vs is None:
        return []
    try:
        pairs = vs.similarity_search_with_score(ticket_content, k=k)
        docs = [d for d, s in pairs]
        names: List[str] = []
        for doc in docs[:k]:
            content = getattr(doc, "page_content", "")
            names.append(generate_smart_article_title(content, ticket_content))
        return names
    except Exception:
        return []

# Coverage Functions
def get_all_vectorstore_coverage() -> List[Dict[str, Any]]:
    """Get coverage info for all vectorstores"""
    coverage = []
    for name in ["catalog", "policy", "technical", "billing"]:
        vs = _vs.get(name)
        doc_count = 0
        available = False
        if vs is not None:
            try:
                doc_count = len(vs.docstore._dict)
                available = True
            except Exception:
                pass
        coverage.append({
            "name": name,
            "doc_count": doc_count,
            "available": available
        })
    return coverage

def get_category_coverage_report() -> Dict[str, Any]:
    """Get detailed coverage report"""
    return {
        "vectorstores": get_all_vectorstore_coverage(),
        "timestamp": datetime.now().isoformat()
    }

# Notification System
class NotificationSystem:
    """System for managing notifications and alerts"""
    def __init__(self):
        self.active_notifications: List[Dict[str, Any]] = []
        self.notification_history: List[Dict[str, Any]] = []
    
    def send_low_coverage_notification(self, category: str, coverage_percent: float, user_callback=None):
        """Send low coverage notification"""
        note = {
            "id": str(uuid.uuid4())[:8],
            "type": "low_coverage",
            "category": category,
            "coverage_percent": float(coverage_percent),
            "message": f"Low article coverage for {category} ({coverage_percent:.1f}%)",
            "timestamp": datetime.now().isoformat(),
            "priority": "high" if coverage_percent < 20 else "medium",
        }
        self.active_notifications.append(note)
        self.notification_history.append(note)
        if callable(user_callback):
            try:
                user_callback(note["message"])
            except Exception:
                pass
        return note
    
    def get_active_notifications(self) -> List[Dict[str, Any]]:
        """Get all active notifications"""
        return list(self.active_notifications)
    
    def dismiss_notification(self, notification_id: str) -> None:
        """Dismiss a notification"""
        self.active_notifications = [n for n in self.active_notifications if n["id"] != notification_id]
    
    def clear_all_notifications(self) -> None:
        """Clear all active notifications"""
        self.active_notifications = []

notification_system = NotificationSystem()

# ==================== PDF GENERATION FOR ALERTS ====================
def generate_alert_pdf(alert_type: str, context: Dict[str, Any]) -> BytesIO:
    """Generate PDF report for email alert"""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import inch
    except ImportError:
        print("⚠️ ReportLab not installed. Install with: pip install reportlab")
        return None
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    # Title style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a73e8'),
        spaceAfter=30,
    )
    
    # Add title
    if alert_type == "low_confidence":
        title = "⚠️ Low Confidence Response Alert Report"
    elif alert_type == "duplicate_query_global":
        title = "🌐 Global Frequent Query Alert Report"
    elif alert_type == "user_dissatisfied":
        title = "😞 User Dissatisfaction Alert - Escalated to Human"
    else:
        title = "📋 Support Alert Report"
    
    story.append(Paragraph(title, title_style))
    story.append(Spacer(1, 0.3*inch))
    
    # Add timestamp
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 0.2*inch))
    
    # Alert-specific content
    if alert_type == "duplicate_query_global":
        query = context.get("query", "N/A")
        count = context.get("count", 0)
        affected_users = context.get("affected_users", 0)
        users_list = context.get("users_list", [])
        current_user = context.get("current_user", "N/A")
        
        story.append(Paragraph("Alert Type: Global Duplicate Query Detected", styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"Query: {query}", styles['Normal']))
        story.append(Paragraph(f"Total Occurrences: {count} times", styles['Normal']))
        story.append(Paragraph(f"Affected Users: {affected_users} users", styles['Normal']))
        story.append(Paragraph(f"Alert Triggered By: {current_user}", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Reason for Alert:", styles['Heading3']))
        story.append(Paragraph(
            f"This query has been asked {count} times by {affected_users} different users "
            "(including the current user), indicating a system-wide issue or knowledge gap "
            "that requires immediate attention.",
            styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Affected Users:", styles['Heading3']))
        if users_list:
            for idx, user in enumerate(users_list[:10], 1):
                story.append(Paragraph(f"{idx}. {user}", styles['Normal']))
            if len(users_list) > 10:
                story.append(Paragraph(f"...and {len(users_list) - 10} more users", styles['Normal']))
        else:
            story.append(Paragraph("No user data available", styles['Normal']))
        
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Recommended Actions:", styles['Heading3']))
        actions = [
            "Investigate if there's a system-wide issue affecting multiple users",
            "Update knowledge base with comprehensive answer to this query",
            "Add this query to FAQ section for easier access",
            "Consider creating a dedicated support article or tutorial",
            "Monitor for related queries that might indicate the same underlying issue",
            "Review current documentation for gaps in this topic area",
            "Prioritize this user's support request for personalized assistance"
        ]
        for action in actions:
            story.append(Paragraph(f"• {action}", styles['Normal']))
    
    elif alert_type == "low_confidence":
        query = context.get("query", "N/A")
        confidence = context.get("confidence", 0.0) * 100
        category = context.get("category", "N/A")
        story.append(Paragraph("Alert Type: Low Confidence Response", styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"Query: {query}", styles['Normal']))
        story.append(Paragraph(f"Category: {category}", styles['Normal']))
        story.append(Paragraph(f"Confidence Level: {confidence:.1f}%", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Reason for Alert:", styles['Heading3']))
        story.append(Paragraph(
            f"The system's confidence in the provided answer was only {confidence:.1f}%, "
            "which is below our quality threshold.",
            styles['Normal']
        ))
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Recommended Actions:", styles['Heading3']))
        actions = [
            "Review knowledge base articles for this category",
            "Add more comprehensive documentation for similar queries",
            "Consider manual review of this ticket by support team",
            "Update vectorstore with better training data"
        ]
        for action in actions:
            story.append(Paragraph(f"• {action}", styles['Normal']))
    
    elif alert_type == "user_dissatisfied":
        query = context.get("query", "N/A")
        conversation = context.get("conversation", "N/A")
        ticket_id = context.get("ticket_id", "N/A")
        user_message = context.get("user_message", "N/A")
        
        story.append(Paragraph("Alert Type: User Dissatisfaction Detected - Escalated to Human", styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"Ticket ID: {ticket_id}", styles['Normal']))
        story.append(Paragraph(f"Original Query: {query}", styles['Normal']))
        story.append(Paragraph(f"User's Dissatisfaction Message: {user_message}", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Full Conversation:", styles['Heading3']))
        conv_text = conversation[:1000] + "..." if len(conversation) > 1000 else conversation
        story.append(Paragraph(conv_text.replace('\n', '<br/>'), styles['Normal']))
        
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Recommended Actions:", styles['Heading3']))
        actions = [
            "Immediately contact the user for personalized assistance",
            "Review the conversation to understand the root cause",
            "Provide direct human support to resolve the issue",
            "Follow up with the user after resolution",
            "Update knowledge base if applicable"
        ]
        for action in actions:
            story.append(Paragraph(f"• {action}", styles['Normal']))
    
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def send_email_alert(to_emails: str, subject: str, body: str, pdf_data=None) -> bool:
    """Send email alert with optional PDF attachment"""
    print(f"\n{'='*70}")
    print(f"📧 EMAIL ALERT FUNCTION CALLED")
    print(f"{'='*70}")
    
    if not ALERT_EMAIL_FROM or not ALERT_EMAIL_PASSWORD:
        print("❌ Email credentials not configured in .env")
        print(f"   ALERT_EMAIL_FROM: {ALERT_EMAIL_FROM or 'MISSING'}")
        print(f"   ALERT_EMAIL_PASSWORD: {'SET' if ALERT_EMAIL_PASSWORD else 'MISSING'}")
        return False
    
    try:
        print(f"To: {to_emails}")
        print(f"From: {ALERT_EMAIL_FROM}")
        print(f"Subject: {subject}")
        print(f"Body length: {len(body)} chars")
        print(f"PDF attached: {'Yes' if pdf_data else 'No'}")
        print(f"SMTP Server: {SMTP_SERVER}:{SMTP_PORT}")
        print(f"{'-'*70}")
        
        msg = MIMEMultipart()
        msg['From'] = ALERT_EMAIL_FROM
        msg['To'] = to_emails
        msg['Subject'] = subject
        msg['Date'] = datetime.now().strftime("%a, %d %b %Y %H:%M:%S %z")
        
        msg.attach(MIMEText(body, 'plain', 'utf-8'))
        print("✅ Message body attached")
        
        if pdf_data:
            try:
                pdf_content = pdf_data.read() if hasattr(pdf_data, 'read') else pdf_data
                pdf_attachment = MIMEApplication(pdf_content, _subtype='pdf')
                pdf_attachment.add_header(
                    'Content-Disposition',
                    'attachment',
                    filename=f'alert_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
                )
                msg.attach(pdf_attachment)
                print("✅ PDF attachment added")
            except Exception as e:
                print(f"⚠️ PDF attachment failed: {e}")
        
        print(f"\n📌 Connecting to {SMTP_SERVER}:{SMTP_PORT}...")
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=30)
        print("✅ Connected")
        server.set_debuglevel(0)
        server.ehlo()
        print("✅ EHLO completed")
        server.starttls()
        print("✅ TLS started")
        server.ehlo()
        print("✅ EHLO after TLS")
        
        print(f"🔐 Logging in as {ALERT_EMAIL_FROM}...")
        server.login(ALERT_EMAIL_FROM, ALERT_EMAIL_PASSWORD)
        print("✅ Login successful")
        
        print(f"📤 Sending message to {to_emails}...")
        server.send_message(msg)
        print("✅ Message sent")
        
        server.quit()
        print("✅ Connection closed")
        
        print(f"\n{'='*70}")
        print(f"✅ EMAIL SENT SUCCESSFULLY TO {to_emails}")
        print(f"{'='*70}\n")
        
        return True
        
    except smtplib.SMTPAuthenticationError as e:
        print(f"\n❌ SMTP AUTHENTICATION ERROR")
        print(f"Error: {e}")
        print(f"Check:")
        print(f"   1. ALERT_EMAIL_FROM = {ALERT_EMAIL_FROM}")
        print(f"   2. ALERT_EMAIL_PASSWORD is correct App Password")
        print(f"   3. Gmail 'Less secure apps' or App Password enabled")
        return False
    except smtplib.SMTPException as e:
        print(f"\n❌ SMTP ERROR: {e}")
        return False
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

def send_intelligent_alert(user_email: str, alert_type: str, context: Dict[str, Any]) -> bool:
    """Send intelligent alert with PDF report"""
    print(f"\n{'='*70}")
    print(f"🚨 INTELLIGENT ALERT TRIGGERED")
    print(f"{'='*70}")
    print(f"Alert Type: {alert_type}")
    print(f"User Email: {user_email}")
    print(f"Context: {context}")
    print(f"{'='*70}\n")
    
    if not user_email or "@" not in user_email:
        print(f"❌ Invalid email address: {user_email}")
        return False
    
    if alert_type == "duplicate_query_global":
        query = context.get("query", "your question")
        count = context.get("count", 3)
        affected_users = context.get("affected_users", 0)
        subject = f"🌐 Frequently Asked Query Alert - Smart Support"
        body = f"""Hello,

Your recent query has been asked multiple times by different users:

Query: "{query}"
Total Occurrences: {count} times
Affected Users: {affected_users} users

This indicates a common issue. We've attached a detailed report.

Best regards,
Smart Support Team"""
    
    elif alert_type == "low_confidence":
        query = context.get("query", "your question")
        confidence = context.get("confidence", 0.0) * 100
        subject = "⚠️ Low Confidence Response Alert"
        body = f"""Hello,

Our system had difficulty providing a high-quality answer to: "{query}"

Confidence Level: {confidence:.1f}%

Please see the attached PDF report for details.

Best regards,
Smart Support Team"""
    
    elif alert_type == "user_dissatisfied":
        query = context.get("query", "your question")
        ticket_id = context.get("ticket_id", "Unknown")
        subject = "😞 We're Sorry - Your Ticket Has Been Escalated to Human Support"
        body = f"""Hello,

We detected that you're not satisfied with our automated responses.

Ticket #{ticket_id} has been escalated to our human support team for personalized assistance.

A support agent will review your conversation and reach out to you shortly with better help.

We apologize for any inconvenience and appreciate your patience.

Best regards,
Smart Support Team"""
    
    else:
        print(f"❌ Unknown alert type: {alert_type}")
        return False
    
    pdf_buffer = None
    try:
        print("📄 Generating PDF report...")
        pdf_buffer = generate_alert_pdf(alert_type, context)
        if pdf_buffer:
            print("✅ PDF generated successfully")
        else:
            print("⚠️ PDF generation returned None, continuing without PDF")
    except Exception as e:
        print(f"⚠️ PDF generation failed: {e}")
        print("   Continuing without PDF attachment...")
    
    print(f"\n📧 Calling send_email_alert...")
    result = send_email_alert(
        to_emails=user_email,
        subject=subject,
        body=body,
        pdf_data=pdf_buffer
    )
    
    return result

def update_ticket_feedback(ticket_id: str, feedback: str, conversation: str = "") -> bool:
    """Update ticket feedback and trigger alerts for 'not helpful'"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            return False
        
        normalized_feedback = normalize_feedback_value(feedback)
        if not normalized_feedback:
            return False
        
        row_num = find_ticket_row(sheet, ticket_id)
        if not row_num:
            return False
        
        headers = sheet.row_values(1)
        row_data = sheet.row_values(row_num)
        ticket_data = dict(zip(headers, row_data))
        
        user_email = ticket_data.get("ticket_by", "")
        ticket_content = ticket_data.get("ticket_content", "")
        
        update_ticket_cells(sheet, ticket_id, {"Feedback": normalized_feedback})
        
        if normalized_feedback == "not helpful" and user_email:
            print(f"🚨 Triggering 'not helpful' alert for ticket {ticket_id}")
            send_intelligent_alert(
                user_email=user_email,
                alert_type="user_dissatisfied",
                context={
                    "query": ticket_content,
                    "conversation": conversation,
                    "ticket_id": ticket_id,
                    "user_message": "User marked response as not helpful"
                }
            )
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to update feedback: {e}")
        return False

# Tool Functions
def knowledge_base_search(query: str, category: str = "Other") -> Tuple[str, float]:
    """Search the knowledge base with IMPROVED confidence calculation"""
    vs_name = CATEGORY_VECTORSTORE_MAP.get(category, "catalog")
    vs = _vs.get(vs_name)
    
    if vs is None:
        print(f"⚠️ No vectorstore found for category '{category}', using default")
        vs = _vs.get("catalog")
    
    if vs is None:
        print(f"❌ No vectorstore available at all")
        return ("", 0.0)
    
    try:
        results = vs.similarity_search_with_score(query, k=3)
        if not results:
            print(f"⚠️ No results found for query: '{query[:50]}'")
            return ("", 0.0)
        
        snippets = []
        scores = []
        for doc, score in results:
            content = getattr(doc, "page_content", "")
            if content:
                snippets.append(content[:400])
                scores.append(score)
        
        if not snippets:
            return ("", 0.0)
        
        best_distance = scores[0]
        
        # IMPROVED CONFIDENCE CALCULATION - More lenient thresholds
        # IMPROVED CONFIDENCE CALCULATION - Balanced for realistic values
        if best_distance <= 0.3:
            confidence = 0.97 - (best_distance * 0.4)
        elif best_distance <= 0.6:
            confidence = 0.90 - ((best_distance - 0.3) * 0.5)
        elif best_distance <= 0.9:
            confidence = 0.75 - ((best_distance - 0.6) * 0.4)
        elif best_distance <= 1.2:
            confidence = 0.60 - ((best_distance - 0.9) * 0.3)
        elif best_distance <= 1.5:
            confidence = 0.45 - ((best_distance - 1.2) * 0.2)
        else:
            confidence = max(0.35 - ((best_distance - 1.5) * 0.1), 0.2)

        confidence = max(0.0, min(1.0, confidence))

        combined_content = "\n\n".join(snippets)
        
        print(f"📊 KB Search Results:")
        print(f"   Query: '{query[:60]}...'")
        print(f"   Category: {category} → Vectorstore: {vs_name}")
        print(f"   Best Distance: {best_distance:.4f}")
        print(f"   Calculated Confidence: {confidence:.2%}")
        print(f"   Content Length: {len(combined_content)} chars")
        
        return (combined_content, confidence)
        
    except Exception as e:
        print(f"❌ Error in knowledge_base_search: {e}")
        import traceback
        traceback.print_exc()
        return ("", 0.0)

def is_ticket_query(query: str) -> bool:
    """Enhanced detection for ticket-related queries"""
    query_lower = query.lower().strip()
    
    ticket_keywords = [
        "ticket", "tickets", "previous", "history", "asked before",
        "my question", "my questions", "past", "earlier",
        "before", "submitted", "already asked", "show me",
        "list", "previous conversation", "my conversation",
        "what did i ask", "what have i asked", "my issues",
        "my requests", "my queries"
    ]
    
    for keyword in ticket_keywords:
        if keyword in query_lower:
            return True
    
    ticket_patterns = [
        r"(show|display|list|get|find|search|view)\s+(my|all)?\s*(ticket|question|issue|request|conversation)",
        r"what\s+(ticket|question|issue|request)s?\s+(did i|have i|i've)",
        r"(my|all)\s+(ticket|question|issue|request|conversation)s?",
        r"ticket\s+(history|status|information|details|info)",
        r"(previous|past|earlier)\s+(ticket|question|issue|conversation)s?",
    ]
    
    for pattern in ticket_patterns:
        if re.search(pattern, query_lower):
            return True
    
    return False

def ticket_search(query: str, user_email: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Enhanced ticket search with better response formatting"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            return ("I couldn't access the ticket system right now. Please try again later.", [])
        
        ticket_id_match = re.search(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})', query, re.I)
        specific_ticket_id = ticket_id_match.group(1) if ticket_id_match else None
        
        if specific_ticket_id:
            tickets = query_tickets_from_sheet(sheet, ticket_id=specific_ticket_id)
            if not tickets:
                return (f"I couldn't find ticket {specific_ticket_id}. Please check the ticket ID and try again.", [])
            
            ticket = tickets[0]
            tid = ticket.get("ticket_id", "Unknown")
            status = ticket.get("ticket_status", "Unknown")
            category = ticket.get("ticket_category", "General")
            content = ticket.get("ticket_content", "No content available")
            timestamp = ticket.get("Ticket Timestamp", "Unknown")
            feedback = ticket.get("Feedback", "No feedback yet")
            sentiment = ticket.get("Sentiment", "Unknown")
            suggested = ticket.get("Suggested Article", "None")
            
            response = f"""**Ticket Details for {tid}:**

**Status:** {status}
**Category:** {category}
**Created:** {timestamp}
**Sentiment:** {sentiment}
**Feedback:** {feedback}

**Content:** {content}

**Suggested Articles:** {suggested if suggested else "None"}

Is there anything specific you'd like to know about this ticket?"""
            
            return (response, [ticket])
        
        if not user_email:
            return ("Please provide your email to view your tickets.", [])
        
        tickets = query_tickets_from_sheet(sheet, user_email=user_email)
        
        if not tickets:
            return ("I couldn't find any tickets for your account. This might be your first time chatting with us!", [])
        
        tickets_sorted = sorted(
            tickets,
            key=lambda x: x.get("Ticket Timestamp", ""),
            reverse=True
        )
        
        ticket_summaries = []
        for i, ticket in enumerate(tickets_sorted[:5], 1):
            tid = ticket.get("ticket_id", "Unknown")[:13]
            status = ticket.get("ticket_status", "Unknown")
            category = ticket.get("ticket_category", "General")
            content_preview = ticket.get("ticket_content", "")[:50]
            timestamp = ticket.get("Ticket Timestamp", "Unknown")
            
            ticket_summaries.append(
                f"{i}. **[{tid}...]** ({status}) - {category}\n"
                f"   _{content_preview}..._\n"
                f"   Created: {timestamp}"
            )
        
        total_count = len(tickets)
        response = f"**Your Recent Tickets** ({total_count} total):\n\n" + "\n\n".join(ticket_summaries)
        
        if total_count > 5:
            response += f"\n\n_Showing 5 most recent tickets out of {total_count} total._"
        
        response += "\n\n💡 **Tip:** Ask me about a specific ticket by mentioning its ID!"
        
        return (response, tickets_sorted[:5])
        
    except Exception as e:
        print(f"Error in ticket_search: {e}")
        return ("I encountered an error while searching for your tickets. Please try again later.", [])

def create_ticket_with_sentiment(
    user_id: str,
    ticket_id: str,
    category: str,
    query: str,
    response: str,
    status: str = "Open"
) -> bool:
    """Create ticket with PROPERLY CALCULATED sentiment"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            print("❌ Cannot connect to Google Sheet")
            return False
        
        sentiment = detect_sentiment(response) if response else detect_sentiment(query)
        print(f"📊 Sentiment detected: {sentiment} for query: '{query[:50]}...'")
        
        if not sentiment or sentiment.strip() == "":
            sentiment = "Neutral"
            print("⚠️ Empty sentiment detected, defaulting to Neutral")
        
        articles = get_article_recommendations_names_only(query, category, k=3)
        suggested_article = ", ".join(articles) if articles else "None"
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        success = append_ticket_row(
            sheet=sheet,
            ticket_id=ticket_id,
            ticket_by=user_id,
            ticket_category=category,
            ticket_content=query,
            ticket_status=status,
            suggested_article=suggested_article,
            sentiment=sentiment,
            feedback="",
            ticket_timestamp=timestamp
        )
        
        if success:
            print(f"✅ Ticket created: {ticket_id} with sentiment: {sentiment}")
        else:
            print(f"❌ Failed to create ticket: {ticket_id}")
        
        return success
        
    except Exception as e:
        print(f"❌ Error creating ticket: {e}")
        return False

# ==================== ADVANCED CHATBOT WITH AUTO SATISFACTION DETECTION ====================
class AdvancedChatbot:
    """Advanced chatbot with automatic satisfaction detection and escalation"""
    
    def __init__(self):
        self.conversations: Dict[str, List[Dict[str, Any]]] = {}
        self.user_tickets: Dict[str, List[str]] = {}
        self.user_query_history: Dict[str, List[str]] = {}
        self.global_query_tracker: Dict[str, List[str]] = {}
        self.lock = threading.Lock()
    
    def start_user_session(self, user_id: str, ticket_id: str):
        """Start a new user session"""
        with self.lock:
            if user_id not in self.conversations:
                self.conversations[user_id] = []
            if user_id not in self.user_tickets:
                self.user_tickets[user_id] = []
            if user_id not in self.user_query_history:
                self.user_query_history[user_id] = []
            
            self.user_tickets[user_id].append(ticket_id)
            print(f"✅ Session started for {user_id} with ticket {ticket_id}")
    
    def end_user_session(self, user_id: str):
        """End user session"""
        with self.lock:
            if user_id in self.conversations:
                del self.conversations[user_id]
            if user_id in self.user_query_history:
                del self.user_query_history[user_id]
            print(f"✅ Session ended for {user_id}")
    
    def get_full_conversation(self, user_id: str) -> str:
        """Get full conversation as text"""
        with self.lock:
            conv = self.conversations.get(user_id, [])
            lines = []
            for msg in conv:
                role = "User" if msg["role"] == "user" else "AI"
                content = msg["content"]
                lines.append(f"{role}: {content}")
            return "\n\n".join(lines)
    
    def check_duplicate_query(self, user_id: str, query: str) -> Tuple[bool, int]:
        """Check if query is duplicate for this user - NO LONGER SENDS ALERTS"""
        with self.lock:
            user_queries = self.user_query_history.get(user_id, [])
            
            duplicate_count = 0
            for prev_query in user_queries:
                if queries_are_similar(query, prev_query):
                    duplicate_count += 1
            
            self.user_query_history[user_id].append(query)
            
            return (duplicate_count >= DUPLICATE_QUERY_THRESHOLD - 1, duplicate_count + 1)
    
    def check_global_duplicate_query(self, query: str, current_user: str) -> Tuple[bool, int, int, List[str]]:
        """Check if query is asked by multiple users globally"""
        with self.lock:
            similar_users = []
            total_count = 0
            
            for user_id, queries in self.user_query_history.items():
                for prev_query in queries:
                    if queries_are_similar(query, prev_query):
                        total_count += 1
                        if user_id not in similar_users:
                            similar_users.append(user_id)
            
            is_global_duplicate = (len(similar_users) >= 3) or (total_count >= 5)
            
            return (is_global_duplicate, total_count, len(similar_users), similar_users)
    
    def mark_ticket_resolved(self, ticket_id: str, user_id: str):
        """Mark ticket as resolved"""
        try:
            sheet = connect_google_sheet("Ticket")
            if sheet:
                update_ticket_status(sheet, ticket_id, "Resolved")
                print(f"✅ Ticket {ticket_id} marked as Resolved")
        except Exception as e:
            print(f"❌ Failed to mark ticket as resolved: {e}")
    
    def process_message(self, user_id: str, message: str, stream_callback=None) -> Dict[str, Any]:
        """
        Process user message with automatic satisfaction/dissatisfaction detection
        Sends alerts automatically in rag
        """
        print(f"\n{'='*80}")
        print(f"🤖 ADVANCED CHATBOT - PROCESSING MESSAGE")
        print(f"{'='*80}")
        print(f"User: {user_id}")
        print(f"Message: {message}")
        print(f"{'='*80}\n")

        # Check for satisfaction
        if is_satisfied_message(message):
            print("✅ User is SATISFIED - marking ticket as Resolved")
            response = "Thank you! I'm glad I could help you. If you have any more questions in the future, feel free to reach out! 😊"

            # Mark ticket as resolved
            ticket_id = self.user_tickets.get(user_id, [None])[-1]
            if ticket_id:
                self.mark_ticket_resolved(ticket_id, user_id)

            return {
                "response": response,
                "category": "Satisfaction",
                "confidence": 1.0,
                "status": "Resolved",
                "ticket_id": ticket_id,
                "is_casual": True,
                "is_satisfied": True,
                "article_recommendations": []
            }

        # Check for dissatisfaction - ESCALATE TO HUMAN
        if is_dissatisfied_message(message):
            print("😞 User is DISSATISFIED - escalating to human support")

            ticket_id = self.user_tickets.get(user_id, [None])[-1]
            full_conversation = self.get_full_conversation(user_id)

            # Send escalation alert email
            print(f"\n🚨 SENDING ESCALATION ALERT EMAIL")
            send_intelligent_alert(
                user_email=user_id,
                alert_type="user_dissatisfied",
                context={
                    "query": message,
                    "conversation": full_conversation,
                    "ticket_id": ticket_id,
                    "user_message": message
                }
            )

            # Update ticket status to Escalated
            try:
                sheet = connect_google_sheet("Ticket")
                if sheet:
                    update_ticket_status(sheet, ticket_id, "Escalated to Human")
                    print(f"✅ Ticket {ticket_id} status updated to 'Escalated to Human'")
            except Exception as e:
                print(f"❌ Failed to update ticket status: {e}")

            response = """I understand that our automated responses haven't fully addressed your needs, and I apologize for that. 

I've escalated your ticket to our human support team, who will provide personalized assistance. A support agent will review your conversation and reach out to you shortly.

Thank you for your patience! 🙏"""

            return {
                "response": response,
                "category": "Escalation",
                "confidence": 1.0,
                "status": "Escalated to Human",
                "ticket_id": ticket_id,
                "is_casual": False,
                "is_dissatisfied": True,
                "escalated": True,
                "article_recommendations": []
            }

        # Check for casual messages
        if is_casual_message(message):
            casual_response = handle_casual_message(message)
            return {
                "response": casual_response["response"],
                "category": casual_response["category"],
                "confidence": 1.0,
                "status": "Open",
                "ticket_id": self.user_tickets.get(user_id, [None])[-1],
                "is_casual": True,
                "article_recommendations": []
            }

        # Check if it's a ticket query
        if is_ticket_query(message):
            response_text, tickets = ticket_search(message, user_id)
            return {
                "response": response_text,
                "category": "Ticket History",
                "confidence": 1.0,
                "status": "Open",
                "ticket_id": self.user_tickets.get(user_id, [None])[-1],
                "is_casual": False,
                "article_recommendations": []
            }

        # Regular query processing
        category = classify_ticket(message)
        print(f"📂 Classified as: {category}")

        # Check for duplicate queries (user-specific) - NO ALERT SENT HERE
        is_duplicate, duplicate_count = self.check_duplicate_query(user_id, message)

        # Check for global duplicate queries
        is_global_dup, global_count, affected_users, users_list = self.check_global_duplicate_query(message, user_id)

        # Knowledge base search
        kb_content, confidence = knowledge_base_search(message, category)

        # Generate response
        if kb_content and len(kb_content) >= KNOWLEDGE_BASE_MIN_LENGTH:
            prompt = f"""Based on this information:
{kb_content}

Answer this question in a helpful, friendly way (2-3 sentences): {message}"""
            response = groq_chat(prompt, max_tokens=256, temperature=0.6)
        else:
            # Try web search
            web_results = web_search_query(message)
            if web_results:
                prompt = f"""Based on this web information:
{web_results}

Answer this question in a helpful, friendly way (2-3 sentences): {message}"""
                response = groq_chat(prompt, max_tokens=256, temperature=0.6)
            else:
                response = "I couldn't find specific information about that. Could you provide more details or rephrase your question?"

        # Get article recommendations
        articles = get_article_recommendations_names_only(message, category, k=3)

        # Determine if alerts should be sent
        low_confidence_alert = confidence < CONFIDENCE_THRESHOLD

        # 🚨 SEND LOW CONFIDENCE ALERT
        if low_confidence_alert:
            print(f"\n🚨 LOW CONFIDENCE DETECTED ({confidence:.2%}) - SENDING ALERT EMAIL")
            send_intelligent_alert(
                user_email=user_id,
                alert_type="low_confidence",
                context={
                    "query": message,
                    "confidence": confidence,
                    "category": category
                }
            )

        # 🚨 SEND GLOBAL DUPLICATE QUERY ALERT (but NOT user-specific duplicate alert)
        if is_global_dup:
            print(f"\n🚨 GLOBAL DUPLICATE QUERY DETECTED ({global_count} times, {affected_users} users) - SENDING ALERT EMAIL")
            send_intelligent_alert(
                user_email=user_id,
                alert_type="duplicate_query_global",
                context={
                    "query": message,
                    "count": global_count,
                    "affected_users": affected_users,
                    "users_list": users_list,
                    "current_user": user_id
                }
            )

        # Store conversation
        with self.lock:
            if user_id not in self.conversations:
                self.conversations[user_id] = []

            self.conversations[user_id].append({
                "role": "user",
                "content": message,
                "timestamp": datetime.now().isoformat()
            })

            self.conversations[user_id].append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now().isoformat(),
                "confidence": confidence,
                "category": category
            })

        return {
            "response": response,
            "category": category,
            "confidence": confidence,
            "status": "Open",
            "ticket_id": self.user_tickets.get(user_id, [None])[-1],
            "is_casual": False,
            "is_duplicate": is_duplicate,
            "duplicate_count": duplicate_count if is_duplicate else 0,
            "is_global_duplicate": is_global_dup,
            "global_duplicate_count": global_count if is_global_dup else 0,
            "low_confidence": low_confidence_alert,
            "article_recommendations": articles,
            "negative_sentiment": detect_sentiment(message) == "Negative"
        }