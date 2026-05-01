"""
Configuration module — loads environment variables, defines constants and paths.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv()

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# ---------------------------------------------------------------------------
# Paths (relative to repo root, resolved at import time)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
HACKERRANK_DIR = DATA_DIR / "hackerrank"
CLAUDE_DIR = DATA_DIR / "claude"
VISA_DIR = DATA_DIR / "visa"
SUPPORT_TICKETS_DIR = REPO_ROOT / "support_tickets"
INDEX_DIR = DATA_DIR / "index"  # ChromaDB persistent storage (gitignored)

INPUT_CSV = SUPPORT_TICKETS_DIR / "support_tickets.csv"
SAMPLE_CSV = SUPPORT_TICKETS_DIR / "sample_support_tickets.csv"
OUTPUT_CSV = SUPPORT_TICKETS_DIR / "output.csv"

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
# Gemini models (Google AI Studio)
# gemini-2.0-flash has 1500 RPD on free tier (vs 20 RPD for 2.5-flash!)
GEMINI_FLASH_MODEL = "gemini-2.0-flash"
GEMINI_PRO_MODEL = "gemini-2.5-flash"    # use 2.5-flash for hardest tickets only
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Groq models (fallback / utility)
GROQ_FAST_MODEL = "llama-3.1-8b-instant"
GROQ_SCOUT_MODEL = "llama-3.3-70b-versatile"  # 70b daily limit reset; using for reasoning quality

# ---------------------------------------------------------------------------
# Retrieval configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE_TOKENS = 600          # target tokens per chunk
CHUNK_OVERLAP_TOKENS = 80        # overlap between adjacent chunks
EMBEDDING_DIMENSIONS = 768       # Matryoshka truncation for efficiency
TOP_K_RETRIEVAL = 4              # number of chunks to retrieve per query (balanced for 70B 6K TPM)
CHROMA_COLLECTION = "support_corpus"

# ---------------------------------------------------------------------------
# LLM generation configuration
# ---------------------------------------------------------------------------
TEMPERATURE = 0.0                # deterministic
MAX_OUTPUT_TOKENS = 1024         # Reduced to fit within Groq 6000 TPM limit
RETRY_ATTEMPTS = 5               # retries on API failure
RETRY_DELAY_SECONDS = 5          # base delay for exponential backoff
GEMINI_COOLDOWN_SECONDS = 2      # minimal cooldown for 2.0-flash (1500 RPD)

# ---------------------------------------------------------------------------
# Domain mapping — maps company field values to corpus directories
# ---------------------------------------------------------------------------
DOMAIN_MAP = {
    "HackerRank": "hackerrank",
    "hackerrank": "hackerrank",
    "Claude": "claude",
    "claude": "claude",
    "Visa": "visa",
    "visa": "visa",
}

# ---------------------------------------------------------------------------
# Product area taxonomy — maps corpus subdirectory paths to product_area names
# ---------------------------------------------------------------------------
PRODUCT_AREA_MAP = {
    # HackerRank
    "hackerrank/screen": "screen",
    "hackerrank/interviews": "interviews",
    "hackerrank/library": "library",
    "hackerrank/settings": "settings",
    "hackerrank/integrations": "integrations",
    "hackerrank/hackerrank_community": "community",
    "hackerrank/engage": "engage",
    "hackerrank/skillup": "skillup",
    "hackerrank/chakra": "chakra",
    "hackerrank/general-help": "general_help",
    "hackerrank/uncategorized": "general_help",
    # Claude
    "claude/claude": "claude_general",
    "claude/claude/account-management": "account_management",
    "claude/claude/conversation-management": "conversation_management",
    "claude/claude/features-and-capabilities": "features",
    "claude/claude/troubleshooting": "troubleshooting",
    "claude/claude/usage-and-limits": "usage_and_limits",
    "claude/claude/get-started-with-claude": "getting_started",
    "claude/claude/personalization-and-settings": "settings",
    "claude/claude-api-and-console": "api_and_console",
    "claude/claude-code": "claude_code",
    "claude/claude-desktop": "claude_desktop",
    "claude/claude-mobile-apps": "mobile",
    "claude/claude-for-education": "education",
    "claude/claude-for-government": "government",
    "claude/claude-for-nonprofits": "nonprofits",
    "claude/claude-in-chrome": "chrome_extension",
    "claude/connectors": "connectors",
    "claude/identity-management-sso-jit-scim": "identity_management",
    "claude/privacy-and-legal": "privacy",
    "claude/pro-and-max-plans": "plans_and_billing",
    "claude/safeguards": "safety",
    "claude/team-and-enterprise-plans": "team_enterprise",
    "claude/amazon-bedrock": "amazon_bedrock",
    # Visa
    "visa/support/consumer": "consumer_support",
    "visa/support/small-business": "small_business",
    "visa/support": "general_support",
    "visa": "general_support",
}

# Allowed output values
VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}
