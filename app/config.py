from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(BASE_DIR / "storage")))
UPLOAD_DIR = STORAGE_DIR / "uploads"
LOG_PATH = STORAGE_DIR / "log.json"
RAG_INDEX_PATH = STORAGE_DIR / "rag.sqlite3"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash-lite"
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL") or "gemini-3.1-flash-lite"

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///simpfile.db")
STORAGE_BUCKET = os.getenv("STORAGE_BUCKET", "storage/files")