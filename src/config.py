import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_DIR = ROOT / "data" / "chroma"
COLLECTION = "nepal_disasters"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_WORDS = 300
CHUNK_OVERLAP = 50
TOP_K = 5

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

HAZARD_KEYWORDS = {
    "earthquake": ["earthquake", "seismic", "gorkha", "tremor"],
    "flood": ["flood", "inundation", "monsoon", "river"],
    "landslide": ["landslide", "slope failure", "debris flow"],
    "glof": ["glof", "glacial lake", "moraine", "imja", "tsho rolpa"],
    "climate": ["climate change", "warming", "glacier retreat"],
}
