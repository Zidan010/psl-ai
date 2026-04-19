"""
Central configuration for the PSL AI system.
All settings loaded from environment variables with sane defaults.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings:
    # ── Groq LLM ──────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # ── Storage paths ─────────────────────────────────────────────────────────
    FAISS_INDEX_DIR: str = os.getenv(
        "FAISS_INDEX_DIR", str(BASE_DIR / "data" / "faiss_index")
    )
    DATA_DIR: str = os.getenv("DATA_DIR", str(BASE_DIR / "data"))
    PROCESSED_DIR: str = os.getenv(
        "PROCESSED_DIR", str(BASE_DIR / "data" / "processed")
    )
    RAW_DIR: str = os.getenv("RAW_DIR", str(BASE_DIR / "data" / "raw"))

    # ── Retrieval ─────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    TOP_K_RETRIEVAL: int = 5

    # Chunking — sentence-aware sliding window
    # CHUNK_SIZE:    target characters per chunk (~2-4 sentences)
    # CHUNK_OVERLAP: how many sentences to carry into the next chunk
    CHUNK_SIZE: int    = 300   # smaller than before → sharper embeddings
    CHUNK_OVERLAP: int = 2     # sentences (not chars) — see processor.py

    # ── Draft generation ──────────────────────────────────────────────────────
    MAX_DRAFT_TOKENS: int   = 2048
    MAX_CONTEXT_CHUNKS: int = 6

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    def validate(self):
        if not self.GROQ_API_KEY:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. "
                "Copy .env.example to .env and add your Groq API key."
            )
        for path in [self.PROCESSED_DIR, self.RAW_DIR,
                     self.FAISS_INDEX_DIR, self.DATA_DIR]:
            Path(path).mkdir(parents=True, exist_ok=True)


settings = Settings()
