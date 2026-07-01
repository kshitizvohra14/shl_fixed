"""
Retrieval module — loads catalog, builds a FAISS index over rich text embeddings,
and exposes search_assessments() for semantic similarity search.
"""

import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Resolve catalog path relative to this file so it works regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_HERE, "..", "data")
_CATALOG_PATH = os.path.join(_DATA_DIR, "shl_catalog.json")
_INDEX_PATH = os.path.join(_DATA_DIR, "faiss.index")

# Load model once at startup
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

# Load catalog
with open(_CATALOG_PATH, "r", encoding="utf-8") as f:
    CATALOG: list[dict] = json.load(f)


def _build_rich_text(item: dict) -> str:
    """Build a rich text string for embedding from catalog item fields."""
    parts = [
        item.get("name", ""),
        item.get("description", ""),
        " ".join(item.get("keys", [])),
        f"test type: {item.get('test_type', '')}",
    ]
    return " ".join(p for p in parts if p).strip()


def _build_index() -> faiss.IndexFlatIP:
    """Build FAISS index from catalog. Normalises embeddings for cosine similarity."""
    texts = [_build_rich_text(item) for item in CATALOG]
    embeddings = _MODEL.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalised vecs = cosine sim
    index.add(np.array(embeddings, dtype=np.float32))
    return index


# Build (or rebuild) index at import time
try:
    _INDEX = _build_index()
except Exception as e:  # pragma: no cover
    print(f"[retrieval] Failed to build index: {e}")
    _INDEX = None


def search_assessments(query: str, top_k: int = 10) -> list[dict]:
    """
    Return up to top_k catalog items most relevant to query.
    Each result dict contains: name, url, test_type, description.
    """
    if _INDEX is None or not CATALOG:
        return []

    top_k = min(top_k, len(CATALOG))
    embedding = _MODEL.encode([query], normalize_embeddings=True)
    distances, indices = _INDEX.search(np.array(embedding, dtype=np.float32), top_k)

    results = []
    for idx in indices[0]:
        if idx < 0 or idx >= len(CATALOG):
            continue
        item = CATALOG[idx]
        results.append({
            "name": item.get("name", ""),
            "url": item.get("url", ""),
            "test_type": item.get("test_type", "K"),
            "description": item.get("description", ""),
            "keys": item.get("keys", []),
        })
    return results


def get_by_name(name: str) -> dict | None:
    """Exact or fuzzy lookup of catalog item by name."""
    name_lower = name.lower().strip()
    # Exact match
    for item in CATALOG:
        if item.get("name", "").lower().strip() == name_lower:
            return item
    # Partial match fallback
    for item in CATALOG:
        if name_lower in item.get("name", "").lower():
            return item
    return None


def get_catalog_names() -> list[str]:
    """Return all assessment names in the catalog."""
    return [item["name"] for item in CATALOG]
