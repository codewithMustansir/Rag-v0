#Sentence-transformer embeddings with a local persistent cache.
from pathlib import Path
import hashlib #library for generating SHA-256 hash for cache keys
import json
import numpy as np #for numerical operations and array handling
from sentence_transformers import SentenceTransformer #for generating embeddings using pre-trained models

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
#class for embedding text using a sentence-transformer model
class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

#function to generate a unique cache key based on the chunks and model name
def cache_key(chunks: list[dict], model_name: str) -> str:
    raw = model_name + "\n" + "\n".join(
        f"{c['source']}|{c['chunk_id']}|{c['text']}" for c in chunks
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

#function to load or create embeddings for chunks with caching
def load_or_create_vectors(chunks: list[dict], cache_dir: str | Path,
                           embedder: Embedder) -> np.ndarray:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(chunks, embedder.model_name)
    vector_path = cache_dir / f"{key}.npy"
    meta_path = cache_dir / f"{key}.json"
    if vector_path.exists() and meta_path.exists():
        return np.load(vector_path)
    vectors = embedder.encode([chunk["text"] for chunk in chunks])
    np.save(vector_path, vectors)
    meta_path.write_text(json.dumps({"model": embedder.model_name,
                                     "chunks": len(chunks)}, indent=2),
                         encoding="utf-8")
    return vectors
