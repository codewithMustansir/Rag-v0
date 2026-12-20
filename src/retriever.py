#Cosine-similarity retrieval. Vectors are normalized by the embedder.
import numpy as np

#Function to retrieve top-k most similar chunks based on cosine similarity
def retrieve(query_vector: np.ndarray, chunks: list[dict],
             vectors: np.ndarray, top_k: int = 5,
             min_score: float = 0.30) -> list[dict]:
    if not chunks or vectors.size == 0:
        return []
    query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    scores = vectors @ query_vector
    indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in indices:
        score = float(scores[idx])
        if score < min_score:
            continue
        item = dict(chunks[int(idx)])
        item["score"] = score
        results.append(item)
    return results
