#Character-based chunking with overlap
#default chunk size is 800 characters with 150 character overlap
def chunk_documents(documents: list[dict], chunk_size: int = 800,
                    overlap: int = 150) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    for doc in documents:
        text = doc["text"]
        start = 0
        local_id = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "source": doc["source"],
                    "chunk_id": f"{PathStem(doc['source'])}_{local_id:03d}",
                    "text": chunk_text,
                })
                local_id += 1
            if end == len(text):
                break
            start = end - overlap
    return chunks

#function to extract the stem of a file path for generating chunk IDs
def PathStem(filename: str) -> str:
    # Keep citation IDs compact and stable.
    from pathlib import Path
    return Path(filename).stem
