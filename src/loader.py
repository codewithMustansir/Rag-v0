#Load text documents from a folder.
from pathlib import Path

#Supported file extensions for text documents
SUPPORTED_EXTENSIONS = {".md", ".txt"}

def load_documents(data_dir: str | Path) -> list[dict]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents directory not found: {root}")
    documents = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": path.name, "text": text})
    return documents
