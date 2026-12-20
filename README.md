# Assignment 5 — RAG v0 over Your Documents

A Python RAG pipeline that loads a set of documents, chunks them with overlap, embeds the chunks, retrieves the top-k chunks with cosine similarity, and generates an evidence-grounded answer with source-file and chunk-ID citations. It is deliberately implemented without a RAG framework.

## Requirements
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key from Google AI Studio
- `google-genai` SDK

## Quick start

```bash
uv sync
cp .env.example .env
# Edit .env and set LLM_API_KEY
uv run ask.py "What are common WordPress security practices?"
```

On Windows PowerShell, use `Copy-Item .env.example .env` instead of `cp`.

The first run downloads the sentence-transformer model and creates a local vector cache. Subsequent runs reuse cached vectors if the documents and model are unchanged. The question is embedded each run.

## Example output

```json
{
  "answer": "Keep WordPress core, themes, and plugins updated, use trusted extensions, and create backups before major updates.",
  "citations": [
    {
      "source": "wordpress_basics.md",
      "chunk_id": "wordpress_basics_000"
    }
  ]
}
```

The answer text and citation will depend on retrieved evidence and the configured model.

## Pipeline
1. `src/loader.py`: loads `.md` and `.txt` documents from `data/`.
2. `src/chunker.py`: splits text into character chunks (default 800 characters, 150 overlap).
3. `src/embedder.py`: creates normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`; saves vectors in `vector_store/`.
4. `src/retriever.py`: ranks chunks by cosine similarity and returns top 5 above a similarity threshold.
5. `src/answerer.py`: sends only retrieved evidence to an OpenAI-compatible chat completion endpoint and requires JSON answer/citations. Citations are checked against retrieved source/chunk IDs. If there is no retrieval or verifiable citation, it returns “I don't know based on the provided documents.”

## Chunking choice
The starting configuration is 800 characters with 150-character overlap, as specified in the assignment. Overlap helps preserve context across chunk boundaries. Tune this in Week 6; compare the retrieval outcomes rather than assuming one size is best.

## Documents
The `data/` directory includes 10 sample topic documents on WordPress, Shopify, PHP, WooCommerce, SEO, web performance, security, ecommerce growth, API integrations, and hosting. They are sample documents for the assignment; replace or expand them with documents you own or are authorized to use. Do not commit private documents.

## Configuration
Set these variables in `.env`:

For Gemini
- `GEMINI_API_KEY`: API key
- `GEMINI_MODEL`: chat model name

For Fallback LLM
- `FALLBACK_API_KEY`: API key
- `FALLBACK_BASE_URL`: API root (default OpenAI)
- `FALLBACK_MODEL`: chat model name

The app also accepts CLI parameters:

```bash
uv run ask.py "your question" --top-k 5 --chunk-size 800 --overlap 150 --min-score 0.30
```

## Examples
See `examples.md` for five example questions, answers, citations, and a refusal case. Verify citations by opening the source chunk before submission.

## Security
Never commit API keys. `.env` is ignored by Git. If a secret ever enters Git history, revoke it and remove it from history; merely deleting the file in a later commit is not enough.

## Limitations
- Character-based chunking is simple and does not preserve semantic boundaries.
- The similarity threshold is a starting point and may need calibration.
- Citation presence is validated against retrieved chunks, but human review is still needed to ensure the cited chunk actually supports each claim.
- If the API key is absent, the app safely returns the refusal rather than fabricating an answer.

## LLM fallback
The answer generator tries OpenAI first and then Groq if OpenAI is unavailable or its request fails. Configure `OPENAI_API_KEY` and `GROQ_API_KEY` in `.env`. Provider endpoints and model names can be overridden with `OPENAI_BASE_URL`, `OPENAI_MODEL`, `GROQ_BASE_URL`, and `GROQ_MODEL`. Do not commit `.env`.
