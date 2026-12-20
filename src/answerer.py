#Gemini answer generation with retries and optional OpenAI-compatible fallback.
import os, json, time
from google import genai

REFUSAL = "I don't know based on the provided documents." #refusal message for unsupported questions
#function to generate answer using Gemini API with evidence and citations
def _gemini_answer(question, retrieved):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing.")
    client = genai.Client(api_key=key)
    evidence = "\\n\\n".join(
        f"[source={c['source']} chunk_id={c['chunk_id']}]\\n{c['text']}"
        for c in retrieved
    )
    prompt = f"""Answer ONLY from evidence. Cite every factual claim using source and chunk_id.
If unsupported, answer exactly: {REFUSAL}
Question: {question}
Evidence:
{evidence}"""
    schema = {"type":"OBJECT","properties":{
        "answer":{"type":"STRING"},
        "citations":{"type":"ARRAY","items":{"type":"OBJECT","properties":{
            "source":{"type":"STRING"},"chunk_id":{"type":"STRING"}},
            "required":["source","chunk_id"]}}},
        "required":["answer","citations"]}
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL","gemini-2.5-flash"),
        contents=prompt,
        config={"response_mime_type":"application/json",
                "response_schema":schema,"temperature":0})
    return json.loads(response.text)

#function to generate answer using fallback OpenAI-compatible API with evidence and citations
def _fallback_answer(question, retrieved):
    import urllib.request
    key=os.getenv("FALLBACK_API_KEY")
    if not key: raise RuntimeError("FALLBACK_API_KEY not configured.")
    base=os.getenv("FALLBACK_BASE_URL","https://api.groq.com/openai/v1").rstrip("/")
    model=os.getenv("FALLBACK_MODEL","llama-3.3-70b-versatile")
    evidence="\\n\\n".join(
        f"[source={c['source']} chunk_id={c['chunk_id']}]\\n{c['text']}"
        for c in retrieved)
    prompt=f"""Answer only from evidence; unsupported question must be answered exactly "{REFUSAL}".
Return JSON with answer and citations array (source, chunk_id).
Question: {question}
Evidence: {evidence}"""
    payload={"model":model,"temperature":0,"response_format":{"type":"json_object"},
        "messages":[{"role":"user","content":prompt}]}
    req=urllib.request.Request(base+"/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=45) as response:
        return json.loads(json.loads(response.read())["choices"][0]["message"]["content"])

#function to answer question using retrieved documents, with retries and fallback
def answer_question(question: str, retrieved: list[dict]) -> dict:
    if not retrieved: return {"answer":REFUSAL,"citations":[]}
    tries=max(1,int(os.getenv("GEMINI_RETRIES","3")))
    errors=[]; result=None
    for attempt in range(tries):
        try:
            result=_gemini_answer(question,retrieved); break
        except Exception as exc:
            errors.append("Gemini: "+str(exc))
            msg=str(exc).lower()
            retryable=any(x in msg for x in ("503","unavailable","429","resource_exhausted","500","internal"))
            if not retryable or attempt==tries-1: break
            time.sleep(min(2**attempt,8))
    if result is None and os.getenv("FALLBACK_API_KEY"):
        try: result=_fallback_answer(question,retrieved)
        except Exception as exc: errors.append("Fallback: "+str(exc))
    if result is None:
        return {"answer":REFUSAL,"citations":[],"error":"All configured LLM attempts failed. "+" | ".join(errors)}
    allowed={(c["source"],c["chunk_id"]) for c in retrieved}
    citations=[]
    for c in result.get("citations",[]):
        pair=(c.get("source"),c.get("chunk_id"))
        if pair in allowed and pair not in {(x["source"],x["chunk_id"]) for x in citations}:
            citations.append({"source":pair[0],"chunk_id":pair[1]})
    answer=str(result.get("answer","")).strip()
    if not answer or answer==REFUSAL or not citations:
        return {"answer":REFUSAL,"citations":[]}
    return {"answer":answer,"citations":citations}
