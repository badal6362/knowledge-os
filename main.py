# main.py - Knowledge OS backend (complete, correct order)
import os
import json
import logging
import traceback
from typing import List
from fastapi import FastAPI, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import numpy as np

# optionally the OpenAI client you used previously
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# ---------------------------
# Setup
# ---------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Knowledge OS Backend")   # <-- MUST be defined before any @app.route

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("OPENAI_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

DATA_STORE = "data_store.json"

# instantiate client if available
client = None
if OpenAI is not None and API_KEY:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ---------------------------
# Helpers
# ---------------------------
def load_data():
    if not os.path.exists(DATA_STORE):
        return {"documents": []}
    with open(DATA_STORE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_data(data):
    with open(DATA_STORE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("\ufeff", "")            # remove BOM
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    while "\n\n" in s:
        s = s.replace("\n\n", "\n")
    return s.strip()

def embed_text(text: str):
    """
    Create embedding via OpenAI/OpenRouter if client available.
    On failure, returns a deterministic pseudo-random vector (dev fallback).
    """
    try:
        payload = text if len(text) < 3000 else text[:3000]
        if client is None:
            raise RuntimeError("Embedding client not configured")
        resp = client.embeddings.create(model=MODEL_NAME, input=payload)
        return resp.data[0].embedding
    except Exception as e:
        logging.warning(f"Embedding failed (using fallback): {e}")
        # deterministic fallback: use hashed seed to produce repeatable vector
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.random(1536).tolist()

def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

# ---------------------------
# Routes
# ---------------------------
@app.get("/")
def home():
    return {"message": "Knowledge OS backend running ✅"}

@app.post("/ingest-file")
async def ingest_file(file: UploadFile, title: str = Form(...)):
    logging.info(f"REQUEST /ingest-file filename={file.filename} title={title}")
    contents = await file.read()
    try:
        text = contents.decode("utf-8-sig")
    except Exception:
        try:
            text = contents.decode("utf-8")
        except Exception:
            text = contents.decode("latin-1", errors="ignore")

    text = clean_text(text)

    # chunking: group lines into ~500-char chunks
    paragraphs = [clean_text(p) for p in text.split("\n") if clean_text(p)]
    if len(paragraphs) == 0:
        chunk_size = 500
        chunks = [clean_text(text[i:i+chunk_size]) for i in range(0, len(text), chunk_size)]
    else:
        chunks = []
        buffer = ""
        for para in paragraphs:
            if len(buffer) + len(para) + 1 <= 500:
                buffer = (buffer + " " + para).strip()
            else:
                if buffer:
                    chunks.append(clean_text(buffer))
                buffer = para
        if buffer:
            chunks.append(clean_text(buffer))

    data = load_data()
    existing_snippets = {d.get("text_snippet") for d in data.get("documents", []) if d.get("text_snippet")}
    added = 0
    for chunk in chunks:
        if not chunk:
            continue
        if chunk in existing_snippets:
            logging.info("Skipping duplicate chunk")
            continue
        emb = embed_text(chunk)
        data["documents"].append({
            "source": title,
            "text_snippet": chunk,
            "embedding": emb
        })
        existing_snippets.add(chunk)
        added += 1

    save_data(data)
    return {"message": "File ingested successfully", "title": title, "filename": file.filename, "chunks_added": added}

@app.post("/query")
async def query(request: Request):
    try:
        body = await request.json()
        q = body.get("q", "")
        if not q:
            return {"answer": "Empty query provided.", "sources": {}}
        k = int(body.get("k", 3))

        data = load_data()
        if not data.get("documents"):
            return {"answer": "No documents available.", "sources": {}}

        q_emb = embed_text(q)
        scored = []
        for doc in data["documents"]:
            emb = doc.get("embedding")
            if not emb:
                continue
            sim = cosine_sim(q_emb, emb)
            scored.append((doc, sim))

        scored = sorted(scored, key=lambda x: x[1], reverse=True)[:k]
        if not scored:
            return {"answer": "No matching documents found.", "sources": {}}

        top_snippets = [d["text_snippet"] for d, _ in scored]
        sources = {i+1: d["source"] for i, (d, _) in enumerate(scored)}

        # Summarize with chat model if client available; fallback to concatenation
        final_answer = None
        if client is not None:
            try:
                prompt = (
                    "You are a concise assistant. Summarize the following snippets into a short "
                    "answer (2-3 sentences). If information is missing, say 'Not enough information'.\n\n"
                    "Snippets:\n\n" + "\n\n".join(f"- {s}" for s in top_snippets)
                )
                resp = client.chat.completions.create(
                    model=CHAT_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a concise summarizer."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=200,
                )
                # robust extraction
                llm_text = None
                if hasattr(resp, "choices") and resp.choices:
                    choice = resp.choices[0]
                    if hasattr(choice, "message") and choice.message:
                        llm_text = getattr(choice.message, "content", None)
                    else:
                        llm_text = getattr(choice, "text", None)
                if not llm_text:
                    llm_text = resp.get("choices", [{}])[0].get("message", {}).get("content")
                if llm_text:
                    final_answer = llm_text.strip()
            except Exception as e:
                logging.warning(f"LLM summarization failed, falling back: {e}")

        if not final_answer:
            combined_text = " ".join(top_snippets)
            final_answer = combined_text[:500] + ("..." if len(combined_text) > 500 else "")

        return {"answer": final_answer, "sources": sources}

    except Exception as e:
        tb = traceback.format_exc()
        logging.error("Exception in /query:\n" + tb)
        return {"error": str(e), "traceback": tb}
