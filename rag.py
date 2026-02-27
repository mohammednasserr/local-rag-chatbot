import chromadb
import ollama
from sentence_transformers import SentenceTransformer
from functools import lru_cache
import time

# ---- init models ----
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# warm up embedder to avoid first-query delay
embedder.encode("warmup")

client = chromadb.Client()
collection = client.get_or_create_collection("docs")

# ---- speed knobs (safe defaults) ----
TOP_K = 2  
MAX_CHARS_PER_CHUNK = 900  
MAX_CONTEXT_CHARS = 1800  
MAX_PREDICT_TOKENS = 384


def warmup_model():
    try:
        ollama.chat(
            model="phi3:mini",
            messages=[{"role": "user", "content": "hello"}]
        )
    except Exception:
        pass


# warm up LLM at startup
warmup_model()


def answer(question):
    """Main answer function"""
    if not question or not question.strip():
        return "Please ask a question."
    try:
        return answer_internal(question)
    except Exception as e:
        return f"Error: {str(e)}"


@lru_cache(maxsize=256)
def _encode_cached(text: str):
    return embedder.encode(text).tolist()


def _build_context(docs):
    # Filter, truncate, and cap total context to keep prompts small/fast.
    parts = []
    total = 0
    for d in docs:
        if not d or not d.strip():
            continue
        d = d.strip()
        if MAX_CHARS_PER_CHUNK and len(d) > MAX_CHARS_PER_CHUNK:
            d = d[:MAX_CHARS_PER_CHUNK]
        if MAX_CONTEXT_CHARS and total + len(d) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total
            if remaining <= 0:
                break
            d = d[:remaining]
        parts.append(d)
        total += len(d)
        if MAX_CONTEXT_CHARS and total >= MAX_CONTEXT_CHARS:
            break
    return "\n\n".join(parts)


def answer_internal(question):
    """Query documents and get answer from LLM"""
    # Encode question (cached for repeated questions)
    q_emb = _encode_cached(question)

    # Query vector database
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=TOP_K
    )

    # Check if we have documents
    docs = results.get("documents", [[]])
    if not docs or not docs[0]:
        return "No documents uploaded yet. Please upload a PDF or DOCX file first."

    # Filter and join context (capped for speed)
    context = _build_context(docs[0])
    if not context:
        return "No matching content found in documents."

    # Build prompt
    prompt = f"""You must answer using ONLY the provided context.
If the answer is NOT explicitly stated in the context, reply exactly with:
"Not found in the provided documents."
Do not use prior knowledge.
Do not guess.

Context:
{context}

Question: {question}

Answer:"""

    # Single fast model call (limit generation for speed)
    res = ollama.chat(
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_predict": MAX_PREDICT_TOKENS,
            "temperature": 0.1,
            "top_p": 0.9,
        },
    )

    return res["message"]["content"].strip()
