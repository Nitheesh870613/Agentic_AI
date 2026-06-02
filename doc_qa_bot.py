"""
==============================================================
  Document Question-Answering Bot
  Stack: TF-IDF Embeddings + FAISS Vector DB + Claude LLM
  Agent Reasoning Workflow:
    User Query -> LLM decides action -> Tool execution
    -> Observation -> LLM reasoning -> Final Answer
==============================================================
"""

import re
import math
import time
import textwrap
import numpy as np
import faiss
import os
from groq import Groq

# ══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════
DOCUMENT_PATH  = "cloud_computing_notes.txt"
CHUNK_SIZE     = 500     # characters per chunk
CHUNK_OVERLAP  = 80      # overlap between adjacent chunks
TOP_K          = 3       # chunks to retrieve per query
MAX_VOCAB      = 3000    # TF-IDF vocabulary size


# ══════════════════════════════════════════════════════════════
#  STEP 1 – DOCUMENT LOADER
# ══════════════════════════════════════════════════════════════
def load_document(path: str) -> str:
    print(f"\n[TOOL: DocumentLoader] Loading -> {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"  OK  Loaded {len(text):,} characters")
    return text


# ══════════════════════════════════════════════════════════════
#  STEP 2 – TEXT SPLITTER
# ══════════════════════════════════════════════════════════════
def split_text(text: str) -> list:
    """Split document into overlapping chunks."""
    print(f"\n[TOOL: TextSplitter] chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > CHUNK_SIZE // 2:
                end = start + last_period + 1
                chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - CHUNK_OVERLAP
    chunks = [c for c in chunks if len(c) > 30]
    print(f"  OK  Created {len(chunks)} chunks")
    return chunks


# ══════════════════════════════════════════════════════════════
#  STEP 3 – TF-IDF EMBEDDINGS
# ══════════════════════════════════════════════════════════════
def tokenize(text: str) -> list:
    STOP = {
        "a","an","the","is","it","in","on","at","to","of","and",
        "or","but","for","with","by","from","that","this","are",
        "was","be","as","its","also","can","has","have","been",
        "will","may","which","their","they","we","our","not","all",
        "more","than","when","into","such","other","each","these",
        "between","about","through","over","after","so","both",
        "same","only","use","used","using","allows","includes",
        "provides","requires","within","across","under","where"
    }
    tokens = re.findall(r"[a-z]+", text.lower())
    return [t for t in tokens if t not in STOP and len(t) > 2]


class TFIDFVectorizer:
    def __init__(self, max_features=MAX_VOCAB):
        self.max_features = max_features
        self.vocab = {}
        self.idf = None

    def fit(self, corpus: list):
        df = {}
        N = len(corpus)
        for doc in corpus:
            terms = set(tokenize(doc))
            for t in terms:
                df[t] = df.get(t, 0) + 1
        sorted_terms = sorted(df.items(), key=lambda x: -x[1])[:self.max_features]
        self.vocab = {t: i for i, (t, _) in enumerate(sorted_terms)}
        self.idf = np.array([
            math.log((N + 1) / (df[t] + 1)) + 1
            for t, _ in sorted_terms
        ], dtype=np.float32)

    def transform(self, texts: list) -> np.ndarray:
        V = len(self.vocab)
        matrix = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                continue
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for t, cnt in tf.items():
                if t in self.vocab:
                    j = self.vocab[t]
                    matrix[i, j] = (cnt / len(tokens)) * self.idf[j]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return matrix / norms


# ══════════════════════════════════════════════════════════════
#  STEP 4 – VECTOR DATABASE (FAISS)
# ══════════════════════════════════════════════════════════════
def build_vector_store(chunks: list, vectorizer: TFIDFVectorizer):
    print(f"\n[TOOL: VectorStore/FAISS] Building index for {len(chunks)} chunks ...")
    t0 = time.time()
    vectorizer.fit(chunks)
    embeddings = vectorizer.transform(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  OK  FAISS index built | dim={dim} | {time.time()-t0:.2f}s")
    return index


# ══════════════════════════════════════════════════════════════
#  STEP 5 – RETRIEVER
# ══════════════════════════════════════════════════════════════
def retrieve(query: str, index, vectorizer: TFIDFVectorizer, chunks: list) -> list:
    print(f"\n[TOOL: Retriever] Searching top-{TOP_K} chunks for: '{query}'")
    q_vec = vectorizer.transform([query])
    scores, indices = index.search(q_vec, TOP_K)
    results = [(chunks[idx], float(scores[0][r]))
               for r, idx in enumerate(indices[0]) if idx >= 0]
    print(f"  OK  Retrieved {len(results)} chunk(s)")
    return results


# ══════════════════════════════════════════════════════════════
#  STEP 6 – LLM REASONING (Claude via Anthropic API)
# ══════════════════════════════════════════════════════════════
def generate_answer(query: str, results: list) -> str:
    context_parts = []
    for i, (chunk, score) in enumerate(results, 1):
        context_parts.append(f"[Chunk {i} | Relevance: {score:.4f}]\n{chunk}")
    context_str = "\n\n---\n\n".join(context_parts)

    system = (
        "You are a helpful academic assistant. Answer questions strictly "
        "based on the provided document context. If the answer is not in "
        "the context, say so clearly. Be structured and educational."
    )
    user = (
        f"Context from the document:\n{context_str}\n\n"
        f"---\n\nQuestion: {query}\n\n"
        "Provide a clear, well-structured answer based on the context above."
    )

    print(f"\n[TOOL: LLM/Groq] Generating answer via Groq API ...")
    from dotenv import load_dotenv
    load_dotenv()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    chat = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user}
        ],
        max_tokens=1000
    )
    return chat.choices[0].message.content


# ══════════════════════════════════════════════════════════════
#  AGENT REASONING WORKFLOW
# ══════════════════════════════════════════════════════════════
def agent_workflow(query: str, index, vectorizer, chunks: list) -> dict:
    border = "=" * 65

    print(f"\n{border}")
    print("  AGENT REASONING WORKFLOW")
    print(border)
    print(f"  User Query: {query}")
    print(border)

    print("\n  Step 1 | LLM decides action")
    print("    -> Decision: Invoke Retriever tool to find relevant chunks")

    print("\n  Step 2 | Tool Execution -- Semantic search (FAISS)")
    results = retrieve(query, index, vectorizer, chunks)

    print("\n  Step 3 | Observation -- Retrieved context")
    context_log = []
    for i, (chunk, score) in enumerate(results, 1):
        snippet = chunk[:180].replace("\n", " ") + "..."
        print(f"    Chunk {i} (score={score:.4f}):\n      {snippet}")
        context_log.append({"chunk": i, "score": round(score, 4), "content": chunk})

    print("\n  Step 4 | LLM Reasoning -- Claude synthesises answer")
    answer = generate_answer(query, results)

    print(f"\n{border}")
    print("  FINAL ANSWER")
    print(border)
    for line in answer.split("\n"):
        wrapped = textwrap.fill(line, width=62, subsequent_indent="    ")
        print(f"  {wrapped}")
    print(border)

    return {"query": query, "retrieved_context": context_log, "final_answer": answer}


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    print("\n" + "=" * 65)
    print("  DOCUMENT QUESTION-ANSWERING BOT")
    print("  Document : Cloud Computing Lecture Notes")
    print("  Embedding: TF-IDF  |  VectorDB: FAISS  |  LLM: Claude")
    print("=" * 65)

    raw_text   = load_document(DOCUMENT_PATH)
    chunks     = split_text(raw_text)
    vectorizer = TFIDFVectorizer()
    index      = build_vector_store(chunks, vectorizer)

    print("\n  Pipeline ready!\n")

    demo_queries = [
        "What is cloud computing?",
        "What are the three main cloud service models?",
        "Explain the shared responsibility model in cloud security.",
        "What is the difference between containers and virtual machines?",
        "What pricing models are available in cloud computing?"
    ]

    session_log = []
    for q in demo_queries:
        result = agent_workflow(q, index, vectorizer, chunks)
        session_log.append(result)

    log_path = "qa_session_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("DOCUMENT QA BOT -- SESSION LOG\n")
        f.write("Document: Cloud Computing Lecture Notes\n")
        f.write("Embedding: TF-IDF  |  VectorDB: FAISS  |  LLM: Claude\n")
        f.write("=" * 65 + "\n\n")
        for r in session_log:
            f.write(f"QUERY: {r['query']}\n")
            f.write("-" * 65 + "\n")
            f.write("RETRIEVED CONTEXT:\n")
            for ctx in r["retrieved_context"]:
                f.write(f"  [Chunk {ctx['chunk']} | score={ctx['score']}]\n")
                f.write(f"  {ctx['content'][:350].strip()}...\n\n")
            f.write("FINAL ANSWER:\n")
            f.write(r["final_answer"] + "\n")
            f.write("=" * 65 + "\n\n")

    print(f"\n  Session log saved -> {log_path}")


if __name__ == "__main__":
    main()
