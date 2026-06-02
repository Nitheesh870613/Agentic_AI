import os, re, math, time, string, traceback, gc, ast, operator, statistics, random
from collections import Counter
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from groq import Groq
import groq

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR    = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print(f"  BASE_DIR   : {BASE_DIR}")
print(f"  STATIC_DIR : {STATIC_DIR}")
print(f"  UPLOAD_DIR : {UPLOAD_FOLDER}")

# ── Config ────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = "llama-3.1-8b-instant"
ALLOWED_EXT  = {"pdf", "txt", "docx"}

CHUNK_SIZE    = 500
CHUNK_OVERLAP = 100
MAX_CHARS     = 12000
MAX_CHUNKS    = 150
BM25_K1       = 1.5
BM25_B        = 0.75
TOP_K         = 5

BROAD_KEYWORDS = {
    "about", "summarize", "summary", "overview", "introduction",
    "explain", "describe", "main", "topic", "purpose", "objective",
    "first", "pages", "beginning", "start", "cover", "contain",
    "chapter", "section", "what does", "tell me", "give me",
    "research", "study", "paper", "thesis", "key", "points",
    "findings", "conclusion", "result", "scope", "methodology"
}

app = Flask(__name__, static_folder=STATIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

store = {
    "chunks":    [],
    "filename":  None,
    "bm25":      None,
    "full_text": "",
    "page_map":  []
}


# ══════════════════════════════════════════════════════════════
#  DOCUMENT LOADERS
# ══════════════════════════════════════════════════════════════
def load_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read(), []

def load_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages, page_map = [], []
    for i, p in enumerate(reader.pages):
        t = p.extract_text() or ""
        t = re.sub(r'[ \t]+', ' ', t)
        t = re.sub(r'(\w)-\n(\w)', r'\1\2', t)
        t = t.strip()
        if t:
            pages.append(t)
            page_map.append((i + 1, t))
    return "\n\n".join(pages), page_map

def load_docx(path):
    import docx
    doc   = docx.Document(path)
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(lines), []

def load_document(path, ext):
    print(f"  Loading: {path} (ext={ext})")
    if ext == "pdf":  return load_pdf(path)
    if ext == "docx": return load_docx(path)
    return load_txt(path)


# ══════════════════════════════════════════════════════════════
#  TEXT SPLITTER
# ══════════════════════════════════════════════════════════════
def split_text(text):
    text   = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks = []
    start  = 0
    length = len(text)
    while start < length and len(chunks) < MAX_CHUNKS:
        end   = min(start + CHUNK_SIZE, length)
        chunk = text[start:end]
        if end < length:
            sb = max(chunk.rfind(". "), chunk.rfind(".\n"),
                     chunk.rfind("! "),  chunk.rfind("? "))
            if sb > CHUNK_SIZE // 2:
                end   = start + sb + 2
                chunk = text[start:end]
        chunk = chunk.strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP
    print(f"  Chunks: {len(chunks)}")
    return chunks


# ── Groq retry helper ────────────────────────────────────────
def groq_call_with_retries(callable_fn, max_retries=5, base_delay=1.0):
    """Call `callable_fn()` and retry on groq.RateLimitError with backoff.

    `callable_fn` should be a zero-arg lambda that executes the groq client call.
    """
    for attempt in range(1, max_retries + 1):
        try:
            return callable_fn()
        except Exception as ex:
            # Prefer the groq-specific RateLimitError class when available
            is_rate = isinstance(ex, getattr(groq, 'RateLimitError', type(None)))
            if not is_rate:
                # Not a rate limit — re-raise immediately
                raise

            # Try to extract recommended wait time from response JSON/message
            wait = None
            resp = getattr(ex, 'response', None)
            try:
                if resp is not None and hasattr(resp, 'json'):
                    j = resp.json()
                    msg = j.get('error', {}).get('message', '') if isinstance(j, dict) else ''
                    m = re.search(r'in ([0-9.]+)s', msg)
                    if m:
                        wait = float(m.group(1))
            except Exception:
                wait = None

            if wait is None:
                # exponential backoff + jitter
                wait = base_delay * (2 ** (attempt - 1)) + random.random() * 0.5

            if attempt == max_retries:
                raise

            time.sleep(wait)


# ══════════════════════════════════════════════════════════════
#  BM25
# ══════════════════════════════════════════════════════════════
STOP = {
    "a","an","the","is","it","in","on","at","to","of","and","or","but",
    "for","with","by","from","that","this","are","was","be","as","its",
    "also","can","has","have","been","will","may","which","their","they",
    "we","our","not","all","more","than","when","into","such","other",
    "each","these","between","about","through","over","after","so","both",
    "same","only","use","used","using","allows","includes","provides",
    "requires","within","across","under","where","there","then",
    "do","did","does","just","very","really","quite","much","many","any",
    "some","like","would","could","should","shall","might","must","need"
}

def tokenize(text):
    text   = text.lower()
    text   = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    tokens = [t for t in text.split() if t not in STOP and len(t) > 2]
    result = []
    for t in tokens:
        if   t.endswith("ing")  and len(t) > 5: t = t[:-3]
        elif t.endswith("tion") and len(t) > 6: t = t[:-4]
        elif t.endswith("ness") and len(t) > 6: t = t[:-4]
        elif t.endswith("ment") and len(t) > 6: t = t[:-4]
        elif t.endswith("ers")  and len(t) > 5: t = t[:-1]
        elif t.endswith("ed")   and len(t) > 4: t = t[:-2]
        elif t.endswith("es")   and len(t) > 4: t = t[:-2]
        elif t.endswith("ly")   and len(t) > 4: t = t[:-2]
        result.append(t)
    return result

class BM25Index:
    def __init__(self, corpus):
        self.corpus    = corpus
        self.N         = len(corpus)
        self.tokenized = [tokenize(doc) for doc in corpus]
        self.doc_len   = [len(t) for t in self.tokenized]
        self.avgdl     = sum(self.doc_len) / max(self.N, 1)
        self.df        = {}
        self.tf        = []
        for tokens in self.tokenized:
            counts = Counter(tokens)
            self.tf.append(counts)
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def score(self, query_tokens, doc_idx):
        score = 0.0
        tf_d  = self.tf[doc_idx]
        dl    = self.doc_len[doc_idx]
        for term in query_tokens:
            if term not in self.df:
                continue
            df_t    = self.df[term]
            idf     = math.log((self.N - df_t + 0.5) / (df_t + 0.5) + 1)
            tf_t    = tf_d.get(term, 0)
            tf_norm = (tf_t * (BM25_K1 + 1)) / \
                      (tf_t + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avgdl))
            score  += idf * tf_norm
        return score

    def search(self, query, top_k=TOP_K):
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = [(i, self.score(q_tokens, i)) for i in range(self.N)]
        scores.sort(key=lambda x: -x[1])
        return [(self.corpus[i], s) for i, s in scores[:top_k]]


# ══════════════════════════════════════════════════════════════
#  QUERY CLASSIFICATION
# ══════════════════════════════════════════════════════════════
def is_broad_question(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in BROAD_KEYWORDS)

def extract_page_numbers(query: str):
    m = re.search(r'first\s+(\d+)\s+page', query.lower())
    if m:
        return 1, int(m.group(1))
    m = re.search(r'page[s]?\s+(\d+)\s*[-to]+\s*(\d+)', query.lower())
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r'page\s+(\d+)', query.lower())
    if m:
        n = int(m.group(1))
        return n, n
    return None, None


# ══════════════════════════════════════════════════════════════
#  ANSWER GENERATION — Full Document Mode
# ══════════════════════════════════════════════════════════════
def answer_full_doc(query: str, text: str, page_map: list) -> tuple:
    page_start, page_end = extract_page_numbers(query)
    if page_start and page_map:
        selected = [t for (pn, t) in page_map if page_start <= pn <= page_end]
        context  = "\n\n".join(selected) if selected else text[:MAX_CHARS]
        source   = f"Pages {page_start}–{page_end}"
    else:
        context = text[:MAX_CHARS]
        source  = "Full document"
    print(f"  [FULL-DOC MODE] source={source}, chars={len(context)}")

    system = """You are an expert research assistant and document analyst.
You are given the full text (or selected pages) of a document.
Your job is to provide thorough, accurate, well-structured answers.

Rules:
- Answer based on the document text provided.
- For summaries: identify the main topic, key concepts, methodology, findings, conclusions.
- For page explanations: explain what is covered on those pages clearly.
- Structure your answer with headings where appropriate.
- Be detailed and useful for researchers and students.
- Do not say you cannot answer if the text is provided."""

    user = f"""Document text ({source}):

{context}

---

Question: {query}

Provide a comprehensive, well-structured answer:"""

    client = Groq(api_key=GROQ_API_KEY)
    chat = groq_call_with_retries(lambda: client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user}
        ],
        max_tokens=1500,
        temperature=0.2
    ))
    context_chunks = [{"chunk": 1, "score": 1.0, "content": context[:500] + "..."}]
    return chat.choices[0].message.content, context_chunks


# ══════════════════════════════════════════════════════════════
#  ANSWER GENERATION — Retrieval Mode
# ══════════════════════════════════════════════════════════════
def answer_retrieval(query: str, results: list) -> tuple:
    context_str = "\n\n".join(
        f"[Section {i}]\n{chunk}"
        for i, (chunk, _) in enumerate(results, 1)
    )
    system = """You are an expert document analyst and research assistant.
Answer the question accurately based on the provided document sections.

Rules:
- Use only the provided sections to answer.
- Be specific, detailed, and well-structured.
- Quote or reference relevant parts of the sections.
- If the specific information is not in the sections, say so clearly
  and suggest what related information IS available."""

    user = f"""Document sections:

{context_str}

---

Question: {query}

Answer:"""

    client = Groq(api_key=GROQ_API_KEY)
    chat = groq_call_with_retries(lambda: client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user}
        ],
        max_tokens=1500,
        temperature=0.15
    ))
    context_chunks = [{"chunk": i+1, "score": round(s, 4), "content": c[:500]}
                      for i, (c, s) in enumerate(results)]
    return chat.choices[0].message.content, context_chunks


# ══════════════════════════════════════════════════════════════
#  CALCULATOR AGENT — Safe Math Tools
# ══════════════════════════════════════════════════════════════

# Allowed names in math expressions
SAFE_MATH_NS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "exp": math.exp, "abs": abs, "round": round,
    "floor": math.floor, "ceil": math.ceil,
    "pi": math.pi, "e": math.e,
    "pow": math.pow, "factorial": math.factorial,
    "gcd": math.gcd, "min": min, "max": max, "sum": sum,
}

_ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call,
    ast.Constant, ast.Name, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
    ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
    ast.List, ast.Tuple,
)

def _eval_ast(node):
    """Recursively evaluate a safe AST node."""
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}")
        return node.value
    if isinstance(node, ast.BinOp):
        op = ops.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        l, r = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(r) > 300:
            raise ValueError("Exponent too large")
        return op(l, r)
    if isinstance(node, ast.UnaryOp):
        op = ops.get(type(node.op))
        return op(_eval_ast(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only named functions allowed")
        fn = SAFE_MATH_NS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unknown function: {node.func.id}")
        args = [_eval_ast(a) for a in node.args]
        return fn(*args)
    if isinstance(node, ast.Name):
        val = SAFE_MATH_NS.get(node.id)
        if val is None:
            raise ValueError(f"Unknown name: {node.id}")
        return val
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast(e) for e in node.elts]
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")

def tool_calc(expr: str) -> str:
    """Safely evaluate a math expression string."""
    try:
        expr = expr.strip().strip('"\'')
        tree = ast.parse(expr, mode="eval")
        # Walk tree and reject unsupported node types
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_AST):
                raise ValueError(f"Forbidden node: {type(node).__name__}")
        result = _eval_ast(tree.body)
        if isinstance(result, float):
            if result != result:         # NaN
                return "Error: result is NaN"
            if abs(result) == float('inf'):
                return "Error: result is infinite"
            # Format: drop trailing .0 for whole numbers
            if result == int(result) and abs(result) < 1e15:
                return str(int(result))
            return f"{result:.8g}"
        if isinstance(result, int):
            return str(result)
        return str(result)
    except Exception as ex:
        return f"Error: {ex}"

def tool_allocate(total_str: str, parts_str: str) -> str:
    """
    Distribute total proportionally.
    parts_str format: "Label1:weight1, Label2:weight2, ..."
    Weights can be percentages (sum to ~100) or ratios (any positive values).
    """
    try:
        total = float(total_str.strip().replace(',', ''))
        parts = {}
        for segment in parts_str.split(','):
            segment = segment.strip()
            if ':' not in segment:
                continue
            label, wt = segment.rsplit(':', 1)
            parts[label.strip()] = float(wt.strip())
        if not parts:
            return "Error: no valid label:weight pairs found"
        total_w = sum(parts.values())
        rows = []
        running = 0.0
        for label, wt in parts.items():
            allocated = round(total * (wt / total_w), 2)
            running  += allocated
            pct       = round((wt / total_w) * 100, 2)
            rows.append(f"{label}: {allocated:,.2f} ({pct}%)")
        # Fix rounding drift on last item
        drift = round(total - running, 2)
        if drift and rows:
            rows[-1] += f" [adj {drift:+.2f}]"
        return " | ".join(rows) + f" | Total: {total:,.2f}"
    except Exception as ex:
        return f"Error: {ex}"

def tool_stats(nums_str: str) -> str:
    """Return descriptive statistics for a comma-separated list of numbers."""
    try:
        nums_str = nums_str.strip().strip('"\'[]')
        nums = [float(x.strip()) for x in nums_str.split(',') if x.strip()]
        if not nums:
            return "Error: empty list"
        parts = [
            f"count: {len(nums)}",
            f"sum: {sum(nums):.6g}",
            f"mean: {statistics.mean(nums):.6g}",
            f"median: {statistics.median(nums):.6g}",
            f"min: {min(nums):.6g}",
            f"max: {max(nums):.6g}",
        ]
        if len(nums) >= 2:
            parts.append(f"std: {statistics.stdev(nums):.6g}")
        return " | ".join(parts)
    except Exception as ex:
        return f"Error: {ex}"

def execute_tool(action_str: str) -> str:
    """Parse a tool call string and execute the matching tool."""
    s = action_str.strip().rstrip('.,;')

    # calc("expr") or calc(expr)
    m = re.match(r'calc\s*\(\s*(.*)\s*\)\s*$', s, re.DOTALL)
    if m:
        return tool_calc(m.group(1))

    # allocate(total, "parts") or allocate(total, parts)
    m = re.match(r'allocate\s*\(\s*([^,]+?)\s*,\s*["\']?(.*?)["\']?\s*\)\s*$', s, re.DOTALL)
    if m:
        return tool_allocate(m.group(1), m.group(2))

    # stats("nums") or stats(nums)
    m = re.match(r'stats\s*\(\s*["\']?(.*?)["\']?\s*\)\s*$', s, re.DOTALL)
    if m:
        return tool_stats(m.group(1))

    return f"Unknown tool: {s[:120]}"


# ══════════════════════════════════════════════════════════════
#  CALCULATOR AGENT — ReAct Loop
# ══════════════════════════════════════════════════════════════

CALC_SYSTEM = """You are a precise mathematical reasoning agent that solves problems step-by-step using tools.

Available tools:
  calc("expression")
      Evaluates math. Supports: +, -, *, /, **, %, sqrt(), sin(), cos(), tan(),
      log(), log10(), log2(), exp(), abs(), round(), floor(), ceil(),
      factorial(), pow(), pi, e.
      Examples:
        calc("sqrt(144)")           → 12
        calc("(1 + 0.01)**120")     → compound growth factor
        calc("50000 * 1.3382")      → final amount

  allocate(total, "Label1:weight, Label2:weight, ...")
      Distributes total proportionally by weights (%, ratios, or any positive number).
      Examples:
        allocate(15000, "Reinvest:40, Savings:35, Expenses:25")
        allocate(100000, "Engineering:3, Marketing:2, HR:1")

  stats("n1, n2, n3, ...")
      Returns count, sum, mean, median, min, max, std for a list.
      Example:
        stats("12, 45, 78, 23, 56")

FORMAT — follow this EXACTLY, one step at a time:
THOUGHT: <what you need to compute and why>
ACTION: tool_name(arguments)

After the system inserts the OBSERVATION, continue with more THOUGHT/ACTION pairs until all values are known.
When done, write:
FINAL: <clear, complete answer with all computed values and explanations>

Rules:
- One ACTION per response block
- Always use a tool for any arithmetic — never compute mentally
- Show full working in THOUGHT
- End with FINAL once all calculations are complete"""


def run_calc_agent(problem: str, max_iters: int = 10) -> dict:
    """Run the ReAct agent loop: Reason → Act → Observe → repeat → Final."""
    client   = Groq(api_key=GROQ_API_KEY)
    messages = [
        {"role": "system", "content": CALC_SYSTEM},
        {"role": "user",   "content": f"Solve this problem step by step:\n\n{problem}"}
    ]
    steps        = []
    final_answer = None

    for iteration in range(max_iters):
        print(f"  [CalcAgent] iter={iteration+1}")
        try:
            resp = groq_call_with_retries(lambda: client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_tokens=600,
                temperature=0.05,
                stop=["OBSERVATION:"],   # halt so we can inject real result
            ))
        except Exception as ex:
            return {"steps": steps, "final": f"LLM error: {ex}", "iterations": len(steps)}

        text        = resp.choices[0].message.content.strip()
        finish_why  = resp.choices[0].finish_reason
        print(f"  [CalcAgent] finish_reason={finish_why}, text_len={len(text)}")
        print(f"  [CalcAgent] raw:\n{text[:400]}")

        # ── Check for FINAL ────────────────────────────────────────
        final_m = re.search(r'FINAL:\s*(.+)', text, re.DOTALL | re.IGNORECASE)
        if final_m:
            final_answer = final_m.group(1).strip()
            # Capture any accompanying THOUGHT
            t_m = re.search(r'THOUGHT:\s*(.+?)(?=ACTION:|FINAL:|$)', text, re.DOTALL | re.IGNORECASE)
            if t_m:
                t = t_m.group(1).strip()
                if t:
                    steps.append({"thought": t, "action": None, "observation": None, "iteration": iteration + 1})
            break

        # ── Parse THOUGHT + ACTION ─────────────────────────────────
        t_m = re.search(r'THOUGHT:\s*(.+?)(?=ACTION:|FINAL:|$)', text, re.DOTALL | re.IGNORECASE)
        a_m = re.search(r'ACTION:\s*(.+?)(?=THOUGHT:|FINAL:|$)',  text, re.DOTALL | re.IGNORECASE)

        thought = t_m.group(1).strip() if t_m else text.strip()
        action  = a_m.group(1).strip() if a_m else ""

        if not action:
            # LLM didn't follow format — treat whole text as final
            final_answer = text
            break

        # ── Execute tool ───────────────────────────────────────────
        observation = execute_tool(action)
        print(f"  [CalcAgent] action={action!r} → obs={observation!r}")

        steps.append({
            "thought":     thought,
            "action":      action,
            "observation": observation,
            "iteration":   iteration + 1
        })

        # ── Inject observation and continue ────────────────────────
        messages.append({"role": "assistant", "content": text})
        messages.append({
            "role": "user",
            "content": f"OBSERVATION: {observation}\n\nContinue."
        })

    if not final_answer:
        final_answer = "Agent reached iteration limit without a final answer."

    return {
        "steps":      steps,
        "final":      final_answer,
        "iterations": len(steps),
    }


# ══════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    print("\n--- /upload called ---")
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "Empty filename"}), 400
        ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
        if ext not in ALLOWED_EXT:
            return jsonify({"error": f"Unsupported .{ext} — use PDF, TXT or DOCX"}), 400

        filename = secure_filename(f.filename)
        path     = os.path.join(UPLOAD_FOLDER, filename)
        f.save(path)
        print(f"  saved: {os.path.getsize(path)} bytes")

        store["chunks"] = []; store["bm25"] = None
        store["filename"] = None; store["full_text"] = ""
        store["page_map"] = []
        gc.collect()

        text, page_map = load_document(path, ext)
        print(f"  chars: {len(text)}, pages: {len(page_map)}")

        if not text.strip():
            return jsonify({"error": "Could not extract text. PDF may be scanned/image-based. Try a text-based PDF or TXT."}), 400

        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
        if ascii_ratio < 0.4:
            return jsonify({"error": "PDF text appears garbled/encoded. Please use a text-based PDF or TXT file."}), 400

        chunks = split_text(text)
        if not chunks:
            return jsonify({"error": "Document too short"}), 400

        bm25 = BM25Index(chunks)
        store["chunks"]    = chunks
        store["filename"]  = filename
        store["bm25"]      = bm25
        store["full_text"] = text
        store["page_map"]  = page_map

        return jsonify({
            "message":  f"'{filename}' ready! {len(chunks)} chunks, {len(page_map)} pages indexed.",
            "chunks":   len(chunks),
            "chars":    len(text),
            "pages":    len(page_map),
            "filename": filename,
            "capped":   False
        })

    except MemoryError:
        gc.collect()
        return jsonify({"error": "File too large. Try a smaller document."}), 500
    except groq.RateLimitError as e:
        traceback.print_exc()
        return jsonify({"error": "Rate limit exceeded. Try again shortly."}), 429
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    print("\n--- /ask called ---")
    try:
        if store["bm25"] is None:
            return jsonify({"error": "No document uploaded yet."}), 400
        data  = request.get_json(silent=True) or {}
        query = data.get("query", "").strip()
        if not query:
            return jsonify({"error": "Empty question"}), 400

        print(f"  query: {query}")
        t0    = time.time()
        broad = is_broad_question(query)
        print(f"  mode: {'FULL-DOC' if broad else 'RETRIEVAL'}")

        if broad:
            answer, ctx = answer_full_doc(query, store["full_text"], store["page_map"])
        else:
            results = store["bm25"].search(query, top_k=TOP_K)
            answer, ctx = answer_retrieval(query, results)

        elapsed = round(time.time() - t0, 2)
        print(f"  done in {elapsed}s")
        return jsonify({
            "query":    query,
            "answer":   answer,
            "context":  ctx,
            "elapsed":  elapsed,
            "document": store["filename"],
            "mode":     "full-doc" if broad else "retrieval"
        })

    except groq.RateLimitError as e:
        traceback.print_exc()
        return jsonify({"error": "Rate limit exceeded. Try again shortly."}), 429
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/calculate", methods=["POST"])
def calculate():
    """Agentic calculator endpoint — runs the ReAct loop."""
    print("\n--- /calculate called ---")
    try:
        data    = request.get_json(silent=True) or {}
        problem = data.get("problem", "").strip()
        if not problem:
            return jsonify({"error": "Empty problem"}), 400

        print(f"  problem: {problem[:120]}")
        t0     = time.time()
        result = run_calc_agent(problem)
        result["elapsed"] = round(time.time() - t0, 2)
        print(f"  done in {result['elapsed']}s, iters={result['iterations']}")
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/status")
def status():
    return jsonify({
        "document": store["filename"],
        "chunks":   len(store["chunks"]),
        "pages":    len(store["page_map"]),
        "ready":    store["bm25"] is not None
    })


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  DocMind + CalcAgent — Full Stack v7")
    print(f"  Static : {STATIC_DIR}")
    print("  Open   : http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=False, port=5000)
