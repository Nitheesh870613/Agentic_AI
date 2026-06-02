# 📄 Document QA Bot

A Retrieval-Augmented Generation (RAG) system that answers questions from uploaded documents using TF-IDF embeddings, FAISS vector search, and an LLM.

## 🧠 How It Works

1. Upload a document (PDF, TXT, DOCX)
2. Text is split into overlapping chunks
3. Chunks are embedded using TF-IDF vectorization
4. Queries are matched to relevant chunks via FAISS
5. Retrieved context is sent to an LLM (Groq/LLaMA) for a final answer

## 🗂️ Project Structure
AGENTIC_AI/
├── doc_qa_app/
│   ├── static/
│   │   └── index.html
│   ├── uploads/
│   └── app.py
├── venv/
├── cloud_computing_notes.txt
├── doc_qa_bot.py
└── qa_session_log.txt
├── .env                
├── .env.example       
├── .gitignore         
├── requirements.txt    
└── README.md  
## 🚀 Setup & Run

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your Groq API key
```

**4. Run the Flask app**
```bash
python app.py
```

**5. Or run the CLI bot**
```bash
python doc_qa_bot.py
```

## 🔑 API Keys

- Get a free Groq API key at: https://console.groq.com

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **Embeddings:** TF-IDF (custom implementation)
- **Vector DB:** FAISS
- **LLM:** LLaMA 3.1 via Groq API
- **Frontend:** HTML/CSS/JS