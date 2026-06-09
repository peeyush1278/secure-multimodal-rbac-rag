# Enterprise Secure RAG System (Multimodal & RBAC)

An enterprise-grade Retrieval-Augmented Generation (RAG) system implementing **layout-aware document parsing** and dynamic **Role-Based Access Control (RBAC)** vector filtering.

Built using **Streamlit** (interactive dashboard), **Qdrant** (in-memory payload-filtered vector store), and the **Google GenAI SDK** (Gemini 2.5 Flash & text-embedding-004).

---

## 🏗️ System Design & Architecture

```text
  ┌────────────────────────────────────────────────────────┐
  │                   Streamlit UI (app_ui.py)             │
  │  - User selects Active Role (Guest/Analyst/Manager/Admin)│
  │  - Uploader classifies documents under access levels   │
  └───────────────────────────┬────────────────────────────┘
                              │
            ┌─────────────────┴─────────────────┐
            ▼ (Document Ingestion)              ▼ (User Question & Role)
   ┌─────────────────┐                 ┌─────────────────┐
   │  pypdf parser   │                 │  Gemini Embed   │ ◄── Embeds user query
   └────────┬────────┘                 └────────┬────────┘     (text-embedding-004)
            │                                   │
            ▼                                   ▼
   ┌─────────────────┐                 ┌─────────────────┐
   │ Gemini Flash LLM│ ◄── Semantic    │  Qdrant Search  │ ◄── Matches vector search
   │  (Clean Markup) │     page parser └────────┬────────┘     and applies RBAC
   └────────┬────────┘                          │              MatchAny filter
            │                                   │
            ▼                                   ▼
   ┌─────────────────┐                 ┌─────────────────┐
   │  Gemini Embed   │ ◄── Generates   │   Retrieved     │ ◄── Blocks chunks above
   │ (text-embed-004)│     768-D vector│    Contexts     │     user clearance level
   └────────┬────────┘                 └────────┬────────┘
            │                                   │
            ▼                                   ▼
   ┌─────────────────┐                 ┌─────────────────┐
   │  Qdrant In-Mem  │ ◄── Stores payload│ Gemini Flash LLM│ ◄── Synthesizes final
   │  (:memory:)     │     with role tags└──────┬─────────┘     verified answer
   └─────────────────┘                          │
                                                ▼
                                       [ Display to User ]
```

### Access Control Filter Rules:
*   **Guest** has access to: `Guest` documents only.
*   **Analyst** has access to: `Guest` and `Analyst` documents.
*   **Manager** has access to: `Guest`, `Analyst`, and `Manager` documents.
*   **Admin** has access to: `Guest`, `Analyst`, `Manager`, and `Admin` documents.

---

## 📁 Directory Structure

```text
multimodal_rbac_rag/
├── config.py          # Configuration and role permissions definitions
├── rag_engine.py      # Core RAG, parser, Qdrant lookup, and LLM synthesis
├── app_ui.py          # Streamlit user interface dashboard
├── test_rag.py        # Command-line integration test suite
├── requirements.txt   # Python dependency specifications
└── README.md          # Project guide
```

---

## 🚀 Getting Started

### 1. Installation

Activate your virtual environment and install the dependencies:

```bash
# Activate your existing venv (if not already active)
..\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

Ensure you have your Gemini API Key available. You can either copy your existing `.env` file from the `devsecops_pr_reviewer` folder into this directory, or create a new one:

```ini
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## 🧪 Testing and Running

### A. Run the Integration Tests (Command Line)

To verify that the database vector search blocks unauthorized roles and yields correct records to cleared roles, run:

```bash
python test_rag.py
```

### B. Run the Interactive Dashboard (Streamlit Web Interface)

To launch the local web server and test document uploading and querying:

```bash
streamlit run app_ui.py
```

This will automatically open your web browser to `http://localhost:8501`.

---

## ☁️ Deployment on Hugging Face Spaces (100% Free)

You can host this secure RAG demo online for free using Hugging Face Spaces:
1.  Log in to [Hugging Face](https://huggingface.co/) and create a new **Space**.
2.  Select **Streamlit** as the SDK.
3.  Upload the files in this directory (`app_ui.py`, `rag_engine.py`, `config.py`, `requirements.txt`).
4.  Navigate to your Space **Settings**, go to **Variables and secrets**, and add your `GEMINI_API_KEY` as a new Secret.
5.  Your Space will automatically build and serve the app securely to the public!
