# Ask your PDFs: RAG chatbot with Groq, LangChain, FAISS and Streamlit

Upload PDFs, ask questions, and get answers grounded in your documents, with the
file name and page number for every source.

```
PDF -> text (PyPDF) -> chunks -> embeddings (Sentence Transformers) -> FAISS
Question -> FAISS finds the best chunks -> Groq (gpt-oss-120b) writes the answer
```

## Folder structure

```
rag-pdf-chatbot/
├── app.py                  Streamlit interface (run this file)
├── requirements.txt        Python packages to install
├── .env.example            Template for your API key (safe to share)
├── .env                    YOUR real key (you create it; never shared)
├── .gitignore              Tells Git to ignore .env, venv, caches
├── README.md               This guide
├── .streamlit/
│   └── config.toml         Colours, upload limit, privacy settings
├── .vscode/
│   └── settings.json       Makes VS Code use the project's virtual environment
├── src/
│   ├── __init__.py         Marks src as a Python package
│   ├── config.py           All settings + loads .env
│   ├── pdf_loader.py       Extracts text from PDFs, handles bad files
│   ├── vector_store.py     Chunking, embeddings, FAISS index
│   ├── llm_utils.py        Token counting, history trimming, API error messages
│   └── rag_chain.py        Retrieval, prompt, Groq call (LangChain)
└── tests/
    ├── __init__.py
    └── test_offline.py     Automated tests (no internet or API key needed)
```

## What each file does

| File | Purpose |
|---|---|
| `app.py` | The web page. Handles uploads, the Index button, the chat box, streaming answers and source display. |
| `src/config.py` | Model name, chunk size, token limits, `get_api_key()`. Loads `.env` with python-dotenv. Also sets two Windows-safe options (see Troubleshooting). |
| `src/pdf_loader.py` | Reads each PDF page with PyPDF. Reports password-protected, corrupt, scanned (no text) and empty PDFs instead of crashing. |
| `src/vector_store.py` | Splits text into 1000-character chunks (200 overlap), embeds them with `all-MiniLM-L6-v2`, stores them in FAISS. |
| `src/llm_utils.py` | `count_tokens` and the "keep the newest messages that fit" logic from your notebook, plus friendly messages for invalid key, rate limit and connection errors. |
| `src/rag_chain.py` | Searches FAISS, builds the prompt (rules + context + chat history + question) and streams the answer from Groq. |
| `.env.example` | Shows the variable name `GROQ_API_KEY` with a placeholder. |
| `.gitignore` | Keeps `.env` and `venv/` out of Git. |
| `.streamlit/config.toml` | Theme and settings, loaded automatically by Streamlit. |
| `tests/test_offline.py` | 19 tests for PDF reading, chunking, FAISS, token trimming and error messages. |

What was reused from your notebook: the Groq model, the system-prompt idea,
`count_tokens`, `MAX_CONTEXT_TOKENS`, `MAX_RESPONSE_TOKENS` and the
newest-messages-first trimming loop. Gradio and Colab's `userdata` are replaced
by Streamlit and `.env`.

## Setup on Windows (VS Code + PowerShell)

**Requirements:** Python **3.10, 3.11 or 3.12** (64-bit) from python.org. During
install, tick "Add python.exe to PATH". Python 3.13+ may lack some wheels.
You also need about 3 GB free disk space (PyTorch is large) and internet for the first run.

1. **Open the folder in VS Code:** File > Open Folder > choose `rag-pdf-chatbot`.
2. **Open a terminal:** Terminal > New Terminal (make sure it is PowerShell).
3. **Check Python:**
   ```powershell
   python --version
   ```
4. **Create the virtual environment:**
   ```powershell
   python -m venv venv
   ```
5. **Activate it:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   Your prompt now starts with `(venv)`. If PowerShell says "running scripts is
   disabled", run this once, then activate again:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
   (Command Prompt alternative: `venv\Scripts\activate.bat`.)
6. **Install dependencies** (the first install takes several minutes):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. **Add your API key:**
   ```powershell
   Copy-Item .env.example .env
   code .env
   ```
   Replace `your_groq_api_key_here` with your key from https://console.groq.com/keys
   and save. No quotes, no spaces:
   ```
   GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
   ```
8. **Pick the interpreter in VS Code (optional):** Ctrl+Shift+P > "Python: Select
   Interpreter" > choose the one inside `.\venv`.

## Run the app

With `(venv)` active:

```powershell
streamlit run app.py
```

Your browser opens at **http://localhost:8501**. If it does not, paste that
address into Chrome or Edge. Stop the app with **Ctrl+C** in the terminal.

## Using the chatbot

1. In the sidebar, click **Upload PDFs** and pick one or more files.
2. Click **Index documents**. The first run downloads the embedding model
   (about 90 MB), so wait for "Documents indexed".
3. Type a question in the chat box, or click a suggested question.
4. Read the answer. The amber chips show the file and page it came from;
   **Show retrieved passages** shows the exact text FAISS found.
5. Ask follow-up questions; earlier messages are remembered within the token budget.
6. **Clear chat** resets the conversation. **Remove PDFs** also removes the index.
   Upload different files and click **Index documents** again to switch documents.

## Testing

**Automated tests** (no internet or key needed):

```powershell
python -m unittest discover -s tests -v
```
Expected ending: `Ran 19 tests ... OK`.

**Manual checklist:**

| Test | Expected result |
|---|---|
| Start the app with the placeholder key in `.env` | Red message explaining how to set the key |
| Put a wrong key (e.g. `gsk_wrong`) in `.env`, ask a question | "Your Groq API key was rejected..." |
| Index a normal text PDF | Green box with files, pages, chunks |
| Index a scanned or blank PDF | Warning: "no extractable text" |
| Upload a renamed non-PDF (e.g. `.txt` renamed to `.pdf`) | Warning: "not a valid or readable PDF" |
| Ask something that is in the PDF | Correct answer with page chips |
| Ask something that is NOT in the PDF | "I couldn't find that in the uploaded documents." |
| Ask a follow-up ("Explain that in simpler words") | Answer uses the previous reply |
| Turn off Wi-Fi, ask a question | "Could not reach Groq..." |

## Troubleshooting

- **`OMP: Error #15` crash:** already prevented in `config.py` with `KMP_DUPLICATE_LIB_OK`.
- **`pip install` fails on faiss-cpu or torch:** use Python 3.10-3.12 (64-bit) and recreate the venv.
- **Embedding model will not download:** check your internet or proxy; the download is needed once.
- **Changed `.env` but nothing changed:** stop Streamlit (Ctrl+C) and run it again.
- **Answers are cut off:** raise `MAX_RESPONSE_TOKENS` in `src/config.py`.
- **Scanned PDFs:** they contain images, not text. They need OCR, which is not included.

## Security

The API key lives only in `.env`, which `.gitignore` excludes from Git. Never paste
your key into code, screenshots or chat. If a key is ever exposed, delete it in the
Groq console and create a new one.
