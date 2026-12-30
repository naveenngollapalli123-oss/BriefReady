# BriefReady

**Clarity Before Commitment.**

BriefReady is a full-stack hackathon web app that helps freelancers turn vague client project requests into structured, editable, evidence-backed project briefs.

Built for the **HackTheFuture Hackathon** using:
- **Frontend:** HTML, CSS, and vanilla JavaScript (served directly by FastAPI)
- **Backend:** Python with FastAPI
- **AI:** Google Gemini API via the official `google-genai` Python SDK (API key kept strictly on the backend)
- **Data exchange:** JSON (no database or login required for the MVP)

---

## Key Features

- **CONFIRMED / UNCLEAR / MISSING breakdown** — clearly separates explicit requirements, vague/ambiguous wording, and unmentioned decisions.
- **Explicitly Rejected / Out of Scope** — kept strictly separate from missing information.
- **Verbatim Quote Verification** — the backend deterministically checks every evidence quote against the original client request. Unverified "confirmed" claims are automatically downgraded and flagged rather than trusted blindly.
- **Original Request Highlighter** — click any quote in the analysis to highlight and scroll to the exact text inside the client's original request.
- **Editable Project Brief** — built from confirmed information only, marking unresolved details as `"To be confirmed"`. Switch between **Edit** and **Preview**, reset changes, or copy a clean formatted brief.
- **Deliverables Checklist & Prioritised Client Questions** — interactive checklist and ready-to-send questions sorted High → Medium → Low.
- **Honest Setup State** — no fake AI results. If `GEMINI_API_KEY` is not set yet, BriefReady displays clear setup instructions.

---

## Project Structure

```text
BriefReady/
├── backend/
│   ├── __init__.py
│   ├── main.py             # FastAPI app, /api/health, /api/analyse, static frontend hosting
│   ├── config.py           # Loads .env settings safely on the backend
│   ├── schemas.py          # Pydantic request, Gemini output, and response models
│   ├── gemini_service.py   # Real Google Gemini API integration (google-genai)
│   └── validator.py        # Deterministic quote verification & output validation
├── frontend/
│   ├── index.html          # Semantic, accessible single-page app
│   ├── styles.css          # Modern SaaS UI (white/light, navy & subtle blue)
│   └── app.js              # API calls, safe DOM rendering, editing & clipboard copy
├── tests/
│   └── test_backend.py     # Unit tests for config, schemas, quote verification & routes
├── .env.example            # Template for backend environment variables
├── .gitignore              # Ignores .env, venv/, __pycache__/, etc.
├── requirements.txt        # Python dependencies
└── README.md               # This guide
```

---

## Beginner-Friendly Setup on Windows

### Step 1: Install Python (if not installed yet)

Check if Python is installed by opening **PowerShell** and running:

```powershell
python --version
```

If Windows prints an error or opens the Microsoft Store, install Python 3.11 or newer:
- Download from https://www.python.org/downloads/windows/
- **Important:** During installation, check the box **"Add python.exe to PATH"**.
- Close and reopen PowerShell after installing, then run `python --version` again.

---

### Step 2: Open the Project Folder & Create a Virtual Environment

In PowerShell:

```powershell
cd C:\Users\navee\Desktop\BriefReady
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

> **If PowerShell says script execution is disabled**, run this once and try activating again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

You should now see `(venv)` at the start of your prompt.

---

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

---

### Step 4: Configure Your Gemini API Key (Backend Only)

1. Copy `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
3. Open `.env` in VS Code or Notepad and replace `your_gemini_api_key_here` with your real key:

   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

4. Save the file. (`.env` is listed in `.gitignore`, so it will never be committed to Git.)

> You can also start the app *before* adding a key — BriefReady will run normally and show a helpful **"API setup required"** notice instead of fake data.

---

### Step 5: Run BriefReady

With `(venv)` active, run:

```powershell
uvicorn backend.main:app --reload
```

Open your browser and visit:

- **App:** http://127.0.0.1:8000
- **API Docs (interactive):** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/health

Press `Ctrl + C` in PowerShell to stop the server.

---

## Running Backend Tests

With `(venv)` active:

```powershell
python -m unittest discover -s tests -v
```

*(Optional: to also run the FastAPI route test using `TestClient`, install `httpx` with `pip install httpx`.)*

---

## Troubleshooting

- **`uvicorn` is not recognized:** Make sure your virtual environment is active (`.\venv\Scripts\Activate.ps1`) and you ran `pip install -r requirements.txt`.
- **Status pill says "API setup required":** Confirm `.env` exists directly inside `BriefReady\`, contains a valid `GEMINI_API_KEY=...`, and restart the server.
- **Model not found error (404):** Update `GEMINI_MODEL` in `.env` to a model enabled for your API key in Google AI Studio (for example, `gemini-3.8-flash`).
