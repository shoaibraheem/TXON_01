# TXON_01 — Basic Prompting & Text Summarizer API

**TXON AI Engineer Internship | Level-01 Beginner | Week 01 — Task 01**

A beginner-friendly Python script that takes text from the console or a `.txt` file and uses an AI API (OpenAI or free Hugging Face) to generate a clean summary with **3 bullet-point takeaways**. If no API key is provided, it automatically runs in a free **Offline Mode** so the demo always works.

**Author:** Shoaib Raheem — [github.com/shoaibraheem](https://github.com/shoaibraheem)

---

## What This Project Does

1. Takes input text (console paste, `.txt` file, or built-in sample article)
2. Builds a **system prompt** + **user prompt** (basic prompting)
3. Calls an AI API (OpenAI → Hugging Face → Offline fallback)
4. Prints a formatted summary in the terminal
5. Saves the result to `output/summary.txt`

## Prompt Structure (for LinkedIn demo explanation)

**System prompt** — defines the assistant's role:
> You are a helpful AI assistant that summarizes text clearly and concisely. Always respond with a short summary paragraph followed by exactly 3 bullet points.

**User prompt** — defines the task + provides the text:
> Summarize the following text. 1) Write a short summary paragraph (2-3 sentences). 2) Then write exactly 3 bullet-point takeaways, each starting with "- ". 3) Keep the language simple and clear. Text to summarize: """ ... """

**Code flow:** `get_user_input()` → `build_user_prompt()` → `summarize_text()` (tries OpenAI, then Hugging Face, then offline extractive summary) → `format_and_save()` (prints + saves to `output/summary.txt`).

## Tech Stack

- Python 3.10+
- OpenAI API / Hugging Face Inference API (free tier)
- Basic File I/O, `requests`, `python-dotenv`

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/shoaibraheem/TXON_01.git
cd TXON_01
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Add an API key
Copy `.env.example` to `.env` and add **one** key:

- **Hugging Face (free):** https://huggingface.co/settings/tokens → create a token → `HF_API_KEY=hf_...`
- **OpenAI (paid):** https://platform.openai.com/api-keys → `OPENAI_API_KEY=sk-...`

> No key? No problem — the script runs in Offline Mode automatically.

## How to Run

**Interactive menu (best for demo video):**
```bash
python main.py
```
Then choose: `1` = paste text, `2` = load a `.txt` file, `3` = built-in sample article.

**Summarize a file directly:**
```bash
python main.py --file sample_article.txt
```

**Summarize text directly:**
```bash
python main.py --text "Your long paragraph here..."
```

Output is printed in the terminal and saved to `output/summary.txt`.

## Example Output

```
============================================================
TXON_01 - TEXT SUMMARIZER RESULT
============================================================

Method used: Offline Mode (no API key needed)

--- ORIGINAL TEXT ---
Artificial Intelligence is transforming healthcare...

--- SUMMARY + 3 BULLET TAKEAWAYS ---
Artificial Intelligence is transforming healthcare around the world.
Hospitals now use AI systems to help doctors detect diseases earlier
and more accurately.

Key Takeaways:
- Artificial Intelligence is transforming healthcare around the world.
- Hospitals now use AI systems to help doctors detect diseases earlier and more accurately.
- With proper use, Artificial Intelligence can save time, reduce costs, and improve patient outcomes in modern hospitals.
```

## Project Files

| File | Purpose |
|---|---|
| `main.py` | Main summarizer script (prompts, API calls, file I/O) |
| `sample_article.txt` | Sample article about AI in Healthcare for quick testing |
| `requirements.txt` | Python dependencies |
| `.env.example` | Example API key configuration |
| `output/summary.txt` | Generated summary (created when you run the script) |

## Submission Checklist (TXON)

- [x] Python script connected to OpenAI / Hugging Face API
- [x] System + user prompts for 3-bullet summaries
- [x] Console + `.txt` file input handling
- [x] Formatted terminal output + saved output file
- [x] GitHub repository: **TXON_01**
- [ ] LinkedIn demo video tagging TXON (record after running `python main.py`)

---

*Completed as part of the TXON AI Engineer Internship (Level-01 Beginner Track).*
