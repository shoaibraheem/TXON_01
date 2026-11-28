"""
TXON_01 - Basic Prompting & Text Summarizer API
TXON AI Engineer Internship | Level-01 Beginner | Week 01 Task 01

What this script does:
- Takes text from the console, a .txt file, or a built-in sample article
- Sends it to an AI API (OpenAI or free Hugging Face) using a system + user prompt
- Prints a clean summary with 3 bullet-point takeaways
- Saves the result to output/summary.txt

If no API key is set, the script automatically uses a free OFFLINE mode
(extractive summarization with word-frequency scoring) so it always runs
for demo purposes without any paid key.

Author: Shoaib Raheem (shoaibraheem)
"""

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

# Optional: load API keys from a .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # .env support is optional; environment variables still work


# ---------------------------------------------------------------------------
# 1) PROMPTS  (the core learning objective of this task)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful AI assistant that summarizes text clearly and concisely. "
    "Always respond with a short summary paragraph followed by exactly 3 bullet points."
)

USER_PROMPT_TEMPLATE = """Summarize the following text.

Instructions:
1. Write a short summary paragraph (2-3 sentences).
2. Then write exactly 3 bullet-point takeaways, each starting with "- ".
3. Keep the language simple and clear.

Text to summarize:
\"\"\"
{text}
\"\"\"
"""


def build_user_prompt(text: str) -> str:
    """Build the user prompt from the template above."""
    return USER_PROMPT_TEMPLATE.format(text=text.strip())


# ---------------------------------------------------------------------------
# 2) INPUT HANDLING  (console / .txt file / sample)
# ---------------------------------------------------------------------------

SAMPLE_ARTICLE = """
Artificial Intelligence is transforming healthcare around the world. Hospitals now use
AI systems to help doctors detect diseases earlier and more accurately. For example,
AI can analyze medical images such as X-rays and MRI scans to find signs of cancer
that might be missed by the human eye. AI also helps hospitals manage patient data,
predict which patients are at higher risk, and reduce waiting times. In addition,
AI-powered chatbots can answer basic patient questions and remind patients to take
their medicines on time. However, doctors still make the final decisions, because
AI is a support tool, not a replacement for medical experts. With proper use,
Artificial Intelligence can save time, reduce costs, and improve patient outcomes
in modern hospitals.
""".strip()


def read_text_from_file(path: str) -> str:
    """Read text from a local .txt file."""
    file_path = Path(path)
    if not file_path.exists():
        print(f"Error: File not found: {path}")
        sys.exit(1)
    return file_path.read_text(encoding="utf-8").strip()


def get_user_input() -> str:
    """Ask the user how they want to provide text."""
    print("\nHow do you want to provide the text?")
    print("  1) Type / paste text in the console")
    print("  2) Load text from a .txt file")
    print("  3) Use the built-in sample article (best for quick demo)")

    choice = input("\nEnter your choice (1, 2, or 3): ").strip()

    if choice == "1":
        print("\nPaste your text below. Press Enter on an empty line when done:")
        lines = []
        while True:
            line = input()
            if line.strip() == "":
                break
            lines.append(line)
        text = "\n".join(lines).strip()
        if not text:
            print("No text entered. Exiting.")
            sys.exit(1)
        return text

    if choice == "2":
        path = input("Enter the path to your .txt file (e.g. sample_article.txt): ").strip()
        return read_text_from_file(path)

    if choice == "3":
        print("\nUsing built-in sample article about AI in Healthcare...")
        return SAMPLE_ARTICLE

    print("Invalid choice. Please run again and enter 1, 2, or 3.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 3) AI API CALLS  (OpenAI / Hugging Face) + OFFLINE FALLBACK
# ---------------------------------------------------------------------------

def summarize_with_openai(text: str) -> str | None:
    """Try OpenAI API. Returns None if no key or on failure."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        print("[OpenAI] 'openai' package not installed. Run: pip install openai")
        return None

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(text)},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[OpenAI] API call failed: {e}")
        return None


def summarize_with_huggingface(text: str) -> str | None:
    """Try free Hugging Face Inference API. Returns None if no key or on failure."""
    api_key = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")
    if not api_key:
        return None
    try:
        import requests
    except ImportError:
        print("[Hugging Face] 'requests' package not installed. Run: pip install requests")
        return None

    model = os.getenv("HF_MODEL", "facebook/bart-large-cnn")
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {api_key}"}
    # Hugging Face summarization models accept raw text; keep it under limits
    payload = {"inputs": text[:3000], "parameters": {"max_length": 130, "min_length": 30}}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data and "summary_text" in data[0]:
            summary = data[0]["summary_text"].strip()
            bullets = make_bullets_from_text(summary, text)
            return f"{summary}\n\nKey Takeaways:\n{bullets}"
        print(f"[Hugging Face] Unexpected response: {data}")
        return None
    except Exception as e:
        print(f"[Hugging Face] API call failed: {e}")
        return None


STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while",
    "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "once", "here", "there", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "can", "will", "just", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "it", "its", "this", "that", "these", "those", "as", "also", "their",
}


def split_sentences(text: str) -> list[str]:
    """Split text into sentences (simple, beginner-friendly)."""
    text = re.sub(r"\s+", " ", text.strip())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def make_bullets_from_text(summary: str, original_text: str) -> str:
    """Turn top sentences into 3 bullet points."""
    sentences = split_sentences(original_text)
    if not sentences:
        return "- " + summary
    top = score_sentences(sentences)[:3]
    # Keep original order for readability
    top_sorted = [s for s in sentences if s in top]
    return "\n".join(f"- {s}" for s in top_sorted)


def score_sentences(sentences: list[str]) -> list[str]:
    """Score sentences by word frequency (extractive summarization)."""
    words = []
    for s in sentences:
        for w in re.findall(r"[a-zA-Z']+", s.lower()):
            if w not in STOP_WORDS and len(w) > 2:
                words.append(w)
    freq = Counter(words)
    if not freq:
        return sentences

    scored = []
    for s in sentences:
        score = sum(freq.get(w.lower(), 0) for w in re.findall(r"[a-zA-Z']+", s))
        # Slight bonus for earlier sentences (often contain main idea)
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored]


def summarize_offline(text: str) -> str:
    """
    Free offline fallback: extractive summarization.
    No API key needed. Perfect for demos and learning.
    """
    sentences = split_sentences(text)
    if not sentences:
        return "Text is too short to summarize. Please provide a longer paragraph."

    ranked = score_sentences(sentences)
    top_sentences = ranked[:3]
    # Restore original order
    ordered = [s for s in sentences if s in top_sentences]

    summary_paragraph = " ".join(ordered[:2]) if len(ordered) >= 2 else ordered[0]
    bullets = "\n".join(f"- {s}" for s in ordered)

    return f"{summary_paragraph}\n\nKey Takeaways:\n{bullets}"


def summarize_text(text: str) -> tuple[str, str]:
    """
    Main summarization flow.
    Tries OpenAI -> Hugging Face -> Offline, in that order.
    Returns (result, method_used).
    """
    result = summarize_with_openai(text)
    if result:
        return result, "OpenAI API"

    result = summarize_with_huggingface(text)
    if result:
        return result, "Hugging Face Inference API"

    return summarize_offline(text), "Offline Mode (no API key needed)"


# ---------------------------------------------------------------------------
# 4) OUTPUT  (print clearly + save to file)
# ---------------------------------------------------------------------------

def format_and_save(original_text: str, summary: str, method: str, output_path: str) -> str:
    """Format the final output, print it, and save it to a file."""
    line = "=" * 60
    output = "\n".join([
        line,
        "TXON_01 - TEXT SUMMARIZER RESULT",
        line,
        "",
        f"Method used: {method}",
        "",
        "--- ORIGINAL TEXT ---",
        original_text,
        "",
        "--- SUMMARY + 3 BULLET TAKEAWAYS ---",
        summary,
        "",
        line,
        "",
    ])

    print("\n" + output)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(output, encoding="utf-8")
    print(f"Saved to: {out_file.resolve()}")

    return output


# ---------------------------------------------------------------------------
# 5) MAIN PROGRAM
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TXON_01 - Text Summarizer API")
    parser.add_argument("--file", help="Path to a .txt file to summarize")
    parser.add_argument("--text", help="Text to summarize directly")
    parser.add_argument("--output", default="output/summary.txt", help="Where to save the result")
    args = parser.parse_args()

    print("=" * 60)
    print("  TXON_01 - Basic Prompting & Text Summarizer API")
    print("  TXON AI Engineer Internship | Week 01 Task 01")
    print("=" * 60)

    # Decide input source: CLI args first, otherwise interactive menu
    if args.file:
        text = read_text_from_file(args.file)
    elif args.text:
        text = args.text.strip()
    else:
        text = get_user_input()

    if len(text) < 50:
        print("\nWarning: Text is very short. Summary may be limited.")
        print("Tip: Use a paragraph of at least 3-4 sentences for best results.")

    print("\nGenerating summary...")
    print(f"System prompt: {SYSTEM_PROMPT[:80]}...")
    print("User prompt: Summarize into a short paragraph + exactly 3 bullet points\n")

    summary, method = summarize_text(text)
    format_and_save(text, summary, method, args.output)

    print("\nDone! For your LinkedIn demo, explain:")
    print("  1) The system prompt (assistant role) and user prompt (task + text)")
    print("  2) How input comes from console or a .txt file")
    print("  3) How output is printed and saved to output/summary.txt")


if __name__ == "__main__":
    main()
