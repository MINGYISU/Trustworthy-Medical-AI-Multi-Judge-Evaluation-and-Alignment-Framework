import os
import json
import time

from dotenv import load_dotenv

try:  # works both as `src.api` (package) and as a top-level script module
    from .utils import *  # noqa: F401,F403
except ImportError:
    from utils import *  # noqa: F401,F403

load_dotenv()


def read_jsonl(file_path):
    try:
        with open(file_path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        prRed(f"Error reading file {file_path}: {e}")
        return []


def save_jsonl(data, file_path):
    """Write an iterable of records (or a {key: record} dict) to a JSONL file."""
    records = list(data.values()) if isinstance(data, dict) else list(data)
    with open(file_path, "w") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def generator_prompt(
        system_msg,
        user_msg,
        template="{}\nThe following is the user's message:\n{}"):
    return template.format(system_msg, user_msg)


def evaluation_prompt(evaluator, input, generated_resp):
    """Render an evaluator prompt template (brace-safe, see render_evaluator)."""
    try:
        from .evaluator import render_evaluator
    except ImportError:
        from evaluator import render_evaluator
    return render_evaluator(evaluator, input, generated_resp)


def init_client(url="https://openrouter.ai/api/v1"):
    # OpenRouter by default. Set LLM_BASE_URL (and optionally LLM_API_KEY) to use any
    # OpenAI-compatible server instead, e.g. LLM_BASE_URL=http://localhost:11434/v1 for Ollama.
    from openai import OpenAI
    url = os.getenv("LLM_BASE_URL", url)
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY") or ("EMPTY" if "LLM_BASE_URL" in os.environ else None)
    return OpenAI(api_key=key, base_url=url, timeout=600)


def api_call(client, model, prompt):
    # Local Qwen3 via Ollama: the /v1 endpoint ignores `think`, so use the soft switch and strip any leftovers.
    no_think = bool(os.getenv("LLM_NO_THINK")) and "qwen3" in model
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt + ("\n/no_think" if no_think else "")}],
    )
    out = completion.choices[0].message.content or ""
    if no_think:
        import re
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
    return out.strip()


def safe_call(client, model, prompt, retries=3, wait_time=1):
    for i in range(retries):
        try:
            return api_call(client, model, prompt)
        except Exception as e:
            prRed(f"API call failed: {e}")
            if i < retries - 1:
                prYellow(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
                wait_time *= 2  # Exponential backoff
    prRed("All retries failed. Returning None.")
    return None


def test_call(*args, **kwargs):
    prGreen("This is a test call to verify the API client is working.")
    return "Test successful!"
