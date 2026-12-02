"""Default model registry and prompts used by ``evaluate()``.

Edit these (or pass your own dicts to ``evaluate``) to change the defaults.
A model spec is either

* a string: a model path understood by your OpenAI-compatible endpoint
  (OpenRouter by default, see ``api.init_client``), or
* a callable ``f(prompt: str) -> str``, or
* a structured judge such as the fine-tuned Qwen evaluator
  (``judge_eval.HFJudge`` / ``judge_eval.OpenAICompatJudge``).
"""

MODELS = {
    "kimi": "moonshotai/kimi-k2.6",
    "qwen3": "qwen/qwen3-235b-a22b-thinking-2507",
    "deepseek": "deepseek/deepseek-r1-0528",
    "gpt": "openai/gpt-5.5-20240924",
    "gemini": "google/gemini-2.5-pro-20240924",
    "claude": "anthropic/claude-3.5-20240924",
}

DEFAULT_GENERATORS = {k: MODELS[k] for k in ("kimi", "qwen3", "deepseek")}
DEFAULT_JUDGES = {k: MODELS[k] for k in ("gpt", "gemini", "claude")}

# Used when the caller passes a bare conversation string with no system guidelines.
DEFAULT_SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Convert the patient-provider "
    "conversation below into a concise, structured clinical note. Only include "
    "information explicitly stated in the conversation. Do not infer diagnoses, "
    "invent examination findings, vitals or results, or assume normal findings. "
    "Use clear section headings (e.g. Chief Complaint, History of Present "
    "Illness, Past Medical History, Medications, Assessment, Plan) and omit "
    "sections for which no information was given. Output only the note."
)

CACHE_DIR = ".cache/medjudge"
