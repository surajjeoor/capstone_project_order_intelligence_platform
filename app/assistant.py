import json
import os
import re
from typing import Optional

VALID_LABELS = {
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
}

DEFAULT_MODEL_ID = os.getenv("SUPPORT_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
USE_STUB = os.getenv("SUPPORT_USE_STUB", "0") == "1"

_tokenizer = None
_model = None


def _load_llm():
    global _tokenizer, _model
    if USE_STUB:
        return None, None
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        _tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_ID,
            torch_dtype=torch.float32,  
        )
        _model.eval()
    return _tokenizer, _model


def _stub_classify(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["late", "rider", "hour", "waiting", "delivery time"]):
        label = "delivery_delay"
    elif any(k in t for k in ["refund", "money back", "reimbursement"]):
        label = "refund"
    elif any(k in t for k in ["wrong", "different dish", "missing", "someone else"]):
        label = "wrong_item"
    elif any(k in t for k in ["deducted", "failed", "charged", "declined", "debited", "upi", "wallet"]):
        label = "payment_failure"
    elif any(k in t for k in ["cold", "stale", "bad", "smelled", "hair", "soggy", "undercooked", "oily", "quality"]):
        label = "food_quality"
    elif any(k in t for k in ["log in", "delete", "phone number", "otp", "address", "account"]):
        label = "account"
    else:
        label = "refund"
    return json.dumps({"category": label})


def parse_triage_output(raw_output: str) -> Optional[str]:
    """Parses model output as JSON and validates against VALID_LABELS. Returns None if invalid."""
    cleaned = raw_output.strip()
    # Strip markdown fences if emitted by the small model
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Extract the first JSON object block if trailing text exists
    match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None

    category = parsed.get("category")
    if isinstance(category, str) and category in VALID_LABELS:
        return category
    return None


def classify_ticket(text: str, prompt: str) -> dict:
    """
    Classifies a support ticket using deterministic greedy decoding (do_sample=False).
    Returns:
        {
            "category": str or None,
            "is_valid": bool,
            "raw_output": str
        }
    """
    formatted_prompt = prompt.replace("{ticket_text}", text)

    if USE_STUB:
        raw_output = _stub_classify(text)
    else:
        import torch

        tokenizer, model = _load_llm()
        messages = [
            {"role": "system", "content": "You are a precise JSON-only classification assistant."},
            {"role": "user", "content": formatted_prompt},
        ]
        # transformers 5.x returns BatchEncoding when return_dict=True
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_output = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    category = parse_triage_output(raw_output)
    return {
        "category": category,
        "is_valid": category is not None,
        "raw_output": raw_output,
    }