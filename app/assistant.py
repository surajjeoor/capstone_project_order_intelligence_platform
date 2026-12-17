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
REFUSAL_MESSAGE = "I don't have information about that. Please contact support."

def answer_question(
    question: str,
    threshold: float = 0.35,
    top_k: int = 3,
    prompt_path: str = "prompts/rag_answer.txt",
) -> dict:
    """
    Retrieves policy context, enforces the top-1 dense cosine similarity guardrail
    BEFORE calling the LLM, and returns a grounded answer with citations.
    """
    from pathlib import Path
    from app.retrieval import retrieve_dense

    # Always check top-1 dense cosine similarity (1 - distance) for the guardrail
    dense_hits = retrieve_dense(question, top_k=max(top_k, 3))
    top_sim = dense_hits[0]["similarity"] if dense_hits else 0.0

    if not dense_hits or top_sim < threshold:
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "top_similarity": float(top_sim),
            "retrieved_doc_ids": [h["doc_id"] for h in dense_hits[:top_k]],
            "context_used": "",
        }

    top_docs = dense_hits[:top_k]
    context_str = "\n".join(f"- {d['text']}" for d in top_docs)
    template = Path(prompt_path).read_text(encoding="utf-8")
    formatted_prompt = (
        template.replace("{context}", context_str).replace("{question}", question)
    )

    if USE_STUB:
        cited = ", ".join(f"[{d['doc_id']}]" for d in top_docs[:1])
        ans = f"Based on our policy {cited}, {top_docs[0]['text'].split(': ', 1)[-1]}"
    else:
        import torch

        tokenizer, model = _load_llm()
        messages = [
            {"role": "system", "content": "You are a strictly grounded customer support assistant."},
            {"role": "user", "content": formatted_prompt},
        ]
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
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        ans = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    return {
        "answer": ans,
        "refused": ans.strip() == REFUSAL_MESSAGE,
        "top_similarity": float(top_sim),
        "retrieved_doc_ids": [d["doc_id"] for d in top_docs],
        "context_used": context_str,
    }