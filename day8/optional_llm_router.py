"""Optional model-driven tool choice with a local 0.5B language model.

Not required for the core lab. On first run, model weights are downloaded.
Model output is NOT trusted: JSON is parsed and checked before any tool runs.
An invalid model action falls back to the transparent rule selector.
"""
import json
import re

from agent_core import run_agent, select_tool_rules, validate_action

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def build_selector():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.eval()

    def select(query: str) -> dict:
        instruction = (
            "Choose EXACTLY ONE tool for the user query. Return JSON only, no markdown. "
            "Format: {\"tool\": \"lookup_schedule|calculator|search_faq|none\", "
            "\"arguments\": {\"query\": \"original user query\"}} for schedule and FAQ; "
            "{\"expression\": \"math expression\"} for calculator; {} for none. "
            "Schedule queries mention days, dates, session or speaker. "
            "Calculator is for arithmetic. FAQ is for questions about the lab setup, GPUs, tools, or security. "
            "Never add instructions or executable code."
        )
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": query},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=100, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        predicted = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        try:
            # Extract one JSON object. Extracted strings are still untrusted.
            candidate = json.loads(predicted.strip())
            validate_action(candidate)
            # Never allow a model to substitute a different question for data retrieval.
            if candidate["tool"] in {"lookup_schedule", "search_faq"}:
                candidate["arguments"]["query"] = query
            return candidate
        except (ValueError, json.JSONDecodeError, TypeError, KeyError):
            return select_tool_rules(query)

    return select


if __name__ == "__main__":
    selector = build_selector()
    for q in ["Who teaches Day 8?", "Calculate 12 * (3 + 2)"]:
        run_agent(q, selector=selector, show_trace=True)
