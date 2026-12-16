"""A tiny, transparent tool-using assistant for DeployAI Day 8.

The default tool selector is RULE-BASED, not an LLM. The separate optional
extension demonstrates model-driven selection. Tools are read-only and
restricted to a small allowlist.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
SCHEDULE_PATH = ROOT / "data" / "schedule.json"
FAQ_PATH = ROOT / "data" / "faq.json"

TOOL_NAMES = ("lookup_schedule", "calculator", "search_faq")
ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def load_json(path: Path) -> di-ct:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def calculate(expression: str) -> dict:
    """Evaluate a short arithmetic expression, without eval()."""
    if not isinstance(expression, str) or len(expression) > 72:
        return {"ok": False, "error": "Please enter a short arithmetic expression."}
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 28:
            raise ValueError("Expression is too complex")

        def visit(node):
            if isinstance(node, ast.Expression):
                return visit(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                value = float(node.value)
                if not math.isfinite(value) or abs(value) > 1e9:
                    raise ValueError("Number out of allowed range")
                return value
            if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
                left, right = visit(node.left), visit(node.right)
                return ALLOWED_BINOPS[type(node.op)](left, right)
            if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY:
                return ALLOWED_UNARY[type(node.op)](visit(node.operand))
            raise ValueError("Only +, -, *, / and parentheses are allowed")

        ans = visit(tree)
        if not math.isfinite(ans) or abs(ans) > 1e9:
            raise ValueError("Result outside allowed range")
        return {"ok": True, "result": round(ans, 6), "expression": expression}
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return {"ok": False, "error": str(exc)}


def lookup_schedule(query: str, data: dict) -> dict:
    sessions = data["sessions"]
    lowered = query.lower().strip()
    matches = []
    day_match = re.search(r"\bday\s*[- ]?\s*(\d+)\b", lowered)
    if day_match:
        matches = [s for s in sessions if s["day"] == int(day_match.group(1))]
    if not matches:
        iso_match = re.search(r"\b(2026-12-\d\d)\b", lowered)
        date_match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|/|\s)?\s*dec(?:ember)?\b", lowered)
        if iso_match:
            matches = [s for s in sessions if s["date"] == iso_match.group(1)]
        elif date_match:
            iso = f"2026-12-{int(date_match.group(1)):02d}"
            matches = [s for s in sessions if s["date"] == iso]
    if not matches:
        patterns = {
            "agentic": 8, "transformer": 7, "large language": 7,
            "optimization": 6, "interoperability": 5, "conversion": 5,
            "deep learning": 3, "pytorch": 3, "data processing": 2,
            "scikit": 2, "training to inference": 4,
        }
        for term, day in patterns.items():
            if term in lowered:
                matches = [s for s in sessions if s["day"] == day]
                break
    if not matches:
        return {"ok": False, "error": "I could not match that session. Please try a day number or date between Dec 8 and 15."}
    s = matches[0]
    return {"ok": True, "result": s, "source": "training schedule (Days 2–8)"}


def search_faq(query: str, data: dict) -> dict:
    query_tokens = set(re.findall(r"[a-z]{3,}", query.lower()))
    stop = {"what", "when", "where", "which", "with", "that", "this", "will", "does", "need", "have", "please", "about", "can", "are", "the", "for"}
    query_tokens -= stop
    ranked = []
    for faq in data["faqs"]:
        tags = set(faq["tags"])
        qwords = set(re.findall(r"[a-z]{3,}", faq["question"].lower()))
        score = 3 * len(tags & query_tokens) + len(qwords & query_tokens)
        ranked.append((score, faq))
    best_score, best = max(ranked, key=lambda x: x[0])
    if best_score < 2:
        return {"ok": False, "error": "I do not have a matching lab FAQ. Try asking about GPU, tools, security, or the optional local model."}
    return {"ok": True, "result": best, "source": "illustrative FAQ (not policy)"}


def extract_arithmetic(query: str) -> str:
    stripped = re.sub(r"^\s*(?:calculate|compute|what is|how much is)\s+", "", query.strip(), flags=re.I)
    stripped = stripped.rstrip(" ?. ")
    # A pure mathematical expression may contain parentheses around subexpressions.
    if re.fullmatch(r"[0-9+*/().\-\s]+", stripped):
        return stripped
    snippets = re.findall(r"[0-9][0-9+*/().\-\s]*", stripped)
    candidates = [x.strip() for x in snippets if any(c in x for c in "+-*/")]
    if candidates:
        return max(candidates, key=len)
    return stripped


def select_tool_rules(query: str) -> dict:
    """Simple offline selector; pedagogical baseline, not an LLM."""
    q = query.lower()
    if re.search(r"\b(calculate|compute)\b", q) or re.search(r"\d\s*[*+/]\s*\d", q):
        return {"tool": "calculator", "arguments": {"expression": extract_arithmetic(query)}}
    if any(x in q for x in ["day", "dec", "schedule", "speaker", "session", "who teaches", "who is teaching", "agentic", "transformer", "optimization", "pytorch"]):
        return {"tool": "lookup_schedule", "arguments": {"query": query}}
    if any(x in q for x in ["gpu", "cpu", "offline", "tool", "llm", "router", "safe", "security", "execute", "model"]):
        return {"tool": "search_faq", "arguments": {"query": query}}
    return {"tool": "none", "arguments": {}}


def validate_action(action: Any) -> dict:
    if not isinstance(action, dict) or set(action) != {"tool", "arguments"}:
        raise ValueError("Action needs exactly tool and arguments")
    tool, args = action["tool"], action["arguments"]
    if tool not in TOOL_NAMES + ("none",) or not isinstance(args, dict):
        raise ValueError("Unknown tool or invalid arguments")
    expected = {"lookup_schedule": "query", "calculator": "expression", "search_faq": "query"}
    if tool == "none":
        if args:
            raise ValueError("none tool must have empty arguments")
    else:
        key = expected[tool]
        if set(args) != {key} or not isinstance(args[key], str) or len(args[key]) > 240:
            raise ValueError(f"Tool {tool} requires one short string argument: {key}")
    return action


def execute_action(action: dict, schedule: dict, faq: dict) -> dict:
    validate_action(action)
    tool = action["tool"]
    if tool == "lookup_schedule":
        return lookup_schedule(action["arguments"]["query"], schedule)
    if tool == "calculator":
        return calculate(action["arguments"]["expression"])
    if tool == "search_faq":
        return search_faq(action["arguments"]["query"], faq)
    return {"ok": False, "error": "Please ask about a session, a calculation, or a lab FAQ."}


def make_response(action: dict, observation: dict) -> str:
    if not observation["ok"]:
        return observation["error"]
    tool = action["tool"]
    if tool == "calculator":
        return f"{observation['expression']} = {observation['result']:g}"
    if tool == "lookup_schedule":
        s = observation["result"]
        return (f"Day {s['day']} ({s['date']}): {s['title']}. "
                f"Speaker(s): {s['speaker']}. [Source: supplied programme schedule]")
    f = observation["result"]
    return f"{f['answer']} [Source: illustrative workshop FAQ]"


def run_agent(query: str, selector: Callable[[str], dict] = select_tool_rules, *, show_trace: bool = False) -> dict:
    schedule, faq = load_json(SCHEDULE_PATH), load_json(FAQ_PATH)
    begin = time.perf_counter()
    proposed = selector(query)
    try:
        action = validate_action(proposed)
    except ValueError as exc:
        action = {"tool": "none", "arguments": {}}
        observation = {"ok": False, "error": f"Tool choice rejected: {exc}"}
    else:
        observation = execute_action(action, schedule, faq)
    answer = make_response(action, observation)
    result = {"question": query, "action": action, "observation": observation, "answer": answer,
              "latency_ms": round((time.perf_counter() - begin) * 1000, 3)}
    if show_trace:
        print("USER:", query)
        print("ACTION:", json.dumps(action, ensure_ascii=False))
        print("OBSERVATION:", json.dumps(observation, ensure_ascii=False))
        print("FINAL:", answer)
    return result


if __name__ == "__main__":
    examples = [
        "Who teaches Day-8?",
        "What happens on 14 December?",
        "Calculate 12 * (3 + 2)",
        "Do I need a GPU for this lab?",
        "Who teaches Day-10?",
    ]
    for question in examples:
        run_agent(question, show_trace=True)
        print("---")
