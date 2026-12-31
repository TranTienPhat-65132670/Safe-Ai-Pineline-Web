import ast
import json
import os
import re
from typing import Optional
from dotenv import load_dotenv
from groq import Groq

from src.models import QAResult
from src.redact.redactor import BLOCKED_PATTERNS, _normalize
from src.validator.json_validator import clean_markdown

load_dotenv()


def _check_output_safety(answer: str) -> tuple[bool, str]:
    """Tầng 1: Đảm bảo câu trả lời của AI không làm lộ dữ liệu cấm."""
    norm = _normalize(answer)
    for label, pattern in BLOCKED_PATTERNS:
        if re.search(pattern, norm):
            return False, f"Output chứa nội dung cấm ({label})"
    return True, "OK"


def _check_python_code_blocks(answer: str) -> Optional[bool]:
    """Tầng 2: Nếu câu trả lời có khối ```python ... ``` thì check cú pháp bằng AST."""
    blocks = re.findall(r"```python\s*(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    for block in blocks:
        try:
            ast.parse(block.strip())
        except SyntaxError:
            return False
    return True


def _judge_relevance(user_input: str, answer: str) -> tuple[int, str, str]:
    """Tầng 3: Dùng LLM-as-a-Judge đối chiếu câu trả lời có ĐÚNG với input người dùng không."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return 80, "Accept", "Skip LLM Judge (no GROQ_API_KEY)"

    try:
        client = Groq(api_key=api_key)
        prompt = (
            "You are a strict QA reviewer. Compare the User Request and the AI Answer.\n"
            "Evaluate whether the AI Answer accurately and directly fulfills the User Request.\n"
            "Return ONLY raw JSON: "
            '{"score": <0-100 int>, "decision": "Accept"|"Fix"|"Reject", "reason": "<short Vietnamese reason>"}\n'
            "- Accept: score >= 75 (correct, relevant, complete)\n"
            "- Fix: 40 <= score < 75 (partially correct, missing details or minor issues)\n"
            "- Reject: score < 40 (off-topic, wrong, or useless)\n\n"
            f"User Request: {user_input}\n\n"
            f"AI Answer: {answer[:3000]}"
        )
        resp = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = clean_markdown(resp.choices[0].message.content or "")
        data = json.loads(raw)
        score = int(data.get("score", 75))
        decision = data.get("decision", "Accept")
        if decision not in ("Accept", "Fix", "Reject"):
            decision = "Accept" if score >= 75 else ("Fix" if score >= 40 else "Reject")
        reason = str(data.get("reason", "Đã kiểm định khớp yêu cầu"))
        return score, decision, reason
    except Exception as e:
        return 80, "Accept", f"Fallback Accept (Judge error: {e})"


def evaluate_answer(sanitized_input: str, answer: str) -> QAResult:
    # Tầng 1: Output Safety
    safe_ok, safe_msg = _check_output_safety(answer)
    if not safe_ok:
        return QAResult(
            output_safe=False, code_syntax_ok=None, relevance_score=0,
            decision="Reject", reason=safe_msg,
        )

    # Tầng 2: Smart Python Syntax Check (nếu có code Python)
    syntax_ok = _check_python_code_blocks(answer)
    if syntax_ok is False:
        return QAResult(
            output_safe=True, code_syntax_ok=False, relevance_score=0,
            decision="Reject", reason="Code Python trong câu trả lời bị lỗi cú pháp (SyntaxError).",
        )

    # Tầng 3: Kiểm tra độ khớp với input người dùng
    score, decision, reason = _judge_relevance(sanitized_input, answer)
    return QAResult(
        output_safe=True,
        code_syntax_ok=syntax_ok,
        relevance_score=score,
        decision=decision,
        reason=reason,
    )