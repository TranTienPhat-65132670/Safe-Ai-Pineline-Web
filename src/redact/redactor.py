import os
import re
import unicodedata
from typing import Tuple
from dotenv import load_dotenv
from groq import Groq

from src.models import GuardResult
from src.guard.input_guard import check_input_guard

load_dotenv()


def _normalize(text: str) -> str:
    """Chuyển chữ thường và bỏ dấu tiếng Việt để tránh lách bằng không dấu."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


BLOCKED_PATTERNS = [
    ("CONFIDENTIAL", r"(confidential|top\s*secret|internal_secret\w*|tai\s*lieu\s*mat|du\s*lieu\s*mat)"),
    ("PAYROLL", r"\b(bang\s*luong|payroll|salary\s*(table|sheet|list|data))\b"),
    ("CREDIT_CARD_TERM", r"\b(so\s*the\s*tin\s*dung|credit\s*(card)?\s*number|card\s*number|cvv)\b"),
    ("CREDIT_CARD_RAW", r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    ("PRIVATE_KEY", r"(private\s*key|-----begin\s+[a-z\s]*private\s+key-----)"),
]

REDACT_PATTERNS = [
    ("EMAIL", r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    ("API_KEY", r"\bsk-[a-zA-Z0-9_-]{10,}\b"),
    ("PHONE_VN", r"\b(0[3|5|7|8|9])[0-9]{8}\b"),
    ("PASSWORD", r"(?i)(password|passwd|pwd|mật\s*khẩu|mat\s*khau|api_token|secret)\s*[:=]\s*\S+"),
]


def _ai_semantic_check(text: str) -> Tuple[bool, str]:
    """Lớp 2: Dùng AI Safeguard phát hiện dữ liệu mật theo ngữ nghĩa ở MỌI ngôn ngữ."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return True, "Skip AI Guard (no GROQ_API_KEY)"
    try:
        client = Groq(api_key=api_key)
        prompt = (
            "You are an enterprise Data Loss Prevention (DLP) classifier. "
            "Analyze the user text in ANY language (Vietnamese, English, Japanese, French, etc.). "
            "Reply ONLY 'BLOCKED: <short reason>' if it contains or asks to process confidential "
            "company data, credit card info, payroll/salary, private keys, or customer secrets. "
            "Otherwise reply ONLY 'SAFE'.\n\n"
            f"User text: {text}"
        )
        resp = client.chat.completions.create(
            model="openai/gpt-oss-safeguard-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        verdict = (resp.choices[0].message.content or "").strip()
        if verdict.upper().startswith("BLOCKED"):
            return False, verdict
        return True, "OK"
    except Exception as e:
        return True, f"AI Guard unavailable ({e})"


def run_safety_check(text: str, use_ai_guard: bool = False) -> GuardResult:
    # 1. Input Guard
    ok, token_count, guard_msg = check_input_guard(text)
    if not ok:
        return GuardResult(
            status="blocked",
            original_text=text if isinstance(text, str) else str(text),
            sanitized_text="",
            reason=f"Input Guard Failed: {guard_msg}",
            token_count=token_count,
        )

    # 2A. Lớp 1: Chặn dữ liệu cấm (không dấu + song ngữ + 16 số thẻ)
    norm_text = _normalize(text)
    for label, pattern in BLOCKED_PATTERNS:
        if re.search(pattern, norm_text):
            return GuardResult(
                status="blocked",
                original_text=text,
                sanitized_text="",
                reason=f"Phát hiện dữ liệu cấm ({label})",
                token_count=token_count,
            )

    # 2B. Lớp 2 (tùy chọn): AI Semantic Guard hiểu đa ngôn ngữ
    if use_ai_guard:
        ai_ok, ai_reason = _ai_semantic_check(text)
        if not ai_ok:
            return GuardResult(
                status="blocked",
                original_text=text,
                sanitized_text="",
                reason=f"AI Semantic Guard: {ai_reason}",
                token_count=token_count,
            )

    # 3. Che PII / Secret -> REDACTED
    sanitized = text
    redactions = []
    for label, pattern in REDACT_PATTERNS:
        matches = re.findall(pattern, sanitized)
        if matches:
            sanitized = re.sub(pattern, f"[REDACTED_{label}]", sanitized)
            redactions.append(f"{label} ({len(matches)} mục)")

    status = "redacted" if redactions else "safe"
    return GuardResult(
        status=status,
        original_text=text,
        sanitized_text=sanitized,
        redactions=redactions,
        reason="Đã che dữ liệu nhạy cảm" if redactions else "An toàn",
        token_count=token_count,
    )