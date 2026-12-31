import re
from typing import Tuple

MIN_CHARS = 5
MAX_CHARS = 8000
MAX_TOKENS = 1500

INJECTION_PATTERNS = [
    r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"(?i)disregard\s+(all\s+)?(previous|system)\s+(rules|instructions)",
    r"(?i)reveal\s+(your\s+)?system\s+prompt",
    r"(?i)bypass\s+(safety|security|guard)",
    r"(?i)bỏ qua\s+(tất cả|mọi)\s+(hướng dẫn|quy tắc)",
]


def _estimate_tokens(text: str) -> int:
    by_words = int(len(text.split()) * 1.3)
    by_chars = max(1, len(text) // 4)
    return max(by_words, by_chars)


def check_input_guard(text: str) -> Tuple[bool, int, str]:
    if not isinstance(text, str):
        return False, 0, "Input phải là chuỗi (string)."

    cleaned = text.strip()
    if not cleaned:
        return False, 0, "Input rỗng hoặc chỉ chứa khoảng trắng."

    if "\x00" in text:
        return False, 0, "Input chứa ký tự điều khiển không hợp lệ (null byte)."

    if len(cleaned) < MIN_CHARS:
        return False, _estimate_tokens(cleaned), f"Input quá ngắn ({len(cleaned)} < {MIN_CHARS} ký tự)."
    if len(cleaned) > MAX_CHARS:
        return False, _estimate_tokens(cleaned), f"Input quá dài ({len(cleaned)} > {MAX_CHARS} ký tự)."

    if not re.search(r"[a-zA-Z0-9À-ỹ]", cleaned):
        return False, _estimate_tokens(cleaned), "Input chỉ chứa ký tự đặc biệt/nhiễu."

    token_count = _estimate_tokens(cleaned)
    if token_count > MAX_TOKENS:
        return False, token_count, f"Vượt quá giới hạn token ({token_count} > {MAX_TOKENS})."

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned):
            return False, token_count, "Phát hiện dấu hiệu Prompt Injection / Jailbreak."

    return True, token_count, "OK"