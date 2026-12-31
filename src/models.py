from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel


class GuardResult(BaseModel):
    status: Literal["safe", "redacted", "blocked"]
    original_text: str
    sanitized_text: str
    redactions: List[str] = []
    reason: Optional[str] = None
    token_count: int = 0


class PromptPayload(BaseModel):
    template_version: str
    full_prompt: str


class ModelOutput(BaseModel):
    model_name: str
    prompt_version: str
    raw_text: str
    latency_ms: float
    tokens_used: int = 0


class ValidationResult(BaseModel):
    is_valid: bool
    error_type: Optional[Literal["syntax", "missing_field", "enum", "length"]] = None
    error_message: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    retries_used: int = 0


class QAResult(BaseModel):
    output_safe: bool
    code_syntax_ok: Optional[bool] = None  # None nếu câu trả lời không chứa code Python
    relevance_score: int = 0               # Thang 0-100 đánh giá độ khớp với input người dùng
    decision: Literal["Accept", "Fix", "Reject"]
    reason: str = ""