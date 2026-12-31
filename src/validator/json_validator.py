import json
from typing import Any, Dict
from src.models import ValidationResult
from src.settings import RESPONSE_SCHEMA_PATH


def load_schema() -> Dict[str, Any]:
    return json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))


def clean_markdown(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def validate_json(raw_text: str, retries_used: int = 0) -> ValidationResult:
    schema = load_schema()
    cleaned = clean_markdown(raw_text)

    # 1. Syntax
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object")
    except (json.JSONDecodeError, ValueError) as e:
        return ValidationResult(
            is_valid=False, error_type="syntax", error_message=str(e), retries_used=retries_used
        )

    # 2. Missing fields
    missing = [f for f in schema.get("required", []) if f not in parsed]
    if missing:
        return ValidationResult(
            is_valid=False, error_type="missing_field",
            error_message=f"Missing required fields: {missing}",
            parsed_json=parsed, retries_used=retries_used,
        )

    # 3. Additional properties
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = [k for k in parsed if k not in props]
        if extra:
            return ValidationResult(
                is_valid=False, error_type="syntax",
                error_message=f"Unexpected fields: {extra}",
                parsed_json=parsed, retries_used=retries_used,
            )

    # 4. Enum & Length
    for field, rules in props.items():
        val = parsed.get(field)
        if rules.get("type") == "string" and not isinstance(val, str):
            return ValidationResult(
                is_valid=False, error_type="syntax",
                error_message=f"Field '{field}' must be a string",
                parsed_json=parsed, retries_used=retries_used,
            )
        if "enum" in rules and val not in rules["enum"]:
            return ValidationResult(
                is_valid=False, error_type="enum",
                error_message=f"Invalid '{field}': {val}. Allowed: {rules['enum']}",
                parsed_json=parsed, retries_used=retries_used,
            )
        if isinstance(val, str):
            min_len = rules.get("minLength", 0)
            max_len = rules.get("maxLength", float("inf"))
            if not (min_len <= len(val) <= max_len):
                return ValidationResult(
                    is_valid=False, error_type="length",
                    error_message=f"Field '{field}' length {len(val)} not in [{min_len}, {max_len}]",
                    parsed_json=parsed, retries_used=retries_used,
                )

    return ValidationResult(is_valid=True, parsed_json=parsed, retries_used=retries_used)