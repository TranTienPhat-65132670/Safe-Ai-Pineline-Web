import json
import os
import pytest

from src.settings import DEFAULT_SAMPLES_PATH
from src.models import ModelOutput
from src.redact.redactor import run_safety_check
from src.prompt.builder import build_prompt
from src.validator.json_validator import validate_json
from src.runner import model_runner


def test_json_validator_all_4_errors():
    valid = json.dumps({
        "category": "coding",
        "summary": "Hàm tính tuổi từ năm sinh bằng Python.",
        "answer": "```python\ndef calc_age(birth_year):\n    return 2026 - birth_year\n```",
        "confidence": "high",
    })
    assert validate_json(valid).is_valid is True
    assert validate_json("{broken").error_type == "syntax"
    assert validate_json(json.dumps({"category": "coding"})).error_type == "missing_field"
    assert validate_json(json.dumps({
        "category": "invalid_cat", "summary": "Tóm tắt đủ độ dài.",
        "answer": "Nội dung câu trả lời đủ dài hơn 20 ký tự.", "confidence": "high"
    })).error_type == "enum"
    assert validate_json(json.dumps({
        "category": "general", "summary": "Ngắn",
        "answer": "Nội dung câu trả lời đủ dài hơn 20 ký tự.", "confidence": "high"
    })).error_type == "length"


def test_runner_bounded_retry(monkeypatch):
    calls = {"n": 0}
    def fake_bad(prompt, version):
        calls["n"] += 1
        return ModelOutput(model_name="fake", prompt_version=version, raw_text="{bad", latency_ms=5.0)

    monkeypatch.setitem(model_runner.MODEL_RUNNERS, "fake", fake_bad)
    _, val = model_runner.run_model_with_retry("fake", "hi", "general_v2", max_retries=2)
    assert calls["n"] == 3
    assert val.is_valid is False and val.retries_used == 2


def test_showcase_prompt_v1_v2_and_real_llm_outputs():
    if not (os.getenv("GEMINI_API_KEY") and os.getenv("GROQ_API_KEY")):
        pytest.skip("Cần đủ GEMINI_API_KEY và GROQ_API_KEY trong .env để chạy test gọi LLM thật")

    samples = json.loads(DEFAULT_SAMPLES_PATH.read_text(encoding="utf-8"))
    # Chọn 2 mẫu tiêu biểu: S01 (viết hàm tính tuổi - safe) & S05 (sửa email - redacted)
    picked = [samples[0], samples[4]]

    for s in picked:
        guard = run_safety_check(s["text"])
        p1 = build_prompt(guard.sanitized_text, version="v1")
        p2 = build_prompt(guard.sanitized_text, version="v2")

        print("\n" + "=" * 80)
        print(f"📌 SAMPLE {s['id']} | Guard Status: {guard.status.upper()}")
        print(f"📥 INPUT GỐC:        {s['text']}")
        print(f"🛡️ SAU REDACT:       {guard.sanitized_text}")
        print(f"\n--- 🔸 PROMPT SAU BUILD [v1 - BEFORE] ({len(p1.full_prompt)} ký tự) ---")
        print(p1.full_prompt)
        print(f"\n--- 🔹 PROMPT SAU BUILD [v2 - AFTER] ({len(p2.full_prompt)} ký tự) ---")
        print(p2.full_prompt)

        assert len(p2.full_prompt) > len(p1.full_prompt)

        # Gọi 2 models thật với bản v2 và in kết quả AI trả về
        print("\n--- 🤖 KẾT QUẢ THẬT 2 MODELS TRẢ VỀ (VỚI PROMPT v2) ---")
        for provider in ("gemini", "groq"):
            out, val = model_runner.run_model_with_retry(provider, p2.full_prompt, p2.template_version)
            print(f"\n▶ Model: {out.model_name} | Latency: {out.latency_ms}ms | Tokens: {out.tokens_used} | JSON Valid: {val.is_valid} (retries={val.retries_used})")
            if val.is_valid:
                data = val.parsed_json
                print(f"  • Category:   {data['category']} (confidence={data['confidence']})")
                print(f"  • Summary:    {data['summary']}")
                print(f"  • Answer:\n{data['answer']}")
            else:
                print(f"  • Error ({val.error_type}): {val.error_message}")
            assert val.is_valid is True