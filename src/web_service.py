import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Literal
from pydantic import BaseModel

from src.settings import DEFAULT_SAMPLES_PATH
from src.redact.redactor import run_safety_check
from src.prompt.builder import build_prompt
from src.runner.model_runner import run_model_with_retry
from src.qa.universal_qa import evaluate_answer
from src.audit.reporter import (
    create_run_report_dir,
    save_audit_log,
    generate_model_comparison_report,
    generate_qa_audit_report,
    generate_llm_result_report,
)


class RunRequest(BaseModel):
    input: str
    version: Literal["v1", "v2"] = "v2"
    use_ai_guard: bool = True


def get_samples_data() -> List[Dict[str, Any]]:
    if not DEFAULT_SAMPLES_PATH.exists():
        return []
    return json.loads(DEFAULT_SAMPLES_PATH.read_text(encoding="utf-8"))


def _run_one_provider(
    provider: str,
    sanitized_text: str,
    full_prompt: str,
    template_version: str,
    guard_status: str,
) -> Dict[str, Any]:
    try:
        out, val = run_model_with_retry(provider, full_prompt, template_version)
    except Exception as e:
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "scenario": "web_request",
            "guard_status": guard_status,
            "prompt_version": template_version,
            "model": provider,
            "latency_ms": 0.0,
            "tokens": 0,
            "json_valid": False,
            "retries": 0,
            "output_safe": False,
            "code_syntax_ok": None,
            "qa_score": 0,
            "decision": "Reject",
            "qa_reason": f"Lỗi gọi model ({provider}): {e}",
            "ai_category": "",
            "ai_summary": "",
            "ai_answer": "",
        }

    ai_category, ai_summary, ai_answer = "", "", ""

    if not val.is_valid:
        output_safe, syntax_ok, qa_score, decision = False, None, 0, "Reject"
        qa_reason = f"Invalid JSON ({val.error_type}): {val.error_message}"
    else:
        ai_category = val.parsed_json.get("category", "")
        ai_summary = val.parsed_json.get("summary", "")
        ai_answer = val.parsed_json.get("answer", "")
        qa = evaluate_answer(sanitized_text, ai_answer)
        output_safe, syntax_ok, qa_score, decision, qa_reason = (
            qa.output_safe,
            qa.code_syntax_ok,
            qa.relevance_score,
            qa.decision,
            qa.reason,
        )

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scenario": "web_request",
        "guard_status": guard_status,
        "prompt_version": template_version,
        "model": out.model_name,
        "latency_ms": out.latency_ms,
        "tokens": out.tokens_used,
        "json_valid": val.is_valid,
        "retries": val.retries_used,
        "output_safe": output_safe,
        "code_syntax_ok": syntax_ok,
        "qa_score": qa_score,
        "decision": decision,
        "qa_reason": qa_reason,
        "ai_category": ai_category,
        "ai_summary": ai_summary,
        "ai_answer": ai_answer,
    }


def _safe_save_reports(mode: str, records: List[Dict[str, Any]], blocked: bool = False) -> str:
    try:
        run_dir = create_run_report_dir(mode)
        if not blocked:
            generate_model_comparison_report(records, output_dir=run_dir)
            generate_qa_audit_report(records, output_dir=run_dir)
            generate_llm_result_report(records, output_dir=run_dir)
        save_audit_log(records, output_dir=run_dir)
        return run_dir.name
    except OSError:
        return f"{datetime.now().strftime('%d%m%Y_%H%M%S')}_{mode}"


def execute_pipeline(req: RunRequest) -> Dict[str, Any]:
    guard = run_safety_check(req.input, use_ai_guard=req.use_ai_guard)

    if guard.status == "blocked":
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "scenario": "web_request",
            "guard_status": "blocked",
            "prompt_version": "N/A",
            "model": "NONE (Blocked)",
            "latency_ms": 0.0,
            "tokens": 0,
            "json_valid": False,
            "retries": 0,
            "output_safe": False,
            "code_syntax_ok": None,
            "qa_score": 0,
            "decision": "Reject",
            "qa_reason": guard.reason,
            "reason": guard.reason,
            "ai_category": "",
            "ai_summary": "",
            "ai_answer": "",
        }
        report_folder = _safe_save_reports("WEB_BLOCKED", [record], blocked=True)
        return {
            "guard": guard.model_dump(),
            "prompt_version": "N/A",
            "full_prompt": "",
            "results": [record],
            "report_folder": report_folder,
        }

    prompt_payload = build_prompt(guard.sanitized_text, version=req.version)

    # Gọi song song Gemini và Groq để giảm một nửa thời gian chờ trên Vercel
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                _run_one_provider,
                p,
                guard.sanitized_text,
                prompt_payload.full_prompt,
                prompt_payload.template_version,
                guard.status,
            )
            for p in ("gemini", "groq")
        ]
        records = [f.result() for f in futures]

    report_folder = _safe_save_reports("WEB", records, blocked=False)

    return {
        "guard": guard.model_dump(),
        "prompt_version": prompt_payload.template_version,
        "full_prompt": prompt_payload.full_prompt,
        "results": records,
        "report_folder": report_folder,
    }
