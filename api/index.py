import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Literal
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.settings import BASE_DIR, DEFAULT_SAMPLES_PATH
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

app = FastAPI(title="Safe AI Assistant Pipeline API")


class RunRequest(BaseModel):
    input: str
    version: Literal["v1", "v2"] = "v2"
    use_ai_guard: bool = True


def _run_one_provider(provider: str, sanitized_text: str, full_prompt: str, template_version: str, guard_status: str):
    out, val = run_model_with_retry(provider, full_prompt, template_version)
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
            qa.output_safe, qa.code_syntax_ok, qa.relevance_score, qa.decision, qa.reason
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


@app.get("/", response_class=HTMLResponse)
def serve_home():
    html_path = BASE_DIR / "public" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/samples")
@app.get("/samples")
def get_samples():
    if not DEFAULT_SAMPLES_PATH.exists():
        return []
    return json.loads(DEFAULT_SAMPLES_PATH.read_text(encoding="utf-8"))


@app.post("/api/run")
@app.post("/run")
def run_pipeline_api(req: RunRequest):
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
        run_dir = create_run_report_dir("WEB_BLOCKED")
        save_audit_log([record], output_dir=run_dir)
        return {
            "guard": guard.model_dump(),
            "prompt_version": "N/A",
            "full_prompt": "",
            "results": [record],
            "report_folder": run_dir.name,
        }

    prompt_payload = build_prompt(guard.sanitized_text, version=req.version)

    # Gọi song song Gemini và Groq để giảm một nửa thời gian chờ trên Vercel
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                _run_one_provider, p, guard.sanitized_text,
                prompt_payload.full_prompt, prompt_payload.template_version, guard.status
            )
            for p in ("gemini", "groq")
        ]
        records = [f.result() for f in futures]

    run_dir = create_run_report_dir("WEB")
    generate_model_comparison_report(records, output_dir=run_dir)
    generate_qa_audit_report(records, output_dir=run_dir)
    generate_llm_result_report(records, output_dir=run_dir)
    save_audit_log(records, output_dir=run_dir)

    return {
        "guard": guard.model_dump(),
        "prompt_version": prompt_payload.template_version,
        "full_prompt": prompt_payload.full_prompt,
        "results": records,
        "report_folder": run_dir.name,
    }