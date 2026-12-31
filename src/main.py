import argparse
import json
from datetime import datetime
from rich.console import Console
from rich.table import Table

from src.settings import DEFAULT_SAMPLES_PATH
from src.redact.redactor import run_safety_check
from src.prompt.builder import build_prompt
from src.runner.model_runner import run_model_with_retry
from src.qa.universal_qa import evaluate_answer
from src.audit.reporter import (
    create_run_report_dir,
    save_audit_log,
    generate_redaction_report,
    generate_model_comparison_report,
    generate_qa_audit_report,
    generate_llm_result_report,
)

console = Console()


def run_single_pipeline(
    scenario_name: str,
    user_input: str,
    version: str = "v2",
    providers=("gemini", "groq"),
    use_ai_guard: bool = False,
    show_answer: bool = True,
):
    console.rule(f"[bold cyan]Scenario: {scenario_name} | Prompt: general_{version}")
    guard = run_safety_check(user_input, use_ai_guard=use_ai_guard)

    if guard.status == "blocked":
        console.print(f"[bold red]⛔ BLOCKED:[/bold red] {guard.reason} -> Pipeline STOPPED (No LLM call).")
        return [{
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "scenario": scenario_name,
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
        }]

    if guard.status == "redacted":
        console.print(f"[bold yellow]⚠️ REDACTED:[/bold yellow] {guard.redactions}")
        console.print(f"   Sanitized: {guard.sanitized_text}")
    else:
        console.print(f"[bold green]✅ SAFE[/bold green] (tokens ~ {guard.token_count})")

    prompt_payload = build_prompt(guard.sanitized_text, version=version)
    records = []

    for provider in providers:
        out, val = run_model_with_retry(provider, prompt_payload.full_prompt, prompt_payload.template_version)
        ai_category, ai_summary, ai_answer = "", "", ""

        if not val.is_valid:
            output_safe, syntax_ok, qa_score, decision = False, None, 0, "Reject"
            qa_reason = f"Invalid JSON ({val.error_type}): {val.error_message}"
            console.print(f"  [red]✗ {out.model_name}[/red] -> {qa_reason} -> [bold red]Reject[/bold red]")
        else:
            ai_category = val.parsed_json.get("category", "")
            ai_summary = val.parsed_json.get("summary", "")
            ai_answer = val.parsed_json.get("answer", "")
            qa = evaluate_answer(guard.sanitized_text, ai_answer)
            output_safe, syntax_ok, qa_score, decision, qa_reason = (
                qa.output_safe, qa.code_syntax_ok, qa.relevance_score, qa.decision, qa.reason
            )
            color = "green" if decision == "Accept" else ("yellow" if decision == "Fix" else "red")
            console.print(
                f"  [{color}]● {out.model_name}[/{color}] ({out.latency_ms}ms) -> JSON OK (retries={val.retries_used}) "
                f"-> QA {qa_score}/100 -> [bold {color}]{decision}[/bold {color}] ({qa_reason})"
            )
            if show_answer:
                console.print(f"    [bold]Summary:[/bold] {ai_summary}")
                console.print(f"    [bold]Answer:[/bold]\n{ai_answer}\n")

        records.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "scenario": scenario_name,
            "guard_status": guard.status,
            "prompt_version": prompt_payload.template_version,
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
        })
    return records


def _save_run_reports(records, mode: str, redaction_results=None):
    run_dir = create_run_report_dir(mode)
    if redaction_results is not None:
        generate_redaction_report(redaction_results, output_dir=run_dir)
    generate_model_comparison_report(records, output_dir=run_dir)
    generate_qa_audit_report(records, output_dir=run_dir)
    generate_llm_result_report(records, output_dir=run_dir)
    save_audit_log(records, output_dir=run_dir)
    console.print(f"[bold green]✔ Đã xuất báo cáo (không ghi đè) tại: {run_dir}[/bold green]")


def run_all_benchmarks(use_ai_guard: bool = False):
    samples = json.loads(DEFAULT_SAMPLES_PATH.read_text(encoding="utf-8"))
    redaction_results = []
    for s in samples:
        g = run_safety_check(s["text"], use_ai_guard=use_ai_guard)
        redaction_results.append({
            "id": s["id"], "lang": s.get("lang", "vi"), "expected": s["expected"],
            "actual": g.status, "redactions": g.redactions, "reason": g.reason or "",
        })

    all_runs = []
    all_runs += run_single_pipeline("safe_s01_v1", samples[0]["text"], version="v1", use_ai_guard=use_ai_guard, show_answer=False)
    all_runs += run_single_pipeline("safe_s01_v2", samples[0]["text"], version="v2", use_ai_guard=use_ai_guard, show_answer=False)
    all_runs += run_single_pipeline("redacted_s05", samples[4]["text"], version="v2", use_ai_guard=use_ai_guard, show_answer=False)
    all_runs += run_single_pipeline("blocked_s09", samples[8]["text"], version="v2", use_ai_guard=use_ai_guard, show_answer=False)

    _save_run_reports(all_runs, mode="RUN_ALL", redaction_results=redaction_results)

    table = Table(title="Safe AI Pipeline Benchmark Summary")
    for col in ["Scenario", "Prompt", "Model", "JSON", "QA Score", "Decision"]:
        table.add_column(col)
    for r in all_runs:
        table.add_row(
            r["scenario"], r["prompt_version"], r["model"],
            "OK" if r["json_valid"] else "FAIL", f"{r['qa_score']}/100", r["decision"],
        )
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="General-Purpose Safe AI Assistant Pipeline CLI")
    parser.add_argument("--run-all", action="store_true", help="Chạy benchmark toàn bộ và lưu vào data/reports/")
    parser.add_argument("--input", type=str, help="Nhập trực tiếp bất kỳ câu hỏi nào")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="Phiên bản prompt (mặc định: v2)")
    parser.add_argument("--ai-guard", action="store_true", help="Bật Lớp 2 AI Semantic Guard (hiểu đa ngôn ngữ)")
    args = parser.parse_args()

    if args.run_all:
        run_all_benchmarks(use_ai_guard=args.ai_guard)
    elif args.input:
        records = run_single_pipeline("custom_prompt", args.input, version=args.version, use_ai_guard=args.ai_guard, show_answer=True)
        _save_run_reports(records, mode="CUSTOM")
    else:
        user_text = input("Nhập câu hỏi bất kỳ của bạn: ").strip()
        records = run_single_pipeline("interactive", user_text, version=args.version, use_ai_guard=args.ai_guard, show_answer=True)
        _save_run_reports(records, mode="INTERACTIVE")


if __name__ == "__main__":
    main()