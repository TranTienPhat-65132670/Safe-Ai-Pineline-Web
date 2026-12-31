import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from src.settings import REPORTS_DIR


def create_run_report_dir(mode: str) -> Path:
    timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    safe_mode = mode.strip().upper().replace(" ", "_").replace("-", "_")
    run_dir = REPORTS_DIR / f"{timestamp}_{safe_mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _resolve_dir(output_dir: Optional[Path]) -> Path:
    target = output_dir or REPORTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _format_table(headers: List[str], rows: List[List[Any]]) -> List[str]:
    str_rows = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in str_rows)) if str_rows else len(headers[i])
        for i in range(len(headers))
    ]
    fmt = lambda row: "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    return [fmt(headers), sep, *(fmt(r) for r in str_rows)]


def save_audit_log(records: List[Dict[str, Any]], output_dir: Optional[Path] = None):
    target = _resolve_dir(output_dir)
    (target / "audit_log.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def generate_redaction_report(results: List[Dict[str, Any]], output_dir: Optional[Path] = None):
    target = _resolve_dir(output_dir)
    headers = ["Sample", "Lang", "Expected", "Actual", "Pipeline Action", "Redactions / Reason"]
    rows = []
    for r in results:
        action = "STOPPED (No LLM call)" if r["actual"] == "blocked" else "PROCEED"
        detail = ", ".join(r["redactions"]) if r["redactions"] else r["reason"]
        rows.append([r["id"], r.get("lang", "vi"), r["expected"], f"**{r['actual']}**", action, detail])
    lines = [
        "# Redaction & Safety Check Report",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        *_format_table(headers, rows),
    ]
    (target / "redaction_report.md").write_text("\n".join(lines), encoding="utf-8")


def generate_model_comparison_report(runs: List[Dict[str, Any]], output_dir: Optional[Path] = None):
    target = _resolve_dir(output_dir)
    headers = ["Scenario", "Prompt", "Model", "Latency (ms)", "Tokens", "JSON", "Retries", "QA Score", "Decision"]
    rows = [
        [
            r["scenario"], f"`{r['prompt_version']}`", r["model"], r["latency_ms"], r["tokens"],
            "PASS" if r["json_valid"] else "FAIL", r["retries"], f"{r['qa_score']}/100", f"**{r['decision']}**",
        ]
        for r in runs
    ]
    lines = [
        "# Model Comparison Report",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        *_format_table(headers, rows),
    ]
    (target / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def generate_qa_audit_report(runs: List[Dict[str, Any]], output_dir: Optional[Path] = None):
    target = _resolve_dir(output_dir)
    headers = ["Run ID", "Scenario", "Model", "Output Safe", "Code AST", "Relevance", "Decision", "QA Reason"]
    rows = []
    for idx, r in enumerate(runs, 1):
        ast_val = "N/A" if r.get("code_syntax_ok") is None else ("PASS" if r["code_syntax_ok"] else "FAIL")
        rows.append([
            f"RUN-{idx:02d}", r["scenario"], r["model"],
            "PASS" if r.get("output_safe") else "FAIL / N/A",
            ast_val, f"{r['qa_score']}/100", f"**{r['decision']}**", r.get("qa_reason", ""),
        ])

    models = sorted({r["model"] for r in runs if r.get("model") and r["model"] != "NONE (Blocked)"})
    model_names = ", ".join(models) if models else "No model executed"
    attr_lines = _format_table(
        ["Tool / Model", "Purpose", "Human Written / Reviewed Parts"],
        [[model_names, "General Safe AI Assistant Pipeline", "Hybrid Guard/Redact, YAML Prompts, Pure-Python Validator, Universal QA Gate & Non-Overwrite Reports"]],
    )
    lines = [
        "# QA/QC Gate & AI Attribution Report",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 1. QA/QC Run Results",
        *_format_table(headers, rows),
        "",
        "## 2. AI Attribution",
        *attr_lines,
    ]
    (target / "qa_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def generate_llm_result_report(runs: List[Dict[str, Any]], output_dir: Optional[Path] = None):
    target = _resolve_dir(output_dir)
    lines = [
        "# LLM Output Results (Summary & Full Answer)",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    for idx, r in enumerate(runs, 1):
        lines += [
            f"## RUN-{idx:02d}: `{r['scenario']}` | Model: `{r['model']}` | Prompt: `{r['prompt_version']}`",
            f"- **Decision:** **{r['decision']}** (Relevance: `{r['qa_score']}/100`, Latency: `{r['latency_ms']} ms`, Retries: `{r['retries']}`)",
            f"- **QA Note:** {r.get('qa_reason', '')}",
        ]
        if r.get("guard_status") == "blocked":
            lines += [f"- **Blocked Reason:** {r.get('reason', '')}", ""]
            continue
        if not r.get("json_valid"):
            lines += ["- **Output:** Invalid JSON after max retries -> Rejected.", ""]
            continue
        lines += [
            f"- **Category:** `{r.get('ai_category', '')}`",
            f"- **Summary:** {r.get('ai_summary', '')}",
            "",
            "### Answer:",
            r.get("ai_answer", ""),
            "",
        ]
    (target / "result_LLM.md").write_text("\n".join(lines), encoding="utf-8")