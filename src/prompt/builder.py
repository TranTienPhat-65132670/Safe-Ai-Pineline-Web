from typing import List
import yaml
from src.models import PromptPayload
from src.settings import PROMPTS_DIR


def list_available_templates() -> List[str]:
    if not PROMPTS_DIR.exists():
        return []
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.yaml"))


def build_prompt(sanitized_input: str, version: str = "v2", template_prefix: str = "general") -> PromptPayload:
    file_path = PROMPTS_DIR / f"{template_prefix}_{version}.yaml"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy template '{file_path.name}'. Hiện có: {list_available_templates()}"
        )

    tpl = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    raw_instruction = str(tpl.get("task_instruction", ""))
    instruction = raw_instruction.replace("{user_input}", sanitized_input)
    instruction = instruction.replace("{{", "{").replace("}}", "}")

    role = str(tpl.get("role", "")).strip()
    context = str(tpl.get("context", "")).strip()

    full_prompt = (
        f"### ROLE\n{role}\n\n"
        f"### CONTEXT\n{context}\n\n"
        f"### TASK\n{instruction.strip()}"
    )
    return PromptPayload(
        template_version=tpl.get("version", f"{template_prefix}_{version}"),
        full_prompt=full_prompt,
    )