import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

CONFIG_DIR = BASE_DIR / "config"
PROMPTS_DIR = CONFIG_DIR / "prompts"
SCHEMAS_DIR = CONFIG_DIR / "schemas"
RESPONSE_SCHEMA_PATH = SCHEMAS_DIR / "response_schema.json"

DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
# Trên Vercel chỉ cho phép ghi file vào /tmp
REPORTS_DIR = Path("/tmp/reports") if os.getenv("VERCEL") else (DATA_DIR / "reports")
DEFAULT_SAMPLES_PATH = SAMPLES_DIR / "samples.json"