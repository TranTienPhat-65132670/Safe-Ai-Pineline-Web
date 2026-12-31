from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from src.settings import BASE_DIR
from src.web_service import RunRequest, get_samples_data, execute_pipeline

app = FastAPI(title="Safe AI Assistant Pipeline API", redirect_slashes=False)


@app.get("/", response_class=HTMLResponse)
def serve_home():
    html_path = BASE_DIR / "public" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/samples")
@app.get("/samples")
def get_samples():
    return get_samples_data()


@app.post("/api/run")
@app.post("/run")
def run_pipeline_api(req: RunRequest):
    try:
        return execute_pipeline(req)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(e).__name__}: {e}"},
        )
