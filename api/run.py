from fastapi import FastAPI
from fastapi.responses import JSONResponse
from src.web_service import RunRequest, execute_pipeline

app = FastAPI(title="Safe AI Pipeline - Run API", redirect_slashes=False)


@app.post("/api/run")
@app.post("/run")
@app.post("/")
@app.post("/{full_path:path}")
def run_pipeline_api(req: RunRequest, full_path: str = ""):
    try:
        return execute_pipeline(req)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(e).__name__}: {e}"},
        )
