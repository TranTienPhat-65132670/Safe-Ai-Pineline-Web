from fastapi import FastAPI
from src.web_service import get_samples_data

app = FastAPI(title="Safe AI Pipeline - Samples API", redirect_slashes=False)


@app.get("/api/samples")
@app.get("/samples")
@app.get("/")
@app.get("/{full_path:path}")
def get_samples(full_path: str = ""):
    return get_samples_data()
