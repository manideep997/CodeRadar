"""FastAPI app. The search corpus stays local; no code is executed."""
from pathlib import Path
import json
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from .data import load_rows
from .neural import DualEncoder
from .search import SearchIndex

def create_app(data=Path("data"), artifacts=Path("artifacts")):
    data, artifacts = Path(data), Path(artifacts)
    @asynccontextmanager
    async def lifespan(app):
        try:
            rows = load_rows(data / "pairs.jsonl")
            metrics = json.loads((artifacts / "metrics.json").read_text())
            app.state.index = SearchIndex(rows, DualEncoder.load(artifacts / "model.npz"), metrics["hybrid_neural_weight"])
            app.state.metrics = metrics
        except FileNotFoundError:
            app.state.index = None
            app.state.metrics = None
        yield
    app = FastAPI(title="CodeRadar", version="0.1.0", lifespan=lifespan)
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")
    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(static / "index.html")
    @app.get("/api/health")
    def health(request: Request):
        index = request.app.state.index
        return {"ready":index is not None, "documents":len(index.rows) if index else 0}
    @app.get("/api/metrics")
    def metrics(request: Request):
        if request.app.state.metrics is None:
            raise HTTPException(503, "Run coderadar prepare and coderadar train first.")
        return request.app.state.metrics
    @app.get("/api/search")
    def search(request: Request, q: str=Query(min_length=2,max_length=300),
               k: int=Query(5,ge=1,le=50), mode: str=Query("hybrid",pattern="^(hybrid|lexical|neural)$")):
        if not q.strip():
            raise HTTPException(422, "Query must not be blank")
        index = request.app.state.index
        if index is None:
            raise HTTPException(503, "Run coderadar prepare and coderadar train first.")
        return {"query": q, "mode":mode, "results":index.search(q,k,mode)}
    return app

app = create_app(Path(os.getenv("CODERADAR_DATA","data")), Path(os.getenv("CODERADAR_ARTIFACTS","artifacts")))
