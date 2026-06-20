"""
graphrag/app.py  —  GraphRAG팀 FastAPI 서버 (:8002)
실행: python -m graphrag.app
쿼리 method 는 환경변수 GRAPHRAG_METHOD=local|global|drift 로 전환.
"""
from __future__ import annotations
import os
from fastapi import FastAPI
from common.schema import AnswerRequest, AnswerResponse
from graphrag.pipeline import GraphRagPipeline

app = FastAPI(title="GraphRAG team")
_pipeline: GraphRagPipeline | None = None


def get_pipeline() -> GraphRagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = GraphRagPipeline(method=os.environ.get("GRAPHRAG_METHOD", "local"))
    return _pipeline


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest) -> AnswerResponse:
    return get_pipeline().answer(req.question)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "system": "graphrag"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
