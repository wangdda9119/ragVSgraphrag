"""
rag/app.py  —  RAG팀 FastAPI 서버 (:8001)
실행: python -m rag.app
"""
from __future__ import annotations
from fastapi import FastAPI
from common.schema import AnswerRequest, AnswerResponse
from rag.pipeline import RagPipeline

app = FastAPI(title="RAG team")
_pipeline: RagPipeline | None = None


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RagPipeline()
    return _pipeline


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest) -> AnswerResponse:
    return get_pipeline().answer(req.question)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "system": "rag"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
