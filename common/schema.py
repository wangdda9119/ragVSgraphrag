"""
common/schema.py
================
양 팀(RAG / GraphRAG)이 반드시 동일하게 준수해야 하는 입출력 계약.
이 계약 덕분에 eval/run.py 가 두 시스템을 똑같이 호출하고
답변·속도·토큰을 공정하게 측정할 수 있다.

규칙:
- 두 팀 모두 FastAPI 엔드포인트 `POST /answer` 를 노출한다.
- 요청은 AnswerRequest, 응답은 AnswerResponse 스키마를 따른다.
- 토큰/지연은 각 팀이 자기 파이프라인 안에서 측정해 응답에 담는다.
  (eval 쪽에서도 wall-clock latency 를 독립 측정해 교차검증)
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Optional


class AnswerRequest(BaseModel):
    question: str = Field(..., description="사용자 질문")
    # 심사 재현성을 위해 생성 온도 등은 고정값 권장 (config에서 관리)


class Citation(BaseModel):
    """답변 근거가 된 조문/출처. 출처 정확성 평가에 사용."""
    source: str = Field(..., description="예: '부가가치세법 제12조 제1항'")
    snippet: Optional[str] = Field(None, description="실제 인용된 텍스트 일부")


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # 검색·요약 등 중간 LLM 호출 토큰도 모두 누적할 것 (GraphRAG는 특히 중요)
    total_tokens: int = 0


class AnswerResponse(BaseModel):
    answer: str
    citations: List[Citation] = []
    tokens: TokenUsage
    latency_ms: float = Field(..., description="파이프라인 내부 측정 지연(ms)")
    system: str = Field(..., description="'rag' 또는 'graphrag'")
    # 디버깅/회고용: 검색된 컨텍스트 개수, 그래프 홉 수 등 자유 메타
    meta: dict = {}
