"""
graphrag/pipeline.py  —  GraphRAG팀(본인) 작업 파일
====================================================
Microsoft GraphRAG: corpus → 엔티티·관계 추출 → 커뮤니티 요약 →
global/local/drift 검색. 여러 조문에 걸친 다홉·종합 질문에 강하다.
너에게 유리한 질문은 이런 형태:
  "수출 재화의 증빙 서류는?"
   → 본법 제21조 → 시행령 제31조 → 시행규칙 제21조 (3홉 위임 사슬)
  "이 법 전체에서 대통령령에 위임된 사항은?"  → global search

인덱싱 전략(핵심):
  graphrag index 는 시간이 걸리므로 **수업 전에 미리 빌드**해
  graphrag/index/ 에 parquet 결과를 커밋한다. 학생은 쿼리만 한다.

한국어 주의:
  graphrag 는 기본 영어로 색인. settings.yaml 의 추출 프롬프트를
  한국어로 튜닝해야 엔티티가 한글 조문명으로 잡힌다. (graphrag/prompts/)

토큰 공정성 주의:
  global/drift search 는 커뮤니티 요약을 훑어 LLM 호출이 많다.
  *모든* 중간 호출 토큰을 누적해야 RAG와 공정 비교가 된다.
"""
from __future__ import annotations
from pathlib import Path
from common.schema import AnswerResponse, Citation
from common.metrics import measure_latency, TokenCounter

INDEX_DIR = Path(__file__).resolve().parent / "index"   # 사전 빌드 parquet 캐시


class GraphRagPipeline:
    def __init__(self, method: str = "local") -> None:
        """method: 'local'(특정 엔티티 주변) / 'global'(전체 주제) / 'drift'(혼합)"""
        self.method = method
        # TODO: graphrag 사전 빌드 결과 로드.
        #   - entities / relationships / community_reports parquet 읽기
        #   - 또는 graphrag 라이브러리의 query API 사용
        self._load_index()

    def _load_index(self) -> None:
        # TODO: INDEX_DIR 의 parquet 들을 로드.
        #   사전 빌드가 없다면 README의 빌드 절차로 먼저 생성.
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                f"{INDEX_DIR} 없음. 먼저 `graphrag index` 로 빌드 후 커밋하세요. "
                "절차는 graphrag/README.md 참고.")

    def answer(self, question: str) -> AnswerResponse:
        tokens = TokenCounter()
        with measure_latency() as t:
            # TODO: graphrag query 실행 (self.method).
            #   - local: 질문 엔티티 주변 이웃 + 텍스트 단위 모아 생성
            #   - global: 커뮤니티 요약 map-reduce 로 종합
            #   - 각 LLM 호출 usage 를 tokens.add_from_openai(...) 로 누적
            answer_text = "TODO: graphrag 생성 답변"
            citations: list[Citation] = []  # TODO: 근거 엔티티/조문 source 채우기
        return AnswerResponse(
            answer=answer_text,
            citations=citations,
            tokens=tokens.to_usage(),
            latency_ms=t["latency_ms"],
            system="graphrag",
            meta={"method": self.method},
        )
