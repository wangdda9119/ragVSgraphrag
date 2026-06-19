# Legal RAG vs GraphRAG Hackathon

세법(부가가치세법 본법+시행령+시행규칙) 데이터를 두고 **RAG팀(3명)** 과 **GraphRAG팀(1명)** 이
같은 코퍼스로 각각 시스템을 구축하고, 서로 만든 테스트 질문에 답한 뒤
Claude / Gemini / GPT 3개 심판 LLM의 교차 심사로 승부를 가린다.

## 무엇을 비교하나
- **RAG**: 문서를 청크로 쪼개 벡터 유사도로 검색. 단일 조문 포인트 조회에 강함.
- **GraphRAG**: 엔티티·관계를 추출해 지식그래프 + 커뮤니티 요약을 만들어 검색.
  여러 조문에 걸친 다홉(multi-hop)·종합 질문에 강함. 단, 토큰 소비가 큼.

> 학습 목표: "GraphRAG가 항상 이기는 게 아니라, **질문의 형태(shape)** 에 따라
> 우위가 갈린다"를 데이터로 체감한다.

## 평가 기준 (4축)
| 축 | 측정 | 비중(권장) |
|----|------|-----------|
| 답변 품질 | 3개 심판 LLM 교차 심사 다수결 | 50% |
| 답변 속도 | end-to-end latency (초) | 20% |
| 토큰 사용량 | prompt+completion 토큰 합 | 20% |
| 출처 정확성 | 인용 조문이 실제 근거인지 | 10% |

비중은 킥오프에서 합의 후 `eval/config.yaml`에서 조정.

## 디렉터리 구조
```
legal-rag-hackathon/
├── README.md
├── BRANCHING.md            # 브랜치 전략 (반드시 읽기)
├── data/
│   ├── download_law.py     # 법령 다운로드 스크립트 (사전 실행, 결과 커밋)
│   └── corpus/             # 다운로드된 법령 텍스트 (main에 포함)
├── common/
│   ├── schema.py           # 공통 입출력 계약 (양 팀 필수 준수)
│   └── metrics.py          # 토큰/지연 측정 유틸
├── rag/                    # RAG팀 작업 폴더
│   ├── app.py              # FastAPI: POST /answer 구현
│   └── pipeline.py         # 검색+생성 로직 (팀이 채움)
├── graphrag/               # GraphRAG팀 작업 폴더
│   ├── app.py              # FastAPI: POST /answer 구현
│   ├── index/              # 사전 빌드된 그래프 인덱스 캐시 (커밋)
│   └── pipeline.py         # 검색+생성 로직 (본인이 채움)
├── eval/
│   ├── questions_rag.jsonl     # RAG팀이 만든 질문 (자기에게 유리하게)
│   ├── questions_graphrag.jsonl# GraphRAG팀이 만든 질문
│   ├── run.py              # 양 시스템 호출 → 답변·속도·토큰 수집
│   └── judge.py            # Claude/Gemini/GPT 교차 심사 + 집계
└── requirements.txt
```

## 3시간 타임라인
| 시간 | 단계 |
|------|------|
| 0:00–0:20 | 킥오프 · RAG/GraphRAG 미니강의 · 평가기준 합의 |
| 0:20–0:35 | `main` 클론 · 데이터/인덱스 확인 · 브랜치 분기 |
| 0:35–2:00 | **병렬 개발** (RAG 3명 / GraphRAG 1명) |
| 2:00–2:20 | 질문지 10개씩 작성·교환 |
| 2:20–2:40 | `eval/run.py` 실행 · 답변/속도/토큰 로깅 |
| 2:40–3:00 | `eval/judge.py` 교차심사 · 집계 · 강점 회고 |

## 빠른 시작
```bash
git clone <repo> && cd legal-rag-hackathon
pip install -r requirements.txt
# 데이터/인덱스는 이미 커밋되어 있음 (재다운로드 불필요)
python -m rag.app        # :8001
python -m graphrag.app   # :8002
python eval/run.py       # 두 엔드포인트 호출, 결과 수집
python eval/judge.py     # 심사·집계
```
