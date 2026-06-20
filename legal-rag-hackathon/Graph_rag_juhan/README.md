# Graph_rag_juhan — 규칙기반 GraphRAG (부가가치세법)

GraphRAG팀(juhan) 작업 폴더. **그래프(노드·엣지)는 LLM 없이 규칙 기반으로 구축**하고,
답변 생성에만 GPT를 사용한다. 법령 텍스트의 상호참조(`법 제N조`, `영 제N조`,
`대통령령으로 정한다` 등)가 매우 규칙적이라 정규식으로 정확하게 그래프를 만들 수 있다.

> 설계 의도: LLM 엔티티/관계 추출(301조문 × 수백 회 호출)은 비용·시간이 크다.
> 추출은 규칙 기반으로 0원·수초에 끝내고, GPT는 **마지막 답변 생성**에만 쓴다.

## 파이프라인

```
data/raw/*.md (실제 전문 301조문)
   │  prepare_corpus.py        ← YAML 제거, 조문 분할, [출처태그] 부착
   ▼
_work/input/*.txt              (본법85 / 시행령131 / 시행규칙85)
   │  build_graph.py           ← 정규식으로 노드·엣지 추출 (LLM 미사용)
   ▼
graph/ nodes.json · edges.json · graph.graphml · stats.json
   │  graph_rag.py             ← BM25 시드 → 다홉 엣지확장 → 컨텍스트 조립
   ▼  (+ GPT 답변 생성, 토큰 누적)
cli.py                         ← 대화형 질의응답
```

## 그래프 현황 (실측)

- **노드 518**: 조문 301 · 외부법령 214 · 법령 3
- **엣지 1,890**: 참조 613 · 외부참조 481 · 타법참조 373 · 소속 301 · 위임 120 · 시행 2
- **검증**: `시행규칙 → 시행령 → 본법` 3홉 위임 사슬 **219개** 연결 확인
  (예: 시행규칙 제2조 → 시행령 제3조 → 본법 제2조)

### 노드 스키마
| type | 설명 | 주요 속성 |
|------|------|----------|
| `article` | 조문 | law, article_no, title, text, degree |
| `law` | 법령(3) | alias(본법/시행령/시행규칙) |
| `ext_law` | 외부 인용 법령 | label |

### 엣지 스키마(관계)
| relation | 방향 | 의미 |
|----------|------|------|
| `소속` | 조문→법령 | 조문이 속한 법령 |
| `시행` | 하위법령→상위법령 | 시행령→본법, 시행규칙→시행령 |
| `참조` | 조문→조문 | 같은 법령 내 `제N조` 참조 |
| `타법참조` | 조문→조문 | `법/영/규칙 제N조` 명시 참조 = 위임사슬 핵심 |
| `위임` | 조문→법령 | `대통령령/기획재정부령으로 정한다` |
| `외부참조` | 조문→외부법령 | `「소득세법」` 등 |

## 사용법

### 1) (최초 1회) 코퍼스 변환 + 그래프 빌드 — 키 불필요
```bash
python Graph_rag_juhan/prepare_corpus.py   # data/raw → _work/input
python Graph_rag_juhan/build_graph.py      # → graph/*.json (LLM 미사용)
```

### 2) API 키 설정 — 답변 생성용
`Graph_rag_juhan/.env` 의 키를 본인 것으로 교체(이 파일은 git에 커밋되지 않음).
```
GRAPHRAG_API_KEY=sk-...     # 또는 OPENAI_API_KEY=sk-...
```

### 3) 질의응답 CLI
```bash
python Graph_rag_juhan/cli.py                        # 대화형(graph 모드)
python Graph_rag_juhan/cli.py -m flat                # 시드만(RAG 베이스라인 비교용)
python Graph_rag_juhan/cli.py -q "수출 재화의 영세율 증빙 서류는?"
```
대화 명령: `/graph` `/flat` `/hops N` `/quit`

### 4) 배치 — JSON 질문 파일 → JSON 답변
```bash
python Graph_rag_juhan/cli.py -f questions.sample.jsonl -o answers.json
```
질문 파일 포맷(`qio.py`): `.jsonl`(줄당 `{"id","question"}` 또는 평문) /
`.json`(문자열 배열, 객체 배열, 또는 `{"questions":[...]}`).

### 5) 여러 시스템 비교 — 같은 질문, 4개 시스템 답변 나란히
```bash
python Graph_rag_juhan/compare.py -f questions.sample.jsonl -o comparison
#  → comparison.json (구조화) + comparison.md (사람이 보는 비교표)
```
- 우리 GraphRAG는 `systems.json` 에 `graphrag_local` 로 등록(직접 호출).
- **팀원 RAG들이 머지되면**: 각자 `POST /answer`(공통 `common/schema.py` 계약) 서버를 띄우고,
  `systems.json` 에서 해당 항목을 `enabled:true` + `url` 지정 → 한 질문에 대해
  4개 시스템 답변/지연/토큰/근거가 한 표로 비교됨.

## 파일 구성
| 파일 | 역할 |
|------|------|
| `prepare_corpus.py` | 원문 md → 조문 단위 입력 텍스트 변환 |
| `build_graph.py` | 규칙 기반 노드/엣지 구축(LLM 미사용) |
| `graph_rag.py` | BM25 검색 + 다홉 확장 + GPT 답변 엔진 |
| `cli.py` | 대화형 + 배치(JSON) 질의응답 CLI (루트 .env 로드) |
| `qio.py` | 질문 파일 로더(jsonl/json 공용) |
| `compare.py` | 여러 시스템 답변 비교 하네스(로컬 + HTTP /answer) |
| `systems.json` | 비교 대상 시스템 레지스트리 |
| `questions.sample.jsonl` | 예시 질문(다홉·집계·관계형) |
| `graph/` | 산출 그래프(nodes/edges/graphml/stats) |
| `_work/input/` | 그래프 빌드 입력 텍스트 |

## 진행 상황
- [x] 실제 전문 301조문 확보·변환
- [x] 규칙 기반 지식그래프 구축(노드 518 / 엣지 1,890)
- [x] 위임 사슬(3홉 219개) 검증
- [x] 그래프 검색(BM25 시드 + 다홉 재랭킹)
- [x] CLI(그래프검색 + GPT 답변, 토큰/지연/근거 표시)
- [x] 배치 CLI(JSON 질문 → JSON 답변)
- [x] 다중 시스템 비교 하네스(compare.py + systems.json)
- [ ] API 키 입력 후 종단간 답변 테스트
- [ ] 팀원 RAG 머지 후 4-시스템 비교 실행

## 메모
- `_work/`의 graphrag init 산출물(settings.yaml/prompts)은 LLM 인덱싱용으로 만들었으나,
  규칙 기반 방식으로 전환하여 현재 미사용(입력 텍스트 `_work/input/`만 사용).
- 답변 모델 기본값 `gpt-4o-mini`. 변경: `cli.py --model gpt-4o` 또는 `.env`의 `GRAPHRAG_LLM_MODEL`.
