# 브랜치 전략

## 원칙
- `main` 에는 **공통 자산만**: 데이터(`data/`), 공통 계약(`common/`),
  평가 하니스(`eval/`), 사전 빌드 인덱스(`graphrag/index/`).
- 각 팀은 **자기 폴더만** 건드린다 → 머지 충돌이 원천적으로 안 난다.
  - RAG팀 → `rag/` 폴더만
  - GraphRAG팀 → `graphrag/` 폴더만 (index 제외, 이미 main에 있음)
- 질문지(`eval/questions_*.jsonl`)는 각 팀이 **자기 파일만** 수정.

## 흐름
```bash
# 0) 공통: main 최신화
git checkout main && git pull

# 1) 팀별 브랜치 생성
git checkout -b feat/rag        # RAG팀
git checkout -b feat/graphrag   # GraphRAG팀

# 2) 자기 폴더에서 개발 → 커밋
git add rag/                    # (RAG팀)
git commit -m "rag: 벡터검색+생성 구현"
git push -u origin feat/rag

# 3) 개발 종료 후 main 으로 머지
git checkout main
git merge feat/rag --no-ff      # 폴더가 달라 충돌 없음
git merge feat/graphrag --no-ff

# 4) 통합된 main 에서 평가 실행
python -m rag.app &             # :8001
python -m graphrag.app &        # :8002
python eval/run.py
python eval/judge.py
```

## 충돌이 나는 유일한 지점
`eval/results.jsonl`, `eval/verdict.json` 같은 **산출물**.
→ `.gitignore` 에 넣어 커밋하지 않는다(이미 처리됨).

## 권장 커밋 규칙
- `rag:` / `graphrag:` / `eval:` / `data:` 접두사로 영역 표시.
- 작은 단위로 자주 커밋(개발 시간 90분, 막판 통합 리스크 최소화).
