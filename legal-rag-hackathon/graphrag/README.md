# GraphRAG 인덱스 사전 빌드 (수업 전 1회)

`graphrag index` 는 시간·토큰을 많이 쓰므로 **수업 전에 미리 빌드**해
`graphrag/index/` 의 parquet 결과를 레포에 커밋한다. 학생은 쿼리만 한다.

## 절차
```bash
pip install graphrag

# 1) 작업 루트 준비 (corpus 텍스트를 input 으로)
mkdir -p graphrag/_work/input
cp data/corpus/all_articles.txt graphrag/_work/input/

# 2) 초기화 → settings.yaml, .env 생성
graphrag init --root graphrag/_work

# 3) .env 에 API 키 설정
echo "GRAPHRAG_API_KEY=sk-..." > graphrag/_work/.env

# 4) ⚠️ 한국어 튜닝: settings.yaml 의 추출 프롬프트 언어를 한국어로.
#    graphrag prompt-tune --root graphrag/_work --language Korean
#    (엔티티가 영어로 잡히는 문제 방지)

# 5) 인덱싱
graphrag index --root graphrag/_work

# 6) 산출 parquet 를 커밋 대상 위치로 복사
cp graphrag/_work/output/*.parquet graphrag/index/

# 7) 쿼리 테스트
graphrag query --root graphrag/_work --method local  --query "수출 증빙 서류는?"
graphrag query --root graphrag/_work --method global --query "대통령령에 위임된 사항은?"
```

## 검색 모드 (수업 핵심 시연 포인트)
- **local**: 특정 엔티티 주변 이웃 + 관련 텍스트. 다홉 조문 추적에 강함.
- **global**: 커뮤니티 요약을 map-reduce 로 종합. "이 법 전체에서 ~경향" 같은
  거시 질문에 강함. RAG가 절대 못 하는 영역 → GraphRAG 우위 시연용.
- **drift**: global+local 혼합. 토큰 소비 큼 → 평가에서 토큰 축 불리.

> 토큰 누적 주의: 모든 중간 LLM 호출 usage 를 합산해야 RAG와 공정 비교.
