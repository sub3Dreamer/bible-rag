# Bible RAG 개발 현황 및 기술 인수인계

기준일 2026-12-14. 기존 대화 및 보고된 실행 결과를 정리한 스냅샷이다. 현재 로컬 저장소 HEAD와 파일 내용을 직접 확인한 것은 아니므로 Agent 첫 작업에서 코드와 대조한다.

## 프로젝트 및 환경
- 저장소 sub3Dreamer/bible-rag. Windows VSCode, Conda bible-rag, Python 3.12.15. 회사 PC RTX4060 8GB, Ollama qwen2.5:3b GPU 실행 확인 이력. 집 PC 8GB RAM CPU 환경. 환경 차이를 기록한다.
- KRV 66권 31,101절, 6,703개 청크(장 내부 5절 단위). ID 예: krv:PSA:23:1-5. SQLite data/bible.db. 원문은 crizin/bible-db의 holybible JSONL 기반. 라이선스/원본 revision 확인은 남아 있다.
- LocalE5Embeddings: intfloat/multilingual-e5-small, CPU, 384차원, query:/passage: 접두어, normalize_embeddings=True. ChromaDB 1.5.9, data/chroma_local, collection bible_krv_e5_small_ef500. 이름과 실제 설정은 다름: l2, ef_construction=100, ef_search=100(복원 예정/보고 기준), max_neighbors=16. 실제 설정 재확인 필요.
- ExactDenseRetriever: 저장된 벡터를 읽어 ID 정렬, float64 NumPy squared L2 또는 cosine, stable argsort, 번역 필터, snapshot 방식. 인덱스 변경 후 재생성 필요. ANN 비교 옵션 유지.
- BM25Retriever: rank_bm25 BM25Okapi, 한글/영문/숫자 정규식 토큰화, 양수 점수, 번역 필터. HybridRetriever: 두 후보 리스트 RRF, 기본 exact/50/10/top5, DI 지원. fusion.py의 동점 처리 및 기존 인터페이스 유지.
- BibleRAG 서비스: 검색→자료 번호 컨텍스트→BibleGenerator(ChatOllama JSON)→출처/evidence 검증. 공백 정규화한 정확 인용 검사, source_ids와 유효 evidence ID 집합 일치 요구, 실패 시 답변 보류. 정확 인용이 의미적 근거성을 보장하지는 않는다.
- 주요 경로: app/rag/{exact_retriever,retriever,bm25_retriever,hybrid_retriever,fusion,evaluator,service}.py, scripts/evaluate_hybrid_retrieval.py, scripts/debug_dense_stability.py, scripts/debug_retrieval_stability.py, scripts/set_hnsw_config.py, app/utils/bible_verse.py, tests/. 실제 경로 확인.

## 평가 기준
- data/evaluation/questions_v3.jsonl: 총50, dev30/test20, answerable45/unanswerable5. dev answerable28, 제외2. SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8.
- v2 flat AND, v3 OR-of-AND relevant_groups. Hit/MRR은 어느 대안의 범위든 겹치면 인정. Range Recall은 대안별 범위 적중 비율 최대, Verse Recall은 대안별 고유 절 커버리지 최대, Full Coverage는 하나의 대안 전체 충족. 두 recall 최대값이 다른 대안에서 나올 수 있다. 검색 평가는 unanswerable 제외.
- 기본 실행: python -m scripts.evaluate_hybrid_retrieval --dataset data/evaluation/questions_v3.jsonl (실제 CLI 확인). --dense-backend exact/ann, --candidate-k, --rrf-k, --top-k, --split, --grid-search 지원 이력. grid test 금지. 기본 dataset은 호환성을 위해 v2일 수 있으므로 반드시 v3 명시.

## 최신 검색 Baseline (Exact 50/10, top5)
| 지표 | 값 |
|---|---:|
| Hit@5 | 0.785714 (22/28) |
| MRR@5 | 0.610714 |
| Range Recall@5 | 0.767857 |
| Verse Recall@5 | 0.641632 |
| Full Coverage@5 | 0.464286 (13/28) |
| 평균 검색 시간 | 35.90ms (두 실행 평균) |
| P95 | 42.70 / 42.63ms |

20261214_142921_278326 및 20261214_143014_115755 결과: 두 독립 실행의 28/28 ordered Top5 ID 및 시간 제외 평가 필드 일치. 13 full / 9 partial / 6 miss. 동일 환경 결과이며 다른 환경/전체 후보 재현성까지 보장하지 않는다.
실패 ID: q008 탕자, q017 지혜, q018 다윗과 골리앗, q019 선한 사마리아인, q021 은혜, q027 십계명. q018 제외 나머지 5개는 이전 28개 grid 조합 모두 실패. 직접 인용 7/7, 참조 3/3, 의미 5/6, 복합 2/3, 서사 2/3, 신학 2/3, 비유 1/3 hit. 서사/신학/비유 full coverage 0. 소표본 주의.

## 주요 실험 및 의사결정
- 기존 ANN 100/20: Hit .75, MRR .588690, Range .75, Verse .633540, Full .464286, 평균60.22ms. Exact 100/20: .75/.597619/.75/.659050/.5, 평균36.27ms. Exact 3회 ordered top5 28/28 일치. 검색 시간 약40% 감소(환경 한정).
- ANN 독립 프로세스에서 ef_search100 기준 Exact 대비 Recall@5 .9214, @10 .9000, @100 .7868; ef1000에서 1/.9964/.9982. 동일 프로세스 modify 실험에서는 ef 변경 효과 관측 안 됨. 내부 캐시 원인은 확정하지 않음. ef1000 Hybrid 100/20 집계는 Exact와 동일, 평균61.54ms. Exact 기본 선택, ANN 옵션 유지. ef_search100 복원 여부 확인.
- Exact grid: candidate 10/20/50/100 × RRF 1/5/10/20/40/60/100, 784 검색. 50/10은 Hit 우선 lexicographic 선택. 50/20은 Hit .75, MRR .633333, Verse .6538, Full .5로 일부 지표 우위. 100/10은 Hit .785714, MRR .597619. 50/10은 모든 지표 최적이 아니라 명시적 trade-off. 추후 context expansion 검증 필요.
- 이전 10문항: OpenAI Dense Hit .4, local E5 Dense .7(환경별 .6), BM25 .6, Hybrid .8. v3 28문항과 직접 비교 금지.
- CPU cross-encoder mmarco-mMiniLMv2-L12-H384-v1: 후보50, 목자 rank2→1, 탕자45→15, 약5.4초/질문. 미통합. 자동 qwen2.5:3b query expansion은 참조 환각 및 검색 개선 실패. 수동 oracle expansion은 개선되었으나 일반화 근거 아님. 가중 multi-query도 개선 실패. 무조건 재도입하지 않는다.
- 생성 초기 실험: 정확 인용 검사에도 관련 없는 비유를 답한 사례 있음. 창조 순서/믿음과 행함 해석 오류 및 거절 사례. 의미 검증 필요. 최신 Exact 기본 경로의 생성 통합 테스트 미완료.

## 테스트 및 미해결 사항
- 최근 python -m pytest -v: 7 passed (24.96s). pytest.ini testpaths=tests로 scripts/test_evaluator.py와 tests/test_evaluator.py 이름 충돌 회피. 과거 standalone 평가 테스트 40개 통과 이력 있으나 현재 7개에 모두 포함되지 않음. 위치 확인 및 정식 테스트로 통합 필요.
- Gold v3 구조 및 SQLite 검증 50/50 통과 이력. 의미적 정답 적절성은 별도 검토 필요. q028/q016/q004/q020 등 검토 후보, q023은 5×5절 컨텍스트보다 긴 근거. 원문은 Agent에 노출하지 않는다.
- FastAPI/LangGraph/UI는 아직 본격 구현 전. README와 실제 구축 명령, 의존성 목록, 보안 및 라이선스 검토 필요.

## 바로 다음 작업
ROADMAP.md 5단계 첫 항목: 개별 검색기 평가 및 후보 깊이 진단. 기존 runner/evaluator 재사용, 동일 dev v3, 동일 top5. Gold 후보 존재/최초 순위/coverage와 fusion 손실을 분석한다. 새로운 모델이나 기본 설정 변경은 하지 않는다. 실제 실행 전 원문 출력 여부를 확인하고 안전한 집계 출력으로 제한한다.

## 기록 갱신 규칙
이후 작업마다 날짜, 변경 파일, 설정, 데이터셋 해시, 실행 명령, 실제 결과, 실패/제약, 결정 및 다음 작업을 추가한다. 과거 결과를 덮어쓰지 않고 새 baseline의 근거를 남긴다.
