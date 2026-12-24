# Bible RAG 개발 현황 및 기술 인수인계

## 현재 실행 사양 (2026-12-24)

Windows 11 x64, Conda Python 3.12.15, pip 26.2.2, Ollama 0.40.25. 8000·8012 공통 생성 모델은 Qwen3.5 9B이며 기본 검색은 E5-small + BM25 + RRF다. BGE-M3는 별도 비교용이다. 12단계까지 검증을 마쳤으며 실험 검색은 8012에서 사용한다. [실행 안내](README.md) · [환경 및 선택 기능](docs/environment.md)

이하 2026-12-14 초기 스냅샷과 이후 날짜별 개발 기록을 보존한다. 이전 모델과 당시 실험 수치는 해당 시점의 기록이다.

## 초기 프로젝트 및 환경
- 저장소 sub3Dreamer/bible-rag. Windows VSCode, Conda bible-rag, Python 3.12.15. Ollama qwen2.5:3b GPU 실행 확인 이력. 환경 차이를 기록한다.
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

## 개별 평가 착수 전 계획
ROADMAP.md 5단계 첫 항목: 개별 검색기 평가 및 후보 깊이 진단. 기존 runner/evaluator 재사용, 동일 dev v3, 동일 top5. Gold 후보 존재/최초 순위/coverage와 fusion 손실을 분석한다. 새로운 모델이나 기본 설정 변경은 하지 않는다. 실제 실행 전 원문 출력 여부를 확인하고 안전한 집계 출력으로 제한한다.

## 기록 갱신 규칙
이후 작업마다 날짜, 변경 파일, 설정, 데이터셋 해시, 실행 명령, 실제 결과, 실패/제약, 결정 및 다음 작업을 추가한다. 과거 결과를 덮어쓰지 않고 새 baseline의 근거를 남긴다.

## 2026-12-14 — 5단계 개별 검색 평가 및 후보 깊이 진단 완료

- 기존 평가 스크립트 scripts/evaluate_hybrid_retrieval.py에서 데이터 필터 및 집계를 scripts/retrieval_evaluation_common.py로 분리했다. app/rag/retrieval_diagnostics.py, scripts/evaluate_retriever_comparison.py, tests/test_retrieval_diagnostics.py 추가. ROADMAP.md 갱신. 검색 코드, Gold, 인덱스 및 기준 설정 유지.
- Windows Python 3.12.15, NumPy 2.5.4, ChromaDB 1.5.9, sentence-transformers 6.3.0, rank-bm25 0.2.2. CPU multilingual-e5-small, Exact + BM25, 후보 50, RRF 10, Top5. 위 v3 SHA256과 일치. dev answerable 28문항, 엔진과 K별 워밍업 1회 후 3회 반복. 시간은 초기화와 평가를 제외한 84회 검색 표본 기준.
- 실행 명령은 프로젝트 루트 기준이다.

```powershell
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --tb=no --import-mode=importlib tests scripts/test_evaluator.py
python -B -m scripts.evaluate_retriever_comparison --repeats 3 --independent-depths
python -B -m scripts.evaluate_retriever_comparison --repeats 3
```

테스트 59개 통과(신규 12개 포함, 44.30초). data/evaluation/results/retriever_comparison_v3_dev_20261214_154200_557160.json은 전체 깊이 독립 검색 결과이며 테스트와 일부 겹쳐 Hybrid 평균 44.69ms였다. 시간 비교는 단독 재실행한 retriever_comparison_v3_dev_20261214_154251_237775.json 기준이다. 두 실행 간 엔진별 ordered Top5 ID와 prefix 진단 결과가 모두 일치했고 각 실행의 반복 순위 변동도 없었다. 신규 JSON은 질문 및 본문 없이 ID와 수치 위주로 저장한다.

| 검색기 @5 | Hit | MRR | Range | Verse | Full | 평균 ms | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact | .714286 | .544643 | .696429 | .579557 | .428571 | 25.67 | 24.66 | 31.80 |
| BM25 | .464286 | .372024 | .446429 | .348278 | .285714 | 6.83 | 6.43 | 10.75 |
| Hybrid | .785714 | .610714 | .767857 | .641632 | .464286 | 36.74 | 35.79 | 45.73 |

Hybrid 품질 5개 지표는 기존 기준과 일치. 평균 +0.84ms, P95 +3.03~3.10ms. 기존 P50 미기재. 실행 환경 변동을 고려해 성능 변화로 단정하지 않는다.

### 후보 깊이별 결과 (28문항 중 성공 수)

| K | Dense Hit@K | BM25 Hit@K | 독립 Hybrid Hit@K | 후보 합집합 Hit / Full | 후보 K 재결합 Hit@5 / Full@5 |
|---|---:|---:|---:|---:|---:|
| 5 | 20 | 13 | 22 | 21 / 14 | 21 / 12 |
| 10 | 24 | 14 | 22 | 24 / 16 | 21 / 12 |
| 20 | 24 | 14 | 24 | 24 / 19 | 20 / 12 |
| 50 | 25 | 16 | 25 | 25 / 20 | 22 / 13 |
| 100 | 25 | 18 | 25 | 26 / 20 | 22 / 13 |

독립 Hybrid는 후보 max(50,K)에서 K개 반환. prefix는 각 검색기 Top100을 K개까지 잘라 기존 RRF로 재결합한다. JSON의 hybrid는 이 결과의 상위 K, hybrid_top5는 상위 5개, fused_union은 전체 순위다. rank_change는 RRF 최초 순위에서 개별 최고 순위를 뺀 값으로 양수이면 하락이다. 후보 50의 재결합 Top5는 독립 Hybrid Top5와 28/28 일치했다.

- 후보 50 누락 3건 중 q017은 후보 100에서 BM25 54위, RRF 105위로 발견됐다. q019와 q027은 후보 100에서도 양쪽 모두 누락됐다.
- q008은 Dense 41위 → RRF 45위, q021은 9위 → 18위로 개별 검색부터 Top5 밖이었다. q018은 Dense 3위 → RRF 12위로 탈락했다.
- q005는 Dense/BM25 7/45위 → 5위, q015는 7/27위 → 3위로 신규 적중했다. 개별 Top5 성공 유지 20건, 신규 2건, 탈락 1건이다.
- 합집합에서 모든 근거를 확보한 20건 중 7건이 최종 Top5에서 일부 또는 전체를 잃었다(q003, q006, q007, q020, q021, q022, q023). Top5의 구조적 길이 한계와 순위 문제는 추가 분리가 필요하다.

## 개별 평가 직후 계획

dev 소표본 결과로 기본값을 변경하지 않는다. 5단계 실패 유형별 분석을 진행하고 Gold 의미 적절성 검토는 분리한다. test split은 계속 보존한다.

## 2026-12-14 — 5단계 질문 유형별 실패 분석

scripts/analyze_retrieval_failures.py와 tests/test_failure_analysis.py 추가, ROADMAP.md 및 이 문서 갱신. 직전 Exact E5-small + BM25 50/10/5 실험의 비식별 결과 2건을 Python 3.12.15에서 재집계했다. 동일 v3 SHA256을 검증하고 dev answerable 28문항만 사용했다. 문항별 3회 반복은 질문 수에 중복 산입하지 않았다. 재검색과 지연 재측정은 없으며 기존 품질 및 기본 설정은 그대로다.

```powershell
python -B -m scripts.analyze_retrieval_failures 20261214_154251_237775
python -B -m scripts.analyze_retrieval_failures 20261214_154200_557160
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --tb=short --import-mode=importlib tests/test_failure_analysis.py tests/test_retrieval_diagnostics.py tests/test_fusion.py tests/test_evaluator.py scripts/test_evaluator.py
```

선택 테스트 66개 통과(신규 10개). 두 실행의 문항별 진단 및 시간 제외 유형별 지표가 일치했다. 결과 경로는 data/evaluation/results/failure_analysis_v3_dev_<입력 타임스탬프>.json이다. 평균/P50/P95는 입력의 기존 검색 표본에서 계산했다. 시간 비교에는 단독 실행 154251_237775를 사용한다.

| 유형 | 문항 | Dense/BM25/Hybrid Hit@5 건수 | 후보 합집합 Full → Hybrid Full | Hybrid MRR / Range / Verse @5 |
|---|---:|---:|---:|---:|
| 직접 인용 | 7 | 6/6/7 | 6 → 5 | .8143 / 1 / .9048 |
| 참조 | 3 | 3/0/3 | 3 → 3 | .7333 / 1 / 1 |
| 의미 | 6 | 4/2/5 | 4 → 4 | .5000 / .8333 / .7857 |
| 서사 | 3 | 3/1/2 | 2 → 0 | .4000 / .6667 / .3452 |
| 비유 | 3 | 1/1/1 | 1 → 0 | .3333 / .1667 / .0769 |
| 신학 | 3 | 2/1/2 | 2 → 0 | .6667 / .6667 / .4231 |
| 복합 | 3 | 1/2/2 | 2 → 1 | .6667 / .6667 / .4608 |

- 완전 13건. 부분 9건 중 q002·q005·q024는 후보 100에서도 불완전했다. q003·q006·q007·q020·q022·q023은 후보 50에서 완전했으나 Top5에서 일부 누락됐다.
- 미적중 6건 중 의미 q017, 비유 q019, 복합 q027은 후보 50에 없었다. 비유 q008과 신학 q021은 개별 Top5 밖이었고 서사 q018은 RRF에서 탈락했다. 직접 인용 q005와 의미 q015는 RRF로 신규 적중했다.
- 장별 1절부터 연속 번호를 가정해 각 Gold 대안에 필요한 고유 5절 블록 수를 세고 최솟값을 구했다. q023만 최소 8개로 Top5를 초과했다. 나머지 27건은 이론상 5개 이내다. 실제 인덱스의 장별 번호 연속성, 후보에 포함된 대안의 최소 길이, Gold 의미 적절성은 검증하지 않았다.
- 유형별 3~7문항이므로 일반화에 주의한다. 다음 작업은 별도 인덱스를 이용한 임베딩 비교다. 모델 다운로드 및 인덱스 변경은 사전 승인 후 진행한다.

## 2026-12-14 — multilingual-e5-small과 base 비교

- app/rag/local_embeddings.py에 선택 모델 인자를 추가하고 기본 small 유지. scripts/benchmark_e5.py 및 tests/test_benchmark_e5.py 추가, ROADMAP.md 갱신. 승인된 공개 intfloat/multilingual-e5-base 모델을 models/e5-base에 다운로드했다. 기존 small 로컬 캐시와 base 로컬 디렉터리가 필요하다. 모델 리비전은 별도로 고정하지 않았다.
- Windows Python 3.12.15, torch 2.15.0, sentence-transformers 6.3.0, NumPy 2.5.4, rank-bm25 0.2.2. CPU, 정규화된 query/passage, Exact squared L2, BM25, RRF 50/10/5. v3 dev answerable 28문항, 기존 SHA256 일치. 독립 프로세스별 인덱싱 1회, 검색기별 워밍업 1회 + 3회 반복. test split 미사용.
- create_documents로 생성한 6,703건의 ID·메타데이터·내용·순서 해시가 양쪽 모두 cdbe2c03c28c5459345921066b90721101c503efbd600efe0a9435e38ca8ce94였다. 모델별 float32 행렬을 models/e5-benchmark에 별도 저장한 뒤 읽기 전용으로 로드해 기존 ExactDenseRetriever에 주입했다. 기존 Chroma는 그대로 유지했다.

```powershell
python -B -m scripts.benchmark_e5 small
python -B -m scripts.benchmark_e5 base
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --tb=no --import-mode=importlib tests scripts/test_evaluator.py
```

기존 설정으로 재실행하면 새 행렬과 결과 파일을 생성한다. 테스트 75개 통과(신규 6개, 25.93초). data/evaluation/results 아래 e5_small_dev_20261214_160615_082952.json 및 e5_base_dev_20261214_161023_087248.json에 집계와 문항별 ID·순위를 저장했다.

| 모델 / 검색기 @5 | Hit | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| small Dense | .714286 | .544643 | .696429 | .579557 | .428571 | 26.46 / 25.84 / 31.97 |
| base Dense | .642857 | .535714 | .625000 | .559662 | .392857 | 49.43 / 48.82 / 56.29 |
| small Hybrid | .785714 | .610714 | .767857 | .641632 | .464286 | 37.65 / 37.20 / 44.72 |
| base Hybrid | .750000 | .606548 | .732143 | .625525 | .500000 | 61.23 / 60.31 / 73.86 |
| small 실행 BM25 | .464286 | .372024 | .446429 | .348278 | .285714 | 8.00 / 7.22 / 14.60 |
| base 실행 BM25 | .464286 | .372024 | .446429 | .348278 | .285714 | 6.91 / 6.47 / 11.02 |

| 모델 | 차원 | 모델 로드 초 | 문서 임베딩 및 저장 초 | 벡터 파일 bytes | 프로세스 최대 작업 집합 MiB |
|---|---:|---:|---:|---:|---:|
| small | 384 | 1.66 | 176.57 | 10295936 | 1721.96 |
| base | 768 | 1.96 | 562.11 | 20591744 | 2484.01 |

- small은 이전 Chroma 기반 실행과 세 검색기 모두 ordered Top5 28/28 일치. 양쪽 모두 반복 및 prefix 대조 불일치 0. BM25 순서도 두 모델 간 28/28 일치.
- base Hybrid Hit 신규 0건, q013 탈락(Dense 10위 → RRF 19위). Full은 q003·q022 개선, q013 탈락. 기존 6개 미적중 모두 유지. 후보 50 합집합 Hit 25→23, Full 20→20. q008·q021은 후보 100에서도 누락됐다.
- 기존 Baseline 유지. 작은 dev 표본과 단일 장비 측정이다. small 인덱싱 중 별도 테스트와 모델 다운로드가 일부 겹쳤다. 시간은 시스템 부하에 영향을 받으며 메모리는 전체 프로세스 기준이고 용량은 모델과 Chroma를 제외한 행렬 파일 기준이다.
- 다음은 5절 기준 청킹 비교 설계. large/BGE-M3는 미실행. 추가 모델 다운로드와 인덱스 생성은 별도 승인 후 진행한다.

## 2026-12-14 — KRV 고정 청크 크기와 중복 비교

- app/ingestion/chunker.py에 overlap 옵션(기본 0), app/rag/bm25_retriever.py에 동일 청크 주입 옵션 추가. scripts/benchmark_e5.py의 오프라인 평가 경로를 재사용하고 scripts/benchmark_chunking.py와 tests/test_benchmark_chunking.py 추가. ROADMAP.md 갱신.
- Windows Python 3.12.15, CPU multilingual-e5-small 384차원, NumPy 2.5.4, torch 2.15.0, sentence-transformers 6.3.0, rank-bm25 0.2.2. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8, dev answerable 28문항. 장별 분할 후 동일 청크로 Dense와 BM25를 모두 구성했다. Exact L2, 후보 50, RRF 10, Top5. 조건별 독립 프로세스에서 인덱스 1회 생성, 검색기별 워밍업 1회, 검색 3회 반복. 생성 및 test split 평가 없음.
- 5절 문서 해시와 세 검색기 ordered Top5 모두 직전 E5-small과 일치했다. 다섯 조건에서 반복 순위 변동과 prefix 대조 불일치는 없었다. 5절 인덱싱 중 단위 테스트 일부가 겹쳤다. 기존 Chroma와 서비스 기본값 유지.

| 절/중복 | 청크 수 | Hit@5 | MRR@5 | Range@5 | Verse@5 | Full@5 | 평균/P50/P95 ms | 평균 고유 절 | 25절 Hit/Full 건수 | 25절 Verse Recall |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 3/0 | 10769 | 20/28 | .62619 | .69643 | .52848 | 10/28 | 50.15/48.41/62.49 | 14.43 | 21/10 | .5480 |
| 5/0 | 6703 | 22/28 | .61071 | .76786 | .64163 | 13/28 | 38.21/37.55/46.24 | 24.14 | 22/13 | .6467 |
| 7/0 | 4959 | 17/28 | .48333 | .58929 | .53105 | 12/28 | 30.10/29.37/37.37 | 32.25 | 16/11 | .4904 |
| 10/0 | 3666 | 19/28 | .57440 | .67857 | .63934 | 16/28 | 25.34/24.92/32.03 | 43.86 | 17/13 | .5385 |
| 5/2 | 9970 | 18/28 | .61905 | .62500 | .54359 | 12/28 | 48.94/47.57/60.22 | 23.18 | 18/12 | .5495 |

고유 25절은 별도 Hybrid 검색으로 후보 50을 유지하고 반환 K를 50으로 설정한 후 Top5 순서 일치를 검증했다. 순위순으로 청크 내부 절을 앞에서부터 펼치고 책·장·절 중복을 제거하여 25절에서 자른다. 장 끝 청크와 중복 때문에 5개를 초과해 사용할 수 있다. 마지막 청크 뒷부분이 잘릴 수 있어 앞쪽 절에 유리하며 토큰 예산이나 생성 품질을 측정한 값은 아니다. verse_rr은 절 순위 기준이다.

10절은 Top5 Full +3건, Hit -3건이다. q021 신규 적중, q014·q015·q016·q030 탈락. 고유 25절에서는 Full 개선이 사라졌다. 5절 중 2절 중복은 Top5 평균 1.21절이 중복되고 Hit -4건이었다. 기존 Hit 우선 기준으로 5절 유지. dev 소표본 결론이며 가변·문맥·parent-child는 미실험이다. 다음은 한국어 BM25 토큰화 비교다.

```powershell
foreach ($strategy in '5','3','7','10','5o2') { python -B -m scripts.benchmark_chunking $strategy }
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --tb=no --import-mode=importlib tests scripts/test_evaluator.py
```

테스트 86개 통과(신규 11개, 26.13초). 재실행 시 models/e5-benchmark에 별도 행렬을 생성한다. data/evaluation/results의 비식별 결과 파일은 다음과 같다.

- chunks_5_0_e5_small_dev_20261214_164203_839362.json
- chunks_3_0_e5_small_dev_20261214_164535_819237.json
- chunks_7_0_e5_small_dev_20261214_164903_268275.json
- chunks_10_0_e5_small_dev_20261214_165242_474480.json
- chunks_5_2_e5_small_dev_20261214_165624_527935.json

## 2026-12-14 — BM25 한국어 토크나이저 비교

BM25Retriever에 문서와 질문에 공통으로 적용되는 tokenizer 인자를 추가했다. 기존 정규식이 기본값이다. 실험은 정규식, 한글 bigram, 한글 trigram, 정규식과 bigram 결합 4종이다. n-gram은 한글 토큰 내부에서 생성하고 길이가 부족한 단어와 영문·숫자는 그대로 사용했다.

Windows Python 3.12.15, CPU E5-small, KRV 5절 청크 6,703개, Exact + RRF 50/10/5. v3 dev answerable 28문항과 기존 데이터셋 SHA256을 검증했다. 직전 5절 실험의 벡터 행렬을 읽기 전용으로 재사용하고 문서 해시를 확인했다. 검색기별 워밍업 1회 후 3회 반복했다. 각 조건의 Dense와 정규식 기준의 BM25/Hybrid Top5는 기존 결과와 28/28 일치했다.

| 토큰화 | 검색 | Hit | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---|---:|---:|---:|---:|---:|---|
| 정규식 | BM25 | 13/28 | .37202 | .44643 | .34828 | 8/28 | 7.17/6.61/12.81 |
| bigram | BM25 | 17/28 | .53869 | .58929 | .44355 | 9/28 | 13.64/12.87/20.28 |
| trigram | BM25 | 14/28 | .40595 | .48214 | .35721 | 8/28 | 9.00/8.33/13.38 |
| 정규식+bigram | BM25 | 16/28 | .45833 | .55357 | .42039 | 9/28 | 19.52/17.30/28.54 |
| 정규식 | Hybrid | 22/28 | .61071 | .76786 | .64163 | 13/28 | 35.41/34.37/42.35 |
| bigram | Hybrid | 24/28 | .68512 | .85714 | .73195 | 15/28 | 46.52/45.70/57.53 |
| trigram | Hybrid | 20/28 | .59762 | .69643 | .58141 | 12/28 | 40.29/40.08/52.63 |
| 정규식+bigram | Hybrid | 22/28 | .63512 | .78571 | .66945 | 13/28 | 55.49/54.93/71.23 |

- Bigram은 q017·q021을 새로 적중시키고 q021·q022의 근거를 완전히 확보했다. 기존 적중 및 완전 검색 손실은 없었다. 후보 50 누락은 q017·q019·q027에서 q027 한 건으로 줄었다. q019는 후보에는 포함됐으나 Top5에서 여전히 실패했다.
- 코퍼스 토큰 수는 정규식 492,070개, bigram 935,712개, trigram 663,248개, 결합 1,352,847개였다. 메모리 사용량은 측정하지 않았다. Bigram은 후보로 유지하며 기본값과 기존 Baseline은 유지한다. dev 소표본 평가다.
- 비식별 결과는 data/evaluation/results의 bm25_tokenizers_v3_dev_20261214_170936_267105.json 및 bm25_tokenizers_v3_dev_20261214_171047_847593.json이다. 두 실행의 ordered Top5와 prefix 진단이 일치했다. 첫 실행 일부가 테스트와 겹쳐 위 시간은 두 번째 단독 실행에서 인용했다.
- 테스트 88개 통과(신규 2개 포함, 43.54초). 재현 명령은 프로젝트 루트 기준이며 직전 5절 실험의 결과 JSON과 벡터 행렬이 필요하다. 다른 5절 재실행 결과를 사용할 때는 --reference로 해당 JSON 파일명을 지정한다.

```powershell
python -B -m scripts.benchmark_bm25_tokenizers
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-14 — 정규식 및 bigram 후보 깊이·RRF 비교

scripts/benchmark_bm25_tokenizers.py에서 오프라인 입력 검증을 분리하고 scripts/benchmark_rrf.py와 tests/test_benchmark_rrf.py를 추가했다. Windows Python 3.12.15, CPU E5-small Exact L2, KRV 5절 무중복, Gold v3 dev answerable 28문항. 데이터셋 SHA256은 이전 기준과 일치한다. 벡터는 앞선 5절 실험 파일을 읽기 전용으로 재사용했다.

각 토큰화에서 Dense와 BM25의 Top100을 한 번 검색했다. 동일 후보의 앞 10·20·50·100개와 RRF 1·5·10·20·40·60·100을 조합해 56개 설정의 Top5를 평가했다. 선택 순서는 Hit, MRR, Range Recall, Verse Recall, Full Coverage이며 동률이면 후보 깊이와 RRF 상수가 작은 쪽을 선택했다. 후보 전체에서 Gold가 없는 문항과 후보에는 있으나 Top5에 없는 문항을 구분해 저장했다.

| 토큰화 | 후보 깊이 | 해당 깊이의 최상위 RRF | 후보 합집합 Hit/Full | Top5 Hit/Full |
|---|---:|---:|---|---|
| 정규식 | 10 | 5 | 24/16 | 21/12 |
| 정규식 | 20 | 5 | 24/19 | 21/12 |
| 정규식 | 50 | 10 | 25/20 | 22/13 |
| 정규식 | 100 | 10 | 26/20 | 22/13 |
| bigram | 10 | 10 | 25/17 | 23/14 |
| bigram | 20 | 20 | 26/20 | 23/13 |
| bigram | 50 | 10 | 27/22 | 24/15 |
| bigram | 100 | 10 | 27/22 | 24/15 |

양쪽 모두 기준 설정인 50/10이 선택됐다. 독립 Hybrid 검색으로 각 1회 워밍업과 3회 반복을 수행하여 두 설정의 Top5 순서가 후보 재평가와 각각 28/28 일치함을 확인했다. 나머지 설정은 후보 재평가만 수행했다.

| 50/10 | Hit | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| 정규식 | 22/28 | .610714 | .767857 | .641632 | 13/28 | 35.06/34.32/43.36 |
| bigram | 24/28 | .685119 | .857143 | .731950 | 15/28 | 47.38/45.88/61.52 |

- Bigram 50/10의 후보 누락은 q027 한 건이며, q008·q018·q019는 후보에 존재하지만 Top5에 진입하지 못했다.
- Bigram 10/10은 MRR .728571로 높았으나 Hit와 Full은 각각 한 건 낮았다. 정규식 50/20은 Full 14건으로 늘고 Hit는 21건으로 줄었다. 이 설정의 지연 시간은 측정하지 않았다.
- Bigram 100/10과 50/10의 품질 지표는 모두 같았다. 정규식 후보 깊이를 100으로 늘리면 후보 적중은 한 건 늘지만 Top5 적중은 같았다.
- 기존 정규식 50/10/5를 유지한다. Bigram은 dev에서 개선을 재현했으나 평균 검색 시간이 12.32ms 늘었다. test split 및 다른 장비는 평가하지 않았다. 다음 로드맵 항목은 질문 라우팅이다.
- 5단계의 가변 크기 및 문맥 단위 청킹은 별도 구현 일정이 없어 로드맵 작업 목록에서 제외했다. Parent-Child는 6단계 Context Expansion의 비교 후보로 옮겼다.
- 결과는 data/evaluation/results/rrf_grid_v3_dev_20261214_171639_640918.json에 저장했다. 회귀 테스트 90개 통과(신규 2개, 26.24초).

```powershell
python -B -m scripts.benchmark_rrf
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py
```

## 2026-12-14 — 6단계 질문 라우팅 실험

app/rag/query_router.py, scripts/benchmark_routing.py, tests/test_query_router.py 추가. ROADMAP.md 갱신. KRV 책 이름과 장절 또는 같은 장의 범위를 인식하면 SQLite 읽기 전용으로 기존 5절 청크를 복원한다. 인용 부호 안의 4자 이상 표현에는 BM25를 사용한다. 확장 실험에서는 따옴표 없는 질문과 BM25 1위 청크에서 한글만 남겼을 때 연속 8자가 겹쳐도 BM25를 선택했다. 그 외에는 Hybrid로 검색한다. 규칙은 질문과 검색 결과만 사용한다.

Windows Python 3.12.15 CPU E5-small, 직전 5절 행렬 및 v3 SHA256 검증, dev answerable 28문항, 정규식 BM25, Exact 50/10/5, 경로별 워밍업 1회와 3회 반복. 모든 실행 Hit 22/28, Range .767857, Verse .641632, Full 13/28. 반복 Top5 순서 일치.

| 실행 | MRR | 평균/P50/P95 ms | SQLite/BM25/Hybrid 건수 |
|---|---:|---|---|
| 첫 기준 | .610714 | 37.24/36.50/45.95 | 0/0/28 |
| 장절 및 따옴표 | .639286 | 38.76/38.53/51.05 | 3/0/25 |
| 두 번째 기준 | .610714 | 37.63/35.80/48.41 | 0/0/28 |
| 8자 일치 추가 | .639286 | 38.38/44.40/60.53 | 3/6/19 |

q013 5위→1위, q014·q030 1위 유지. 명시적 참조에는 필요한 청크만 최대 5개 반환한다. 직접 인용 5/7과 의미 q028이 8자 규칙으로 BM25에 배정됐다. 한글만 남기는 휴리스틱은 의미 질문도 감지하며 Hybrid 복귀 시 BM25를 다시 계산한다. 복합 참조·약어 처리와 표본 확대 검증이 남아 서비스 통합은 보류한다.

결과는 data/evaluation/results/routing_v3_dev_20261214_172437_133060.json 및 routing_v3_dev_20261214_172538_371919.json이다. 규칙별 실행 후 재현용 CLI 옵션을 추가했다. 테스트 99개 통과(신규 9개).

```powershell
python -B -m scripts.benchmark_routing --quotes-only
python -B -m scripts.benchmark_routing
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-14 — 사건·개념 태그 및 질문 분해 비교

app/rag/concept_retriever.py, scripts/benchmark_concepts.py, tests/test_concept_retriever.py 추가. ROADMAP.md 갱신. 일반 어휘 규칙 15개와 사건 단서 조합 5개를 사용했다. 질문과 후보 본문에서 동의·관련 표현을 태그로 묶고 공통 태그 수로 정렬한 후보를 RRF에 추가했다. 태그는 검색 시 메모리에서 계산한다. 분해는 따옴표 없는 질문의 연결 표현을 기준으로 2~3개 하위 질의를 만들고 원 질문과 각 하위 질의의 Hybrid 상위 50개를 동등하게 융합했다. 검색 규칙의 입력은 질문과 검색 결과다.

Windows Python 3.12.15 CPU multilingual-e5-small, 5절, Exact + 정규식 BM25 50/10/5, 추가 RRF 10. 기존 dev v3 SHA256 검증, answerable 28문항, 조건별 워밍업 1회 후 3회 독립 검색. 기준 Top5 순서 28/28 재현, 반복 변동 0건. 결과 파일은 data/evaluation/results/concepts_v3_dev_20261214_173405_747765.json이다.

| 조건 | Hit | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| 기준 | 22/28 | .610714 | .767857 | .641632 | 13/28 | 36.43/35.41/46.15 |
| 태그 | 23/28 | .660119 | .803571 | .713060 | 16/28 | 43.09/42.00/53.05 |
| 분해 | 21/28 | .580952 | .732143 | .592181 | 12/28 | 48.01/40.51/104.75 |
| 결합 | 22/28 | .633333 | .767857 | .680093 | 15/28 | 49.64/40.79/107.31 |

태그 14건 감지, q021 신규 적중, q003·q021·q022 완전 검색 개선. 사건 단서 감지는 q013 한 건으로 사건별 효과 검증은 제한적이다. 사전은 기존 dev 분석 이후 작성해 독립 검증이 필요하다. 분해 대상 q002·q015·q020·q021 중 복합 근거 유형은 0건이며 q015가 탈락했다. 분해 규칙 채택을 보류하고 태그는 추가 검증 후보로 둔다. 다음 작업은 기존 질의 확장 및 다중 질의 실패 분석이다.

```powershell
python -B -m scripts.benchmark_concepts
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

회귀 테스트 104개 통과(신규 5개, 27.12초).

## 2026-12-14 — 질의 확장 및 다중 질의 재검토

기존 기록에는 생성형 확장의 잘못된 참조 추가와 수동 확장의 일반화 문제가 있었다. scripts/test_multi_query_retrieval.py는 ANN 후보 50, RRF 60 및 개별 관련 순위 기반이라 현재 평가 조건과 다르다. 당시 모델 출력과 가중치별 실패 인과는 미확정이다.

app/rag/expanded_retriever.py, scripts/benchmark_expansion.py, tests/test_expanded_retriever.py 추가 및 ROADMAP.md 갱신. 기존 개념 사전에서 일치하는 개념당 첫 번째 미포함 문자 표현을 최대 3개 덧붙였다. 숫자 또는 따옴표 포함 질문은 그대로 검색했다. 13/28문항에 적용됐다. 결합은 원 질문과 확장 질문의 Hybrid Top50을 동일 가중치 RRF 10으로 재정렬했다.

Windows Python 3.12.15, CPU multilingual-e5-small, 기존 5절 행렬, Exact + 정규식 BM25 50/10/5. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8, dev answerable 28개. 조건별 워밍업 1회 및 독립 검색 3회. 기준 순위 28/28 재현, 반복 순위 변동 0건. 변경 질문은 별도 Top50 재검색 후 Top5와 대조했다.

| 조건 | Hit | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| 원 질문 | 22/28 | .610714 | .767857 | .641632 | 13/28 | 39.18/39.26/49.25 |
| 확장 | 21/28 | .646429 | .732143 | .618522 | 13/28 | 39.04/37.75/49.38 |
| 결합 | 22/28 | .619643 | .767857 | .659489 | 14/28 | 62.51/50.88/96.24 |

q015·q024는 3→1→2위, q016은 3→7→4위, q021은 18→Top50 밖→40위였다. q017·q027은 세 조건 모두 Top50에서 누락됐다. 결합 시 q022만 완전 검색으로 개선됐다. 어휘 추가가 기존 근거 순위를 낮추기도 하며 dev 소표본에서 추가 지연 대비 효과가 제한적이어서 서비스 도입은 보류한다. 다음 작업은 Cross-encoder 재정렬 비교다.

결과 data/evaluation/results/expansion_v3_dev_20261214_173849_407566.json. 테스트 110개 통과(신규 6개, 29.86초).

```powershell
python -B -m scripts.benchmark_expansion
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-14 — Cross-encoder 재정렬 준비

app/rag/reranker.py, scripts/benchmark_reranker.py, tests/test_reranker.py 추가. 기존 정규식 BM25 + Exact 50/10의 Hybrid 결과 상위 10·20·50개를 CPU mmarco-mMiniLMv2-L12-H384-v1로 각각 재정렬하는 평가기다. 배치 8, Top5 반환, 동점은 기존 순서 유지. 5절 기준 결과의 후보 50 결합 순위를 재집계한 dev 적중 상한은 10개 22/28, 20개 24/28(q018·q021), 50개 25/28(q008 추가)이다. 실제 재정렬 성능과 구분한다.

첫 오프라인 실행은 필수 캐시 누락(LocalEntryNotFoundError)으로 중단됐다. Windows Python 3.12.15 회귀 테스트 115개 통과(신규 5개 포함, 28.00초).

```powershell
python -B -m scripts.benchmark_reranker
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-14 — Cross-encoder 로컬 실측 완료

승인 후 공개 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 리비전 1427fd652930e4ba29e8149678df786c240d8825를 models/mmarco-mMiniLMv2-L12-H384-v1에 내려받았다. 위 평가 명령을 오프라인으로 재실행했다. 결과는 data/evaluation/results/rerank_v3_dev_20261214_182526_646482.json에 기록했다.

Windows Python 3.12.15, CPU 배치 8, E5-small 5절 Exact + 정규식 BM25 50/10/5. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. dev answerable 28문항, 조건별 워밍업 1회와 독립 검색 3회. 기존 Top5 기준 순서 재현, 각 조건 84개 표본에서 반복 순위 변경 0건. 지연은 Hybrid 검색부터 재정렬 완료까지 측정했다.

| 재정렬 후보 수 | Hit@5 | MRR | Range | Verse | Full | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| 기준 | 22/28 | .610714 | .767857 | .641632 | 13/28 | 34.94/34.34/42.24 |
| 10 | 22/28 | .741071 | .785714 | .719326 | 16/28 | 294.50/288.56/340.49 |
| 20 | 23/28 | .750000 | .821429 | .733291 | 16/28 | 513.15/504.80/625.93 |
| 50 | 22/28 | .726190 | .785714 | .708256 | 15/28 | 1154.64/1130.53/1333.90 |

10개는 q003·q006·q022 완전 검색 개선. 20개는 q018 4위와 q021 1위로 신규 적중하고 q013이 탈락했다. 50개는 q018도 탈락했고 q008은 후보에 있어도 Top5 진입에 실패했다. 후보 내 적중은 각각 22·24·25건이다. 20개가 Hit 우선 기준에서 우수하나 평균 지연이 약 14.7배이고 표본이 작아 기본 채택은 보류한다. 다음 작업은 Context Expansion 및 Parent-Child 비교다.

## 2026-12-15 — Context Expansion과 Parent-Child 비교

app/rag/context_expansion.py에 문맥 포맷과 확장 로직을 구현하고 app/rag/service.py에서 같은 포맷 함수를 사용했다. scripts/benchmark_context.py와 tests/test_context_expansion.py 추가, ROADMAP.md 갱신. 서비스에서는 기존 검색 결과를 그대로 포맷한다.

Windows Python 3.12.15 CPU E5-small, KRV 5절, 정규식 BM25 + Exact 50/10/5, v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. dev answerable 28개, 검색 워밍업 1회 후 3회 독립 검색. 기준 Top5 28/28 순서 일치. Hit 22/28, MRR .610714, Range .767857, Verse .641632, Full 13/28. 평균/P50/P95 33.61/32.27/42.89ms.

동일 Top5를 조건별 1회 재구성했다. 검색 순위대로 원본 5절 청크를 우선 배치한 뒤 같은 장에서 인접한 앞뒤 청크 또는 10절 부모를 구성하는 짝 청크를 추가했다. 중복 ID와 예산을 초과하는 청크는 건너뛴다. 출처를 포함한 포맷에 E5 토크나이저를 적용한 대리 예산이다. 서비스 생성 모델의 실제 토큰 수와 답변 품질은 별도 검증 대상이다. 정규화 스키마에 문단 경계가 없어 문단 기반 확장은 보류했다.

| 방식 | 예산 | 평균 토큰 | 평균 고유 절 | Verse Recall | Full | 구성 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| Top5 | 1024 | 858.86 | 23.79 | .64163 | 13 | 4.31/4.19/5.45 |
| Parent | 1024 | 963.50 | 27.11 | .69030 | 16 | 7.69/7.37/11.01 |
| 인접 | 1024 | 979.54 | 27.50 | .67116 | 15 | 10.23/10.17/12.48 |
| Top5 | 2048 | 872.07 | 24.14 | .64163 | 13 | 2.37/2.35/2.88 |
| Parent | 2048 | 1691.50 | 46.14 | .74737 | 19 | 7.80/7.76/9.87 |
| 인접 | 2048 | 1932.07 | 54.25 | .75423 | 19 | 13.65/13.58/17.83 |

문맥 Hit, MRR, Range는 모두 기준과 동일했다. 1024에서는 2문항의 원 검색 청크 일부가 제외됐고 2048에서는 전부 보존됐다. 2048에서 두 방식 모두 q002·q003·q006·q022·q024를 완전 확보했고 Parent는 q005, 인접은 q007도 개선했다. Parent 2048을 dev 비교 후보로 기록한다. 다음은 dev에서 후보 조합 선택 및 고정이다.

결과 data/evaluation/results/context_v3_dev_20261215_094307_582484.json. contexts 하위 search_ms 계열은 문맥 구성 시간만 나타낸다. 테스트 118개 통과(신규 3개 포함, 26.79초).

```powershell
python -B -m scripts.benchmark_context
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-15 — dev 전략 선정 및 고정된 test 평가

scripts/benchmark_strategies.py, tests/test_benchmark_strategies.py 추가 및 ROADMAP.md 갱신. Windows Python 3.12.15 CPU E5-small 5절 Exact, BM25, 후보 50, RRF 10, Top5. 기존 v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 검색기별 워밍업 1회, 독립 검색 3회, 동일 Top5로 문맥별 1회 구성. dev 28개, test 17개를 평가하고 unanswerable은 각각 2개, 3개 제외했다.

정규식/한글 bigram, 태그, 라우팅, mMARCO CPU 재정렬 10/20개를 조합한 검색 경로 10개에 Top5 및 Parent 두 문맥을 적용했다. dev에서 검색 Hit, 문맥 Full, 검색 MRR, 문맥 Verse, 검색과 구성 평균 시간 합 순으로 선정했다. 라우팅은 장절 SQLite, 따옴표 인용 bigram BM25, 나머지는 bigram Hybrid 상위 10개 재정렬이다. Parent는 장별 5절 청크 쌍, E5 기준 2048토큰이다. 태그 추가 조합과 Hit 및 문맥 Full이 같고 MRR이 .8464 대 .8226으로 높았다.

data/evaluation/results/strategies_v3_dev_20261215_095239_090662.json의 SHA256 396d65e55b5a43231185aaa889d6c8fb888359ee935ace7035243eaf01d1910d를 test 실행 전에 고정했다. test는 기준과 선정 조합만 실행했다. 결과는 data/evaluation/results/strategies_v3_test_20261215_095342_319765.json이다. test 결과는 튜닝에 사용하지 않는다.

| split 및 전략 | Hit@5 | MRR | Range | Verse | Full@5 | 검색 평균/P50/P95 ms | 문맥 Verse | 문맥 Full | 구성 평균 ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| dev 기준 | 22/28 | .6107 | .7679 | .6416 | 13/28 | 31.96/30.66/40.26 | .6416 | 13/28 | 4.07 |
| dev 선정 | 25/28 | .8464 | .8929 | .7601 | 16/28 | 266.48/284.70/350.97 | .8426 | 22/28 | 8.66 |
| test 기준 | 13/17 | .5608 | .7647 | .6576 | 9/17 | 33.65/33.08/40.80 | .6576 | 9/17 | 3.47 |
| test 선정 | 16/17 | .8500 | .9118 | .7513 | 9/17 | 261.79/293.85/336.47 | .8620 | 12/17 | 12.84 |

test에서 선정 문맥 평균 1455.82토큰, 기준 852토큰. Top5 누락 없이 구성했다. 미적중 q037. 검색 평균 약 7.8배, 소표본과 E5 대리 예산을 고려해 서비스 기본값 변경은 별도 승인 대상으로 둔다. 기존 서비스의 생성 회귀와 인용 검증은 7단계에서 진행한다. 회귀 테스트 120개 통과(신규 2개 포함, 26.22초).

```powershell
python -B -m scripts.benchmark_strategies
python -B -m scripts.benchmark_strategies --split test
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

test 재현 시 위에 고정한 dev JSON과 기존 실험용 모델·행렬이 필요하다. dev 재실행은 새 결과 파일을 생성한다.

## 2026-12-15 — 7단계 Exact 서비스 통합 및 모의 생성 회귀

app/rag/service.py에서 디버그 출력을 제거하고 app/rag/generator.py에서 빈 답변 및 공백 답변을 거부하도록 수정했다. scripts/benchmark_service.py, tests/test_service_generation.py 추가 및 ROADMAP.md 갱신. 기본 BibleRAG.ask 경로로 Windows Python 3.12.15, CPU E5-small Exact + 정규식 BM25 50/10/5, 기존 v3 SHA256 검증 후 dev 30문항을 1회 실행했다. 실제 검색부터 서비스 검증까지 사용하고 생성 체인 응답은 첫 청크를 그대로 인용하는 합성 JSON으로 대체했다.

- 답변 가능 28문항의 검색 Top5 순서가 기존 기준과 모두 일치했다. 모의 응답은 30건 모두 형식과 인용 검사를 통과했다. 인용한 첫 청크의 Gold 적중은 15/28, 완전 확보는 8/28이다. 모의 실행 평균/P50/P95는 32.56/31.34/39.14ms이며 검증과 평가 코드 시간을 포함한다.
- 답변 불가 2건에도 첫 청크 인용이 통과했다. 인용 일치만으로 보류 필요성을 판별할 수 없어 실제 생성 거절률과 답변 의미는 별도 평가한다. 이후 승인된 실제 생성 결과는 아래에 기록했다.
- 결과 data/evaluation/results/service_mock_dev_20261215_100221_664155.json. 테스트 134개 통과(신규 14개 포함, 27.01초).

```powershell
python -B -m scripts.benchmark_service
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

### 2026-12-15 로컬 Ollama 실측

승인 후 python -B -m scripts.benchmark_service --ollama 실행. 위와 동일한 기본 서비스와 dev 30문항, qwen2.5:3b, temperature 0, JSON, 1회. 결과 data/evaluation/results/service_ollama_dev_20261215_100551_132563.json. 답변 가능 28건의 Top5 순서 일치. 서비스 출처 검증 통과 9건, 보류 19건. 통과 9건 중 Gold 범위 적중 7건, 완전 확보 5건. q008·q016은 출처 청크와 Gold가 겹치지 않았다. 답변 불가 2건 모두 서비스 보류. JSON 및 스키마 오류 0건. 평균/P50/P95 3736.22/1877.29/4735.59ms(첫 호출 포함). 서비스 보류에는 모델 자체 보류와 근거 검증 실패가 합산된다. Gold 평가는 출처 청크 기준이며 답변 의미 및 인용문 자체의 정답 여부는 추가 평가가 필요하다.

## 2026-12-15 — 로컬 Qwen2.5 3B/7B 비교

승인 후 Ollama 저장소에 qwen2.5:7b를 다운로드했다. app/rag/service.py에서 answer_from_chunks를 분리해 ask와 평가가 동일 검증을 사용한다. scripts/benchmark_generators.py 및 tests/test_generator_comparison.py 추가, ROADMAP.md 갱신. Windows Python 3.12.15, Ollama 0.40.22, Q4_K_M, 4096 컨텍스트, GPU 적재 100%, temperature 0, JSON. 기존 v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8 확인. E5-small Exact + 정규식 BM25 50/10/5, 5절. dev 30건을 한 번 검색하고 두 모델에 같은 결과를 제공했다. 답변 가능 28건의 순서는 이전 기준과 모두 일치했다. 3B 다음 7B 순으로 사전 로딩 후 문항별 1회 생성했다.

| 모델 및 digest 앞 12자 | 출처 통과 | 근거 검증 거절 | 출처 미제시 | Gold 적중/완전 | 평균/P50/P95 ms | 적재 VRAM GB |
|---|---:|---:|---:|---|---|---:|
| 3B 357c53fb659c | 9 | 16 | 3 | 7/5 | 1996.67/1773.84/3662.79 | 2.16 |
| 7B 845dbda0ea48 | 12 | 12 | 4 | 11/6 | 4006.25/3361.61/9050.09 | 4.76 |

답변 가능 28건 기준. 답변 불가 2건은 각 모델 모두 출처 미제시로 보류했다. JSON/스키마 오류는 0건이다. 지연은 30건 전체 생성과 검증 시간이며 검색과 모델 사전 로딩은 제외했다. VRAM은 Ollama /api/ps의 적재 시점 값이다. 통과했으나 Gold에 겹치지 않는 출처는 3B q008·q016, 7B q017이었다. Gold는 인용된 청크 범위 기준이다. 의미 정확성과 일반화에는 별도 평가가 필요하다. 7B는 평균 지연 약 2배로 후보로 두고 다음 단계에서 인용 검증 실패를 진단한다.

결과 data/evaluation/results/generators_dev_20261215_101423_744478.json. 회귀 테스트 138개 통과(신규 4개 포함, 27.32초).

```powershell
python -B -m scripts.benchmark_generators
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

## 2026-12-15 절 ID 선택과 인용 검증 실험

`python -B -m scripts.benchmark_generators --compare-selection` 실행. Windows Conda Python 3.12.15, 로컬 Qwen2.5 Q4_K_M 3B·7B, 온도 0. v3 해시와 dev 답변 가능 28건의 Top5 순서를 검증하고 dev 30건의 기본 검색 결과를 메모리에서 공유했다. 조건별 1회. 검색·사전 적재 제외, 시간은 30건 기준 ms.

| 모델·방식 | 유효 출처 /28 | 청크 Hit/Full | 평균/P50/P95 |
|---|---:|---:|---:|
| 3B 기존 | 9 | 7/5 | 2008/1792/3669 |
| 3B 추출 | 26 | 18/12 | 623/355/917 |
| 7B 기존 | 12 | 11/6 | 4047/3392/9153 |
| 7B 추출 | 25 | 20/12 | 755/713/1057 |

기존 근거 거절 16·12건 모두 인용 불일치가 있었고 3B 한 건은 범위 밖 출처도 포함했다. 추출 방식은 요청별 ID 목록만 받아 Python이 해당 절과 참조를 구성한다. 잘못된 참조는 전체 거절(3B 2건, 7B 1건), 7B는 추가로 2건 미선택. 답변 불가 2건은 네 조건 모두 보류했다.

| 선택 절 기준 /28 | Hit | MRR | Range Recall | Verse Recall | Full |
|---|---:|---:|---:|---:|---:|
| 3B | 17 | 0.5714 | 0.5893 | 0.4093 | 9 |
| 7B | 18 | 0.5250 | 0.6250 | 0.4300 | 9 |

청크는 검색순, 선택 절은 모델 반환순으로 평가했다. 유효 선택 중 9·7건은 Gold 절과 겹치지 않았다. 추출은 자유 서술을 생략하므로 시간 차이와 구조 통과 증가를 답변 품질 개선으로 해석할 수 없다. 기본 서비스 유지. 다음은 관련성·주장 근거성·완전성과 보류 적절성 평가다.

결과 `data/evaluation/results/generators_dev_20261215_102517_263192.json`에 해시, 설정, ID, 지표를 저장했다. 기존 회귀 범위에 신규 17개를 포함해 155개 통과(30.53초).

## 2026-12-15 생성 품질 및 보류 탐색 평가

`python -B -m scripts.benchmark_generators --compare-selection --quality` 실행. Windows Conda Python 3.12.15, Qwen2.5 Q4_K_M 3B·7B, 온도 0, 조건별 1회. v3 dev 30건 기본 경로 재검색 후 동일 Top5를 공유했다. 이전 실험의 출처 통과 및 Gold 집계가 재현됐다. 최종 출처 검증을 통과한 72건만 로컬 7B에 질문·답변·인용을 전달했다. 모델명과 Gold는 판정 입력에서 제외했다. 판정 형식 오류는 0건이다.

| 조건 | 채점 /28 | 관련 | 근거 | 완전 | 모두 통과 | 통과 중 Gold 미적중 | 생성·검증 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3B 서술 | 9 | 5 | 5 | 7 | 4 | 1 | 2012/1788/3684 |
| 3B 추출 | 26 | 19 | 9 | 17 | 7 | 0 | 451/359/895 |
| 7B 서술 | 12 | 12 | 12 | 12 | 12 | 1 | 4038/3379/9129 |
| 7B 추출 | 25 | 21 | 11 | 20 | 10 | 3 | 748/712/1052 |

각 항목은 채점 대상 중 참 판정 건수다. Gold는 서술형 출처 청크, 추출형 선택 절 기준이다. 지연은 30건 기준이며 검색·사전 적재·채점은 제외했다.

| 검색 Top5 내 Gold | 3B 서술 응답 | 3B 추출 응답 | 7B 서술 응답 | 7B 추출 응답 |
|---|---:|---:|---:|---:|
| 완전 13건 | 6 | 13 | 6 | 13 |
| 일부 9건 | 2 | 7 | 5 | 8 |
| 미적중 6건 | 1 | 6 | 1 | 4 |
| 답변 불가 2건 | 0 | 0 | 0 | 0 |

미적중 6건에서 3B 서술은 출처 미제시 2건·검증 차단 3건, 7B 서술은 각각 4건·1건이었다. 7B 추출은 2건 미제시, 3B 추출은 모두 응답했다. Gold 미적중만으로 대체 근거의 부재를 확정할 수 없다. 답변 불가 2건은 모두 출처 미제시로 보류했다.

7B가 자기 서술형 답변을 전부 통과시키고 인용과 답변이 같은 추출형에도 근거 부족을 다수 판정했다. 자기 평가 편향 및 기준 혼동 가능성이 있어 순위 결정과 서비스 적용을 보류한다. 다음은 사람 판정 기준과 비교 가능한 평가 데이터 구축이다.

결과 `data/evaluation/results/generators_dev_20261215_103429_139821.json`에 해시·모델·시간·비식별 지표를 저장했다. 테스트 170개 통과(신규 15개, 36.89초).

## 2026-12-15 생성 평가 dev v1과 검토 도구

기존 v3 dev 28개 답변 가능·2개 답변 불가 문항의 ID, 근거 그룹, 네 조건의 기준 상태를 `data/evaluation/generation_dev_v1.json`에 고정했다. 질문별 서술 정답이나 사람 판정은 아직 없다. 기준은 직전 103429 회차다. `python -B -m scripts.generation_review check`로 데이터와 결과 해시, 조건별 문항 구성을 대조했다. 120건 중 기존 출처 통과 72건을 재확인했다. 이번 작업에서는 재검색·생성·성능 재측정을 수행하지 않았다.

`GENERATION_REVIEW.md`에 검토 절차와 판정 기준을 정리했다. human 모드는 새 실행의 질문과 근거를 검토자 로컬 터미널에서만 표시하고 판정 결과를 회차 해시에 연결한다. score는 혼동행렬·일치율·Cohen’s κ를 재계산한다. 사람 검토 0건으로 실제 일치도는 미측정이다. 기존 회차는 답변 원문을 저장하지 않아 소급 판정할 수 없다.

Windows Conda Python 3.12.15. 모의 판정과 오류 처리 등 신규 13개 포함 183개 통과(32.27초). 실제 대화형 검토는 미실행이다. 기본 검색·생성 설정 유지.

## 2026-12-15 사람 검토 시작

기준 데이터 검사 후 별도 로컬 콘솔에서 human 모드로 dev 30문항 × 4조건 생성 및 자동 평가를 실행했다. 검토 시작 시점에 아래 명령으로 파일 연결 및 해시 검사를 통과했다. 최초 확인 시 사람 판정 0건으로 일치도와 보류 오류는 미측정이다. 같은 회차의 판정이 쌓이면 아래 명령으로 재집계한다.

```powershell
python -B -m scripts.generation_review score generators_dev_20261215_105104_643287.review.jsonl
```

## 2026-12-15 표본 검토

105104 회차의 판정 5건은 별도로 보존했다. `python -B -m scripts.generation_review sample`로 새 회차를 실행했다. 질문 중복 없이 조건별 5건씩 총 20건, 검색 Gold 완전 6·일부 4·미포함 4·답변 불가 2·자동 통과와 Gold 미적중 불일치 4건을 확인했다. 불일치 사례를 우선 분류한 탐색 표본이다. 테스트 185개 통과(30.08초).

112328 회차 실행 중 집계 범위를 표본으로 한정하도록 수정했다. 이 회차의 종료 시 자동 생성되는 요약은 cases와 changed_status에 전체 조건별 30건을 사용하므로 표본 집계에는 아래 명령을 사용한다. 재집계로 조건별 5건을 확인했다.

```powershell
python -B -m scripts.generation_review score generators_dev_20261215_112328_482959.review.jsonl
```

## 112328 회차 표본 예비 분석

판정 로그와 종료 요약에서 첫 7건만 확인했다. 나머지 13건은 미기록이며 건너뛰기와 중도 종료를 구분할 수 없다. 이전 회차 5건은 합산하지 않았다. 원본 score 결과에서 응답 결정은 3/7 일치(κ 0.125)였다. 검토자가 q025의 should_answer를 false로 정정했다. 원본을 보존하고 로그 해시와 정정 내역, 조건별 재집계를 같은 폴더의 `generators_dev_20261215_112328_482959.review.corrected.json`에 저장했다. 원본 score 명령은 정정 전 수치를 반환한다.

정정 후 응답 결정 4/7 일치(κ 0.276). 적절한 응답 2건, 적절한 보류 q025·q026, 과잉 응답 0건, 과도한 보류 3건(q021·q028·q020 모두 인용 불일치 차단). 자료가 충분하다는 판단만으로 차단된 답변의 정확성을 보장할 수 없다. 검증 기준 유지. 품질 판정은 추출형 q003·q007에서만 가능했고 관련성·근거성·완전성 모두 각각 2/2 긍정 일치로 κ는 정의되지 않는다. 불일치 우선 표본 4건은 모두 미기록이다. 모델 우열과 자동 채점 신뢰성 판단은 보류한다.

## 2026-12-15 미판정 13건 추가 검토

resume 모드로 112328 회차에서 판정이 없는 13건을 원래 순서로 표시했다. 114817 회차의 dev 30문항 × 4조건을 새로 생성·채점했다. 이전 7건과 중복 0건, 합집합이 원래 20건과 일치하며 13건의 응답 상태 변화는 0건이다. 원문 동일성은 확인하지 않았다. 검토 시작 시 신규 판정 0건이다. 신규 테스트 2개 포함 187개 통과(33.40초).

아래 명령은 추가 회차만 집계한다. 이전 7건은 q025 정정본을 사용한다.

```powershell
python -B -m scripts.generation_review score generators_dev_20261215_114817_312436.review.jsonl
```

114817 회차 9건 저장 시점에 검토자 요청으로 q013·q008의 complete를 true에서 false로 정정했다. 원본은 보존하고 같은 회차의 .review.corrections.json에 기록했다. 종료 시 자동 요약 대신 위 score 명령으로 재집계한다. 두 건의 반영을 확인했고 검토 모듈 테스트 18개가 통과했다. 이후 판정에 일괄 규칙을 적용하지 않는다.

## 2026-12-15 사람 평가 최종 집계

112328 회차 7건(q025 정정)과 114817 회차 13건(q013·q008 정정)을 각 회차의 자동 판정과 연결했다. 원표본과 동일한 질문 20개, 조건별 5개로 누락과 중복이 없다. 105104 회차는 제외했다. 로그·정정 파일 해시 및 집계는 `data/evaluation/results/generators_dev_20261215_112328_114817.combined.json`에 저장했다.

| 사람 판정 대비 | 일치 | κ | 과잉 응답 또는 과대평가 | 과도한 보류 또는 과소평가 |
|---|---:|---:|---:|---:|
| 응답 여부 | 13/20 | 0.271 | 2 | 5 |
| 관련성 | 9/11 | 0.389 | 1 | 1 |
| 근거성 | 8/11 | 0.377 | 1 | 2 |
| 완전성 | 10/11 | 0.744 | 1 | 0 |
| 세 항목 모두 충족 여부 | 8/11 | 0.377 | 1 | 2 |

답변 가능 14건 중 9건에 응답했다. q001·q012·q020·q021·q028은 인용 불일치로 차단됐다. 근거 부족 6건 중 4건은 보류했고 q008·q019에는 응답했다. 실제 응답 11건 중 사람 기준 8건이 세 항목을 모두 충족했다. 자동 판정은 q008을 과대평가하고 q011·q015를 과소평가했다.

불일치를 우선 포함한 탐색 표본이며 조건별 질문도 달라 모델 순위나 전체 정확도를 추론하지 않는다. 기존 결과만 재집계했다. 검토 모듈 테스트 18개 통과(0.56초), 조건별 혼동행렬 합과 통합 집계 일치 확인. 서비스 기본값 유지.

## 8-1 LangGraph 기본 경로

Windows Conda bible-rag Python 3.12.15에 LangGraph 1.3.3 및 필수 의존성 5개를 추가했다. 기존 설치 버전 변경 0건, pip check 통과. requirements.txt의 UTF-16과 기존 항목을 보존했다.

`app.rag.graph.BibleRAGGraph(service).ask(question)`로 명시적으로 선택한다. 기존 BibleRAG의 입력 검증·생성·근거 검증 코드를 공유한다. 요청마다 상태를 새로 구성하고 체크포인트 없이 실행하며 LangSmith 추적을 끈다. 빈 검색은 생성 없이 종료하고 정상 경로는 검증 후 응답만 반환한다. 기존 ask와 answer_from_chunks 및 기본 검색 설정을 유지했다.

실제 그래프 런타임에 모의 검색기·생성기를 연결했다. 정상 응답, 잘못된 인용, 출처 미제시, 요청 간 상태 분리와 빈 검색, 입력 오류, 생성 오류 전파를 확인했다. 전체 195개 통과(신규 7개, 33.36초). 실검색·Ollama 통합 품질과 지연은 미측정이다. 라우팅과 재시도는 후속 단계다.

```powershell
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no
```

## 8-2 질문 분류와 검색 라우팅

`BibleRAGGraph(service, routing=True)`에서만 분류 노드를 사용한다. QueryRouter의 분류와 실행을 분리해 기존 실험과 규칙을 공유한다. 유효한 단일 장절 범위는 읽기 전용 SQLite, 명시적 인용은 BM25, 나머지는 Hybrid로 검색한다. 참조 범위가 불완전하거나 전용 검색 결과가 없으면 원 질문으로 Hybrid를 사용한다. DB 예외는 전파한다. 실제 사용 경로는 요청 상태에만 기록한다. 기본 서비스, 그래프 기본값, 검증 기준은 유지했다.

`python -B -m scripts.benchmark_routing --compare-graph` 실행. Windows Conda Python 3.12.15, LangGraph 1.3.3, v3 dev 답변 가능 28건, 기존 로컬 E5-small Exact·기본 BM25·RRF 50/10·Top5. 경로별 준비 1회 후 3회 실검색했다. 그래프만 모의 생성 및 검증 시간을 포함한다.

| 경로 | MRR@5 | 평균/P50/P95 ms |
|---|---:|---:|
| Hybrid | 0.6107 | 43.74/43.34/53.82 |
| 독립 라우터 | 0.6393 | 42.75/43.61/55.07 |
| 그래프 라우터 | 0.6393 | 43.68/44.58/53.97 |

세 경로 모두 Hit 22/28, Range Recall 0.7679, Verse Recall 0.6416, Full 13/28이다. 라우터와 그래프의 반환 ID 순서가 전 문항에서 일치했다. SQLite 3건 중 q013만 첫 정답이 5→1위로 바뀌었다. 나머지 25건은 Hybrid였다. BM25 단독 분기는 모의 테스트로만 확인했다. 실제 생성 품질과 전체 응답 지연은 미측정이다.

결과와 데이터셋 해시는 `data/evaluation/results/graph_routing_v3_dev_20261215_150448_049011.json`에 저장했다. 신규 테스트 5개 포함 전체 200개 통과(31.19초).

## 8-3 생성 전 근거 충분성 판단

`BibleRAGGraph(service, check_evidence=True)`는 검색 후 서비스의 로컬 생성 모델로 질문과 검색 문맥을 평가한다. 충분하다는 판정과 유효한 자료 번호가 있어야 생성한다. 부족하거나 형식이 잘못되면 보류하며 기존 생성 후 인용 검증도 유지한다. 빈 검색은 판단 호출 없이 종료한다. routing과 독립적으로 설정하며 기본 비활성이다.

`python -B -m scripts.benchmark_sufficiency` 실행. Windows Conda Python 3.12.15, 로컬 Qwen2.5 3B·7B, 온도 0. v3 dev 30건 기본 Hybrid Top5를 재검색해 두 검토 회차의 ID 순서와 대조했다. 동일 문맥에서 모델별 1회 판단했다. 검색·사전 적재·답변 생성 제외, 지연 단위 ms. 표본 20건은 q025 등 정정을 반영했다.

| 모델 | 충분/부족/형식 오류 30건 | 평균/P50/P95 | 사람과 판단 일치 | κ | 기존 응답에 적용 시 일치 |
|---|---|---|---|---|---|
| 3B | 22/7/1 | 369/356/418 | 16/20 | 0.524 | 12/20 |
| 7B | 21/9/0 | 695/698/807 | 18/20 | 0.783 | 14/20 |

3B는 q019 차단, q008·q018 통과 오류, q013·q017 차단 오류, 표본 밖 q023 형식 오류가 있었다. 7B는 근거 부족 6건 모두 차단했지만 q017·q021도 차단했다. q021은 기존 검증에서도 보류됐다. 두 모델 모두 답변 불가 2건은 부족으로 판정했다.

기존 네 조건 혼합 표본의 응답 여부에 판단 결과를 적용한 시뮬레이션에서 과잉 응답/과도한 보류는 기존 2/5에서 3B 1/7, 7B 0/6이다. 기존 일치 13/20 대비 7B 순증은 1건이다. 답변을 새로 생성하지 않았고 라우팅 적용 시 문맥도 달라질 수 있어 통합 성능으로 해석하지 않는다. 7B는 추가 검증 후보로 유지한다.

결과 `data/evaluation/results/sufficiency_dev_20261215_151222_338561.json`에 설정, 모델 식별자, 해시, 비식별 판정을 저장했다. 모의 그래프 분기 및 집계 등 신규 17개 포함 전체 217개 통과(37.29초).

## 8-4 인용 불일치 복구

`BibleRAGGraph(service, recover_quotes=True)`에서만 활성화한다. 출처와 근거 ID가 일치하고 범위가 유효한데 인용 검증이 실패하면 초안을 폐기한다. 선언된 청크에서 한 번만 절을 선택하고 선택 절만으로 충분성을 판단한 뒤 원래 청크 번호로 다시 검증한다. 통과 시 절 원문을 반환한다. 빈 선택·잘못된 출력·불충분·재검증 실패는 보류한다. 추가 모델 호출은 최대 2회다.

`python -B -m scripts.benchmark_recovery` 실행. Windows Conda Python 3.12.15, Qwen2.5 온도 0, dev 30건 기본 Hybrid Top5 재검색 후 모델별 1회 실제 생성. 같은 초안에서 복구 전후를 비교했다. 검색·사전 적재 제외, 복구 포함 평균/P50/P95와 전체 30건 평균 추가 시간은 ms 단위다.

| 모델 | 최초→최종 출처 통과 /28 | 시도→복구 | 복구 절 Hit/Full | 평균/P50/P95 | 추가 |
|---|---:|---:|---:|---:|---:|
| 3B | 9→19 | 15→10 | 10/3 | 2277/2037/4687 | 230 |
| 7B | 14→21 | 10→7 | 7/3 | 4120/3859/8795 | 248 |

3B는 q001·q012·q020·q028 복구, 이 중 q012·q028만 Full이다. 7B는 q001·q012·q028 최초 통과, q020 부분 복구다. 두 모델 모두 q021 선택 절이 불충분해 보류했다. 기존 7B 실험과 최초 통과 수가 달라 같은 실행 내 결과만 비교한다. 답변 불가 두 건은 모두 보류했다. 3B q008은 최초 통과해 복구 경로만으로 과잉 응답을 막을 수 없다.

8-3 모델 해시와 검색 ID 순서를 검증한 뒤 기존 선판정을 재적용한 모의 비교에서 목표 중 7B q021만 선차단됐다. 전체 복구 중 두 모델 모두 q023이 제외돼 3B 9건, 7B 6건이 남았다. 복구 답변의 의미 품질은 사람 미평가이며 Gold 부분 일치를 완전한 답변으로 해석하지 않는다. 기본 비활성 유지.

결과 `data/evaluation/results/recovery_dev_20261215_152036_672778.json`. 모의 그래프·검증 및 집계 등 신규 17개 포함 전체 234개 통과(36.15초).

## 8-5 제한된 재검색과 재생성

`BibleRAGGraph(service, retry=True, recover_quotes=True)`에서 retry는 충분성 검사를 함께 켠다. 부족 판정이면 Hybrid→Dense, SQLite·BM25→Hybrid로 1회 재검색한다. 새 청크가 없거나 재판정이 불충분하면 종료한다. 빈 검색·잘못된 충분성 출력·명시적 출처 미제시는 보류한다. 생성 JSON·스키마·출처 오류는 보강된 지시로 1회 재생성하고 재검증한다. 절 복구가 활성화되면 인용 불일치에는 절 복구만 수행한다. 통신·DB 예외는 호출자에게 전파한다. 기본 비활성이다.

`python -B -m scripts.benchmark_retries` 실행. Windows Conda Python 3.12.15, Qwen2.5 3B·7B, 온도 0, v3 dev 30건 각 1회. 라우팅을 끄고 기본 Exact Hybrid Top5에서 시작해 실제 검색·판단·생성·검증을 실행했다. 사전 로딩 제외, 그래프 전체 지연은 ms 기준이다.

| 모델 | 재검색/재판정 통과/최종 응답 | 재생성 성공/시도 | 절 복구 성공/시도 | 출처 통과 /28 | 평균/P50/P95 |
|---|---|---|---|---|---|
| 3B | 9/2/1 | 1/1 | 8/11 | 19 | 2337/2088/4738 |
| 7B | 10/3/1 | 0/0 | 7/11 | 19 | 4882/4499/9924 |

재검색 후 3B q018과 7B q023은 절 복구까지 거쳐 응답했다. q002는 3B 재생성으로 통과했다. 두 모델 모두 q008·q019와 답변 불가 2건은 보류했다. 출처 통과가 의미 정확성을 보장하지 않는다.

| 답변 가능 28건의 최종 검색 문맥 | Hit@5 | MRR | Range Recall | Verse Recall | Full |
|---|---:|---:|---:|---:|---:|
| 최초 Hybrid | 22/28 | .6107 | .7679 | .6416 | 13/28 |
| 3B 재검색 반영 | 23/28 | .6274 | .8036 | .6446 | 13/28 |
| 7B 재검색 반영 | 23/28 | .6048 | .8036 | .6625 | 14/28 |

재검색 문항은 새 문맥, 나머지는 최초 문맥을 집계했다. 7B의 MRR 하락과 추가 비용을 고려해 채택은 보류한다. 라우팅 전용 경로는 모의 테스트로 확인했다. 결과 `data/evaluation/results/retries_dev_20261215_153332_452169.json`. 신규 14개 포함 전체 248개 통과(31.18초).

## 8-6 기존 서비스와 통합 그래프 비교

`python -B -m scripts.benchmark_integrated` 실행. Windows Conda Python 3.12.15, LangGraph 1.3.3, Qwen2.5 3B·7B Q4_K_M, 온도 0. v3 dev 30건 × 두 모델 × 두 경로, 조건별 1회다. 기존 BibleRAG.ask와 routing·check_evidence·recover_quotes·retry를 켠 그래프의 ask를 문항별로 순서를 교대해 각각 실검색했다. 기본 Exact E5-small + BM25 + RRF 50/10, Top5. 준비 검색·모델 사전 로딩·사후 채점은 시간에서 제외했다. 테스트 실행이 비교 일부와 겹쳐 지연에 변동이 있을 수 있다.

| 모델·경로 | 출처 통과 /28 | 인용 청크 Hit/Full | 7B 자동 3항목 통과 /채점 | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|
| 3B 기존 | 10 | 8/5 | 6/10 | 2006/1641/3805 |
| 3B 그래프 | 20 | 18/11 | 12/20 | 2228/2091/4359 |
| 7B 기존 | 15 | 14/8 | 14/15 | 3641/3480/7948 |
| 7B 그래프 | 21 | 21/11 | 17/21 | 4347/3827/10323 |

| 최종 검색 문맥 /28 | Hit | MRR | Range Recall | Verse Recall | Full |
|---|---:|---:|---:|---:|---:|
| 기존 두 모델 | 22 | .6107 | .7679 | .6416 | 13 |
| 3B 그래프 | 23 | .6512 | .8036 | .6446 | 13 |
| 7B 그래프 | 23 | .6048 | .8036 | .6446 | 13 |

3B 그래프 신규 응답 11건, q008 보류 전환, 평균 +222ms. 7B 그래프 신규 7건, q017 보류 전환, 평균 +705ms. 두 그래프 모두 q008·q019 보류. 답변 불가 2건은 네 조건 모두 보류했다. 3B 그래프 q016·q021은 인용 청크 Gold 미적중이다. 7B 그래프는 q021 보류, q028은 기존 인용 Full에서 일부로 하락했다. 세부 경로의 단독 효과는 이 실험으로 분리할 수 없다.

인용 청크의 범위가 겹쳐도 정확한 인용 절과 답변 의미의 일치를 보증하지 않는다. 7B 자동 채점 66건은 자기 평가 편향이 가능한 참고치다. 3B 그래프는 지연 대비 개선 후보, 7B 그래프는 인용 적중 우선 후보로 유지한다. 소표본·단일 실행으로 기본 경로를 바꾸지 않는다.

결과 `data/evaluation/results/integrated_dev_20261215_154408_230833.json`에 모델 및 데이터셋 해시, 설정, 비식별 지표를 저장했다. 실행 후 문항별 값으로 인용 Hit/Full 합계를 추가하고 기존 요약·대응 쌍을 대조했다. 신규 테스트 6개 포함 전체 254개 통과(37.30초).

## 9-1 FastAPI 로컬 검색과 질의

Windows Conda Python 3.12.15에 FastAPI 0.168.1과 Starlette 1.10.0을 추가했다. 기존 버전 변경 0건, pip check 통과. 실행은 `python -m app.api.main`, 사용법은 API.md에 기록했다.

127.0.0.1:8000에서 POST /v1/search와 POST /v1/ask를 제공한다. 기존 BibleRAG 기본 설정을 유지하고 프로세스 시작 시 초기화한다. 대화 이력은 저장하지 않는다. KRV 전용, 질문 1~1000자, k 1~20(기본 5)은 API 입력 제한으로 정했다. 검증된 출처와 보류 상태를 구분하며 오류에 질문과 내부 예외 내용을 싣지 않는다. 로컬 개발용으로 인증·스트리밍·동시성 제어 및 전체 외부 송신 감사는 이번 단계 범위에서 제외했다.

테스트 271개 통과(신규 17개, 30.70초). `python -B -m scripts.check_api`에서 실제 검색 및 Ollama 3B를 연결해 dev q003·q025 각 1회 확인했다. 둘 다 검색 5건, q003 응답 출처 1건, q025 보류 출처 0건이다. 별도 임시 루프백 포트에서 Uvicorn의 스키마 200, 공백 질의 422, 검색 200 및 정상 종료를 확인했다. 별도 성능 평가는 수행하지 않았다.

## 9-2 검증 완료 후 응답하는 SSE

`POST /v1/ask/stream`은 기존 BibleRAG 검색·생성·인용 검증을 사용한다. progress에는 단계만 보내며 result는 검증 후 기존 질의 API의 응답 변환을 공유한다. 잘못된 입력은 HTTP 422, 시작 후 예외는 공개 오류 코드만 담은 error 이벤트로 종료한다. 진행 중 동기 모델 호출의 즉시 취소와 타임아웃 제어는 이번 범위에서 제외했다. 기본 검색·생성 설정과 의존성 변경 없음.

Windows Conda Python 3.12.15, 임시 루프백 Uvicorn 및 로컬 Ollama 3B로 v3 dev 두 문항을 각 1회 확인했다. 요청 시작 기준 searching/generating/verifying/result 수신 시간은 q003 44/82/8720/8721ms(응답, 출처 1건), q025 2/31/675/675ms(보류, 출처 없음)였다. 진행 이벤트에 단계만 포함된 것을 검사했고 서버는 정상 종료했다. 두 사례의 관측값으로 성능 개선 여부는 판단하지 않는다. 전체 테스트 280개 통과(신규 9개, 30.82초).

## 9-3 동시성, 캐싱, 타임아웃

JSON과 SSE가 프로세스당 백엔드 작업 슬롯 1개를 공유한다. 사용 중이면 대기열 없이 backend_busy를 반환한다. 기본 처리 시간은 30초이며 SSE의 검색·생성·검증은 같은 예산을 사용한다. 초과하면 504 또는 SSE request_timeout 이벤트로 종료한다. 동기 호출은 실행이 끝나야 슬롯을 반환한다. API용 Ollama 클라이언트에 별도의 단계별 30초 HTTP 타임아웃을 적용했다.

검색 API와 SSE 검색은 정규화한 질문·번역·k를 키로 메모리 캐시를 공유한다. 64개 한도와 60초 TTL로 설정했다. 일반 질의는 기존 BibleRAG 경로를 실행한다. 검색·생성 기본값과 인용 검증은 기존과 동일하다.

Windows Conda Python 3.12.15에서 캐시 재사용·만료·축출, 두 형식의 타임아웃, 늦게 끝나는 작업의 슬롯 유지, 늦은 초안 미노출을 모의 백엔드로 검증했다. 전체 283개 통과(신규 3개, 36.64초). 실제 로컬 검색과 Ollama를 사용한 ASGI 점검에서 q003은 출처 1건과 응답, q025는 출처 없이 보류했다. 실제 동시 부하와 지연 개선폭은 미측정이다.

## 9-4 API 관측성과 외부 송신 점검

GET /v1/metrics에서 프로세스 단위 요청·결과·평균 지연·캐시 집계를 제공한다. SSE는 응답 본문 종료까지 측정하고 오류 이벤트를 HTTP 상태와 별도로 기록한다.

Windows Conda Python 3.12.15에서 전체 테스트 288개 통과(신규 5개, 29.91초). `python -B -m scripts.check_api`로 기본 검색기와 로컬 Ollama 3B를 사용해 v3 dev q003·q025 각각 검색·JSON 질의·SSE 질의를 1회 실행했다. 요청 6건, 캐시 적중 2건·미적중 2건. q003은 응답, q025는 보류로 두 질의 방식의 상태가 일치했다. Python 감사 훅에서 루프백 연결 2건·주소 조회 1건, 외부 시도 0건을 확인했다. 외부 대상 차단은 가상 이벤트로 검증했다. 감사 훅은 점검 스크립트 전용이며 별도 프로세스·네이티브 직접 통신은 미측정이다.

## 2026-12-16 10-1 로컬 웹 화면

현재 환경과 동일 출처 API 연동을 고려해 FastAPI가 HTML·CSS·JavaScript를 직접 제공하도록 했다. 프로젝트 루트에서 `python -m app.api.main` 실행 후 http://127.0.0.1:8000/ 에 접속한다. 루트와 /assets 전용 디렉터리를 연결하고 CSP를 동일 출처로 한정했다. 질문마다 /v1/ask를 호출하고 이력은 현재 페이지 메모리에만 유지한다. 인용 청크는 접고 펼칠 수 있다.

전체 289개 테스트 통과(37.19초). 정적 파일 제공과 경로 범위를 ASGI에서 검사했다. 헤드리스 Chrome의 로컬 HTML 및 모의 응답으로 예시 질문 제출, 출처 펼치기와 HTML 문자 이스케이프를 확인했다. 실제 브라우저와 Ollama의 통합 점검, SSE 화면 연동은 후속 작업이다.

## 2026-12-16 10-2 검색 및 구절 뷰어

기존 입력창에서 질문하기와 구절 검색을 선택할 수 있다. 구절 검색은 /v1/search를 호출하고 응답 순서와 건수를 표시한다. 검색 결과와 답변 인용은 참조 링크로 표시하며 같은 구절 창에서 API가 제공한 청크 범위와 본문을 확인한다. 구절 창을 닫으면 링크로 포커스가 돌아간다. 검색 결과가 비어 있으면 빈 상태를 표시하고 입력은 후속 질문을 위해 유지한다.

Windows Conda에서 Python 테스트 289개 통과(34.00초). 로컬 HTML과 모의 API 응답을 사용한 헤드리스 Chrome에서 순위순 결과, 빈 결과, 출처 열기와 닫기, 포커스 복귀, 본문 텍스트 렌더링을 확인했다. 실제 브라우저와 검색 백엔드의 통합 및 성능은 후속 작업에서 검증한다.

## 2026-12-16 10-3 웹 스트리밍과 접근성

브라우저의 질문 요청을 POST /v1/ask/stream으로 연결했다. UTF-8 디코더와 이벤트 경계 버퍼를 사용해 검색·생성·검증 진행 상태를 알리고 최종 result에서 답변과 출처를 표시한다. error와 완료 이벤트 없는 연결 종료는 재시도 가능한 상태로 표시한다. 구절 검색은 기존 JSON API를 사용한다. 상태 알림, 입력 필드 설명, 키보드 포커스 표시를 보강했다.

Python 테스트 289개 통과(38.31초). Chrome 모의 스트림에서 한글 바이트 분할, 검증 전 답변 미표시, 연결 종료와 시간 초과, 500px 화면을 확인했다. 실제 로컬 ASGI 점검에서 q003은 출처 1건과 함께 응답하고 q025는 보류했다. 브라우저와 실제 백엔드를 동시에 연결한 검증에서는 완료 신호를 받지 못했다. 해당 E2E 확인은 11단계에 남겨 뒀다. 성능 비교는 수행하지 않았다.

## 2026-12-16 11-1 브라우저 E2E

Windows Conda bible-rag Python 3.12.15에서 로컬 Ollama를 실행한 상태로 python -B -m scripts.check_browser를 실행한다. scripts/check_browser.py는 임시 포트에서 Uvicorn을 시작하고 별도 프로필의 헤드리스 Chrome을 DevTools로 제어한다. 고정 시간 대기 대신 화면의 요청 상태와 결과를 확인한다. 제품 코드와 기본 검색·생성 설정은 유지했다.

Gold Standard v3 SHA-256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 첫 실행은 샌드박스에서 페이지 확인 단계 중 PermissionError로 종료됐다. 승인된 샌드박스 외부 실행 1회에서 dev q003 검색 5건, SSE 답변 인용 1건, q025 보류 및 인용 0건을 확인했다. 검색과 인용 링크에서 구절 창 열기·닫기 및 포커스 복귀를 확인했다. API 요청은 총 3건이다. Python 소켓 감사에서 차단은 없었으며 Chrome 및 Ollama 프로세스의 통신은 감사 범위 밖이다.

python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 결과 289개 통과(32.64초). 두 사례의 연결 검증으로 답변 정확도나 성능 변화는 판단하지 않는다. 다음 작업은 dev 검색·생성 품질 회귀 점검이다.

## 2026-12-16 11-2 기본 경로 품질 회귀 점검

scripts/check_quality_regression.py와 tests/test_quality_regression.py 추가. Windows Conda bible-rag Python 3.12.15, Gold Standard v3 SHA-256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. python -B -m scripts.check_quality_regression 2회. 8-6 integrated_dev_20261215_154408_230833.json의 baseline과 동일한 모델 digest의 Qwen2.5 3B, 온도 0, Exact E5-small + BM25 + RRF 50/10 Top5. 7B 사후 자동 채점. prepare_dev로 순위 확인 후 매회 답변 가능 28건 별도 실검색, dev 30건 BibleRAG.ask 재검색·생성. 과거 8-6은 그래프와 교대 실행했고 이번에는 기본 경로만 실행했다. 비교에 필요한 비식별 기준 파일은 로컬에 있어야 한다.

두 실행 모두 기준 대비 차이를 감지해 종료 코드 1. Top5 ID와 순서는 30/30 동일했다. 답변 가능 28건 Hit@5 .785714, MRR@5 .610714, Range Recall .767857, Verse Recall .641632, Full Coverage .464286으로 모두 변화 없음. 출처 통과 10→9, 인용 청크 Hit 8→7, Full 5→5. q024만 응답에서 보류로 바뀌었다. 답변 불가 2/2 보류 및 생성 형식 오류 0건 유지. 7B 관련성·근거·완전성 동시 통과 6/10→4/9. q003·q010 판정 변경, q024 채점 제외. 자동 판정은 사람 평가와 다를 수 있다.

평균/P50/P95 ms 기준 검색은 이전 Hybrid 비교 36.74/35.79/45.73, 이번 37.44/36.81/46.46 및 35.30/34.69/41.72. 검색 포함 ask는 8-6 2006/1641/3805, 이번 2311/1851/4644 및 2080/1853/3767. 실행 순서와 부하 차이로 지연 변화의 원인을 단정하지 않는다.

별도 prepare_dev 검색 후 q024만 benchmark_generators.evaluate_one으로 같은 청크에 2회 생성한 결과 모두 accepted. 전체 실행의 보류 원인은 미확정이다. 후속 실험에서 전체 순서와 단독 실행을 대조하고 생성 시 출처 미제시와 검증 탈락을 구분한다. q003·q010은 생성과 채점 변동을 분리해 확인한다. 기본값 유지.
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 결과 295개 통과(30.92초).

## 2026-12-16 11-2 후속 생성·채점 재현성

scripts/diagnose_reproducibility.py 및 tests/test_diagnose_reproducibility.py 추가. Windows Conda bible-rag Python 3.12.15에서 python -B -m scripts.diagnose_reproducibility 1회 완료. 위 11-2와 동일한 v3 해시와 기본 검색 설정, 8-6 기록과 3B·7B 모델 digest 일치, 온도 0. dev 30건 기본 순차 1회, 8-6의 3B 기본·그래프 교대 1회, q024·q010·q003 순서로 문항별 기본 경로 연속 2회. 기본 경로 66회 모두 실검색 Top5 ID와 순서가 기준과 일치했다. 검증 통과한 대상 답변은 7B 최초 채점 후 같은 입력으로 1회 재채점했다. 생성 객체와 채점 입력은 메모리에서만 비교했다.

세 문항 모두 4회에서 생성 객체가 각각 2종이었다. 판정 코드는 관련성·근거 지지·완전성 순으로 1이 통과다.

- q024는 4/4 출처를 제시했으나 정규화 후 인용문이 지정 청크와 일치하지 않아 보류했다. 이전 별도 실행 2회 통과와 차이가 있다. 이번 연속 실행은 모델을 초기화하지 않았다.
- q010은 4/4 기존 출처를 유지했다. 최초·재채점 4쌍 중 2쌍에서 동일 입력의 근거 지지가 111→101로 바뀌었다. 나머지 2쌍은 101 유지. 8-6은 111이었다.
- q003은 4/4 기존 출처를 유지했고 채점 입력 2종에서 8회 모두 010이었다. 8-6은 001이었다. 당시 생성 원문이 없어 차이의 원인은 특정할 수 없다.

8-6의 7B 생성 경로 및 전체 채점 순서는 재현하지 않았다. 실행 순서와 모델 상태의 인과관계는 미확정이다. 자동 채점 단일 결과로 품질 하락을 확정하지 않으며 인용 검증과 서비스 기본값을 유지한다. 위 pytest 명령으로 298개 통과(35.21초). 테스트와 실험이 일부 겹쳤으며 성능 비교는 하지 않았다. 다음 작업은 기본 경로 자원과 지연 측정이다.

## 2026-12-16 11-3 기본 경로 자원 및 지연

`python -B -m scripts.benchmark_service_resources`로 Windows Conda Python 3.12.15, Ollama 0.40.22, GPU 환경에서 측정했다. v3 SHA-256은 11-2와 동일하다. Exact E5-small + BM25 + RRF 50/10 Top5, Qwen2.5 3B digest 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b, 온도 0. FastAPI 기본 POST /v1/ask를 ASGI TestClient에서 순차 호출했다. 각 실행은 새 Python 프로세스에서 서비스 팩토리 초기화와 첫 q003 요청을 측정하고, 곧바로 같은 q003을 포함한 dev 30건을 한 번 실행했다. 전체 지연에는 HTTP 직렬화와 ASGI 처리가 포함된다. 브라우저, 실제 HTTP 소켓, SSE와 동시 부하는 별도다.

| 항목 | 첫 실행 | 두 번째 실행 | 세 번째 실행 |
|---|---:|---:|---:|
| 모델 사전 적재 | 미적재 | 적재 | 미적재 |
| 서비스 팩토리 초기화 ms | 29,617 | 30,829 | 32,548 |
| 첫 q003 / 직후 동일 질의 ms | 5,272 / 990 | 1,671 / 1,146 | 8,272 / 993 |
| 첫 요청 Ollama load_duration ms | 수집 전 | 40.11 | 6,624.88 |
| dev ask 평균/P50/P95 ms | 2338/1913/4734 | 2106/1599/3497 | 2338/1896/4752 |
| dev 검색 평균/P50/P95 ms | 34.09/32.58/43.00 | 34.28/34.19/39.48 | 34.36/33.41/41.37 |
| dev 생성 평균/P50/P95 ms | 2301/1874/4700 | 2069/1563/3461 | 2301/1857/4718 |
| dev 검증 평균/P50/P95 ms | .02/.02/.04 | .02/.02/.04 | .03/.02/.05 |
| Python 작업 집합 표본 최대 MiB | 1380.9 | 1383.6 | 1398.8 |
| Ollama 프로세스 작업 집합 합계 표본 최대 MiB | 83.1 | 82.7 | 85.2 |
| 장치 전체 VRAM 시작/표본 최대 MiB | 5413/7608 | 2939/3065 | 767/2970 |
| Ollama 보고 모델 VRAM MiB | 2063.3 | 2063.3 | 2063.3 |

작업 집합은 Windows Get-Process, 장치 전체 VRAM은 nvidia-smi로 채취했다. 수집 간격은 한 표본의 수집 시간에 1초 대기를 더한 값이다. 실행별 주기 표본은 46/42/48개이며 짧은 피크는 놓칠 수 있다. Ollama 작업 집합은 이름이 ollama로 시작하는 프로세스의 합계이며 공유 메모리 중복 및 프로세스명의 영향을 받는다. 장치 VRAM에는 다른 앱이 포함되고 실행별 시작값이 달랐다. Ollama 모델 VRAM은 /api/ps의 size_vram으로 기록했다. 세 번째 실행은 기존 모델의 자연 만료 후 시작했다. 적재 후 30건의 Ollama load_duration 평균/P50/P95는 2차 15.32/13.87/26.60ms, 3차 14.79/13.04/28.31ms였다. 생성이 전체 지연의 대부분을 차지했다. 11-2는 서비스 직접 호출이므로 ASGI 경로와 실행 조건이 다르다. 이번 지연은 운영 용량이나 품질 회귀 판정에 사용하지 않았다.

pytest 기존 명령으로 301개 통과(31.51초). 최초 시도의 Windows PowerShell 실행 파일 경로 오류는 시스템 디렉터리에서 찾도록 수정했다.

## 2026-12-16 11-4 로컬 API 보안 회귀 테스트

app/api/main.py에서 Origin이 있으면 요청 스킴과 Host로 만든 출처 하나와 정확히 일치해야 한다. 외부 출처, 다른 포트·스킴, null 및 중복 Origin은 백엔드 실행 전에 403으로 거부한다. Origin이 없는 로컬 클라이언트는 기존 Host 검사를 거친다. 응답에 X-Content-Type-Options nosniff와 Cross-Origin-Resource-Policy same-origin을 적용했다. 배포 범위는 루프백 단일 출처이며 이 검사는 클라이언트 신원을 인증하지 않는다.

tests/test_api.py에 합성 입력 기반 19건을 추가했다. 변경 전 19건 실패, 변경 후 해당 파일 41건 통과. Windows Conda Python 3.12.15에서 python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short 결과 320건 통과(31.62초). 기존 오류·통계 비식별, SSE 및 소켓 감사 테스트 포함. python -B -m scripts.check_browser 실제 Chrome → FastAPI → Ollama 1회 통과. q003 검색 5건과 인용 1건, q025 보류와 인용 0건 확인. Python 소켓 감사 범위 밖인 별도 프로세스의 통신 및 운영체제 로그는 미검증이다. 성능 재측정은 생략했다. 다음 작업은 실행 환경 재현성 점검과 Docker 검토다.

## 2026-12-16 11-5 실행 환경 및 Docker 검토

Windows Native Conda bible-rag Python 3.12.15, pip 26.2.2에서 python -B -m scripts.check_environment 실행. requirements.txt의 138개 고정 버전이 모두 일치하고 pip 제외 추가 패키지 0개, pip check 통과. UTF-16을 UTF-8로 변환하고 Git 기준본과 줄별 내용 일치를 확인했다. python -B -m pip --isolated --disable-pip-version-check install --dry-run --no-index --no-cache-dir -r requirements.txt 성공. 기존 환경의 설치 충족 여부를 확인했으며 새 환경 설치는 미검증이다.

scripts/check_environment.py와 tests/test_check_environment.py를 추가했다. 11-4와 같은 pytest 명령으로 325건 통과(30.60초). README 실행 절차 및 docs/environment.md에 준비 조건을 기록했다. Docker CLI가 PATH에 없어 정적 검토만 수행했다. Windows 설치 메타데이터의 Linux 조건부 의존성 후보 7개, 루프백 통신과 자산 마운트 제약을 확인해 Windows를 기준 환경으로 유지한다. 검색·생성 성능은 이번 점검 대상에서 제외했다. 다음 작업은 README와 아키텍처 문서 최신화다.

## 2026-12-16 11-6 README 및 아키텍처 문서 최신화

README를 로컬 실행, 현재 서비스 기능, v3 dev 검색 기준선 및 테스트 진입점 중심으로 정리했다. docs/architecture.md에 데이터 준비, Exact Dense·BM25·RRF, 생성·인용 검증, API·SSE·캐시, 선택형 LangGraph 경로를 기록했다. 검색 지표는 11-2, 지연은 11-3의 값을 인용했다. 이번에는 재측정 없이 코드와 기존 기록을 대조했다.

문서의 로컬 링크 13개와 Python 모듈 참조 8개를 확인했다. Windows Conda Python 3.12.15에서 기존 pytest 명령으로 325개 통과(31.08초). 다음 작업은 실험 보고서 작성이다.

## 2026-12-16 11-7 실험 보고서

docs/experiments.md에 기본 검색 기준선, 후보 누락과 결합 순위 실패, dev 선정과 고정 test 비교, 생성·인용 검증, 사람·자동 채점 한계, 지연·자원 사용량을 정리했다. README와 ROADMAP.md에서 보고서 및 다음 단계로 연결했다. 기존 비식별 집계와 평가 코드를 근거로 작성했고 모델이나 평가를 재실행하지 않았다.

Windows Conda Python에서 보고서와 README의 로컬 링크 15개, 후보 실패 분해 및 test 지연 비율을 확인했다. git diff --check 통과. 문서 변경이므로 전체 pytest는 재실행하지 않았다. 다음 작업은 라이선스 확인이다.

## 2026-12-16 11-8 라이선스 1차 확인

공개 자료 조회 승인 후 대한성서공회, crizin/bible-db NOTICE, Ollama 및 모델 카드·약관을 대조했다. docs/licenses.md와 docs/python-licenses.csv를 추가하고 README 출처 및 ROADMAP을 갱신했다. 기본 3B는 연구·평가 목적의 Qwen Research License다. Git 파일명 기준 KRV 원자료 경로 5개, 평가 경로 65개가 추적 중이다. 내용·이력·원격 공개 여부는 미검증이다.

Windows Conda Python에서 목록 138개와 requirements.txt의 이름·버전·순서 일치, SPDX 해석 114개, 분류만 19개, 추가 확인 5개 및 문서 로컬 링크를 검증했다. 문서 작업으로 pytest와 모델 평가는 생략했다. 자체 코드 라이선스와 공개 대상은 권리자 결정이 필요하다.

## 2026-12-18 포트폴리오 공개 후보 범위

사용자 결정에 따라 코드·문서·검토한 합성 테스트를 공개 후보로 두고, 자체 코드 라이선스는 미선택 상태로 기록했다. docs/publication.md에 배포 전 절차와 제외 범위를 작성하고 라이선스 문서 및 로드맵을 연결했다. 로컬 참조 이력 60개 커밋의 경로명과 현재 추적 목록을 대조했다. 원자료 5개와 평가 경로 65개가 양쪽에서 확인됐다. 파일 내용이나 원격 공개 상태는 확인 범위에 포함되지 않았다.

검증은 app, scripts, tests 및 pytest.ini만 복사한 프로젝트 내 임시 디렉터리에서 기존 pytest 명령으로 수행했다. Windows Conda Python에서 325개 통과(36.35초). 이 복사본은 데이터·모델 자산 없이 테스트를 실행할 수 있는지 확인하기 위해 사용했다. 공개 파일의 개별 검토와 실제 로컬 서비스 통합 및 성능 재측정은 이번 범위에 포함되지 않았다.

## 2026-12-18 공개본 구성 목록 검증

docs/publication-files.txt에 121개 파일을 고정했다. README와 아키텍처·실험 문서에서 내부 개발 기록 링크를 제거하고 필요한 조건을 공개용 문서에 담았다. docs/licenses.md에 소스 공개, 바이너리·컨테이너, 모델 제공 시의 확인 항목을 추가했다. 원자료·평가 자료와 원문 출력 수동 진단 스크립트 등은 목록에서 제외했다. 자체 코드 라이선스는 사용자가 결정한 대로 미선택 상태다.

목록만 복사한 임시 디렉터리에서 Windows Conda Python 테스트 325개 통과(36.37초). 공개 문서 로컬 링크 21개를 확인했고 키 형식과 개인 홈 경로를 검사한 패턴에 일치하는 항목은 0건이었다. 패턴 점검 범위에는 파일 전체에 대한 비밀 검증이나 원격 및 Git 이력 점검이 포함되지 않는다. 모델·데이터가 필요한 실제 API 검증과 성능 측정은 이번 단계에서 실행하지 않았다.

## 2026-12-18 로컬 공개본 미리보기

공개 목록의 파일 121개만 release-preview/에 복사했다. 테스트 전후로 전체 파일 경로와 SHA-256을 원본과 대조했다. 복사본에서 Windows Conda Python으로 기존 pytest 명령을 실행해 325개가 통과했다(36.51초). .gitignore에 미리보기 폴더를 추가했고 추적 파일과 별도 .git 디렉터리가 없음을 확인했다. 로컬 공개본을 확인한 뒤 저장소와 공개 시점을 결정하겠다는 사용자 선택을 반영했다. 실제 API 및 성능 재측정은 이번 단계 범위에 포함되지 않았다.

### 포트폴리오 저장소 결정

사용자 결정에 따라 이미 공개된 기존 GitHub 저장소에서 개발과 포트폴리오 관리를 이어간다. release-preview/는 검토용 로컬 복사본으로 유지한다. 다음 작업은 현재 추적 중인 원자료와 평가 파일의 공개 범위 검토다. 문서 변경으로 pytest 및 성능 측정은 생략했다.

### 기존 저장소의 추적 자료 검토

Git 경로 집계에서 원자료 JSONL 2개, 부속 파일 3개, 평가 입력·명세 3개, 사람 검토·통합 파일 9개, 그 외 결과 53개를 확인했다. 정규화 입력과 고정 v3 해시, 품질 회귀 기준 결과, 고정 test 전략 참조 관계를 코드에서 확인했다. docs/publication.md에 유형별 권장 공개 범위와 로컬 보존이 필요한 자료를 정리했다. 원문·평가 파일 내용과 원격은 확인하지 않았으며 추적 상태와 이력 변경은 없었다. 경로 집계와 git diff --check를 확인했다. 문서 작업이므로 pytest 및 성능 측정은 생략했다.

### 추적 범위 변경 전 확인

70개 추적 자료 모두 로컬에 있고 해당 경로의 작업 트리·인덱스에 변경이나 병합 충돌이 없음을 확인했다. 원자료 JSONL 2개를 추적에서 제외하는 선택은 평가 자료 65개를 유지한다. Git 추적 제외 범위에 대한 사용자 결정을 요청했다. 샌드박스에서는 모의 git rm도 인덱스 잠금 파일을 만들 권한이 없었다. 이번 확인에서 인덱스나 자료 내용은 변경하지 않았다.

### 원자료 JSONL 추적 제외

승인받은 data/raw/krv의 JSONL 두 파일에만 git rm --cached를 적용했다. 로컬 파일 존재, 정확한 .gitignore 규칙, 원자료 부속 파일 3개와 평가 파일 65개 추적 유지를 확인했다. 기존 문서의 스테이징 상태는 보존했다. GitHub 반영과 이력 조치는 수행하지 않았다. 자료 경로와 인덱스를 검사하고 diff --check를 실행했다. 검색·생성 코드 변경이 없어 pytest와 성능 측정은 생략했다.

### GitHub main 반영 확인

사용자 승인 후 기존 origin/main에 일반 푸시를 실행했다. 원격은 이미 최신이라고 응답했고, 작업 후 HEAD와 origin/main이 모두 7465958을 가리켰다. origin/main의 현재 트리에는 원자료 JSONL 두 파일이 없고 부속 파일 세 개가 남아 있다. 로컬 원자료 두 파일과 추적 중인 평가 파일 65개도 확인했다. 이력은 유지했다. 문서 및 Git 상태 확인 작업으로 pytest와 성능 측정은 생략했다.

### 공개 저장소 첫 실행 문서 정리

README에서 새 복제본의 데이터·모델 준비 절차로 연결했다. docs/environment.md에 정규화, 구절 수 검사, 청크·인덱스 생성, FastAPI 실행 순서를 추가했다. docs/licenses.md와 docs/publication.md의 현재 추적 상태를 원자료 제외 이후에 맞췄다. 로컬 링크 10개와 첫 실행 명령에서 참조하는 Python 모듈 5개를 확인했다. Windows Conda Python 3.12.15에서 기존 pytest 명령으로 325개 통과(30.83초). 새 환경 설치, 모델 다운로드, 데이터·인덱스 재생성 및 성능 재측정은 이번 문서 검증에 포함하지 않았다.

## 2026-12-18 12-1 서비스와 고정 조합 재진단

FastAPI main의 /v1/search 및 SSE는 runtime.search 캐시를 거쳐 service.retriever.search를 사용한다. JSON ask는 BibleRAG.ask 내부에서 직접 검색한다. 기본 Exact E5-small + 정규식 BM25 + RRF 50/10/5, format_context 그대로다. 8단계 그래프는 별도 선택 경로다. 6단계 benchmark_strategies의 routed_ce10은 장절 SQLite, 따옴표 인용 bigram BM25, 나머지 bigram Hybrid → CE10이다. 태그는 제외됐다.

Windows Conda Python 3.12.15 CPU. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 비식별 결과 data/evaluation/results/trace12_dev_20261218_101032_375266.json SHA256 C4772F21D23082F9E92576B3A40776FDD6E0C2F01D4E7360010D1793E2E177E9.
일회성 로컬 호출로 benchmark_bm25_tokenizers.load_benchmark_inputs(REFERENCE)의 검증된 5절 행렬과 benchmark_strategies의 baseline, routed_ce10 구성을 재사용했다. CE는 로컬 mMARCO mMiniLMv2 L12 H384 v1 배치 8. dev answerable 28개에 evaluate_retriever_comparison.benchmark 워밍업 1회, 독립 검색 3회. 반복 순서 변화 0건, 기존 기준 순서 28/28 일치. 별도 진단 검색의 Top5도 각 경로와 일치. 동일 결과로 ContextBuilder Parent E5 2048 대리 토큰 1회 평가, 원 청크 누락 0건. HTTP·Chroma 실서비스와 생성은 미실행. 과거 6단계 대비 두 경로 모두 품질 지표 동일.

|경로|Hit@5|MRR|Range|Verse|Full@5|검색 평균/P50/P95 ms|Parent Verse 및 Full|구성 평균/P50/P95 ms|
|---|---|---|---|---|---|---|---|---|
|기본|22/28|.6107|.7679|.6416|13/28|34.94/34.07/45.12|.7474, 19/28|9.59/9.03/13.37|
|고정|25/28|.8464|.8929|.7601|16/28|265.19/286.08/356.47|.8426, 22/28|9.57/9.54/17.01|

기본의 Parent는 비교용이다. 별도 probe01 입력은 선한 사마리아인의 비유(따옴표 없음), 눅 10:25–37, 1회 추적만 하고 집계에서 제외했다. D/B는 각각 50개, R은 이 두 목록의 전체 RRF 합집합, CE는 상위 10개 재정렬 후 첫 관련 순위다. –는 해당 목록 내 미적중이다. P는 고정 조합 Parent의 Verse Recall이다.

|ID|D|기본 B/R|bigram B/R/CE|P|
|---|---|---|---|---|
|probe01|–|–/–|9/22/–|0|
|q008|41|–/45|–/78/–|0|
|q017|–|–/–|1/5/1|1|
|q018|3|–/12|–/10/5|.0833|
|q019|–|–/–|14/31/–|0|
|q021|9|–/18|10/2/2|1|
|q027|–|–/–|–/–/–|0|

probe01에서 bigram의 유일한 목표 청크는 krv:LUK:10:31-35다. Parent 짝은 36–40으로 25–30을 복원할 수 없다. 고정 조합의 Parent 후 부분 확보는 q007, q018, q023이다. 전체 단계별 ID와 지표는 결과의 paths → regex/bigram → trace에 저장했다. T는 최종 Top5, P는 비교용 확장이다. 라우터가 우회한 경우 D/B/R은 비교용이다.
다음 제안은 기존 태그 규칙을 검토해 평가 정답과 독립된 사건·개념 범위 스키마를 설계하는 것이다. 12-2 구현 및 서비스 변경은 보류한다.

## 2026-12-18 12-2 사건·개념 메타데이터 스키마

app/rag/domain_metadata.py, docs/domain_metadata.md, tests/test_domain_metadata.py 추가. 기존 Pydantic과 sqlite3를 사용한다. 역본 독립 event_id와 장별 복수 범위를 저장하고 검증 시 KRV를 지정한다. 기존 개념 규칙 15개와 사건 단서 5개는 필드별 검토용 태그로 재사용한다. SQLite mode=ro에서 범위별 절 수와 고유 절 수를 대조한다. 동일 항목 내 중첩과 ID 중복은 오류로 처리하고 항목 간 동일 범위와 이름 충돌은 검토 목록에 남긴다. reviewed만 별도 반환한다.

Windows Conda bible-rag Python 3.12.15. 신규 합성 테스트 25개와 기존 태그 5개 통과. 오프라인 환경에서 python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 350개 통과(30.56초). 실제 KRV DB 및 메타데이터 의미·권리 검토는 미실행. 검색 기본값·평가셋·인덱스 변경 없음. 검색 성능 미측정. 다음 12-3에서 항목 수록 기준 및 본문 대조 필요.

## 2026-12-18 12-3 KRV 메타데이터 초안과 로컬 대조

data/domain/krv_v1.jsonl 78건(사건 26, 비유 12, 개념 40), docs/domain_catalog_v1.md 수록 기준·목록, scripts/check_domain_catalog.py 및 tests/test_domain_catalog.py 추가. 각 권 최소 1건의 첫 표본이다. 기존 태그 추천이 있는 항목 48건. 외부 자료 및 평가 정답 파일을 생성 입력으로 사용하지 않았다. 작업 파일 SHA256 369432368821d27027818096155ef69dec4feffd44d4f7eb016b04d453ec7eb4.

Windows Conda bible-rag Python 3.12.15. python -B -m scripts.check_domain_catalog 1회. 로컬 SQLite 읽기 전용으로 66권 86개 범위 검사 통과. 누락 권·동일 이름 충돌·완전 동일 범위 공유 0건. 두 글자 단서 불일치 범위 수는 제목 11, 별칭 14, 요약 0으로 필드 간 중복 가능. 본문 의미와 경계 검증을 대신하지 않는다. 전부 draft, reviewed 0건. 로컬 사람 검토와 이용 조건 확인 전 12-3 완료 처리 보류.

python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 355개 통과(31.09초). 서비스·인덱스·평가셋 변경 없음. 검색 품질 미측정.

## 2026-12-18 12-3 로컬 검토 도구

python -B -m scripts.domain_review 실행. scripts/domain_review.py와 scripts/domain_review_ui.py에 KRV 읽기 전용 범위 조회, 같은 장 앞뒤 한 절 표시, 수정·재검토·승인·반려, 초안 이동, 버전별 이력 복원과 승인 항목 JSONL 내보내기를 구현했다. 원본 초안 해시별 별도 SQLite와 승인본은 .gitignore의 data/domain/reviews/에 둔다. 원본 초안과 서비스는 자동 변경하지 않는다. docs/domain_catalog_v1.md에 절차 기록.

Windows Conda bible-rag Python 3.12.15. tests/test_domain_review.py 신규 8개 통과. 합성 SQLite와 숨긴 Tk 창에서 수정·승인·반려 동작 검증. 원본 78건 편집 양식 왕복 78/78 일치. python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 363개 통과(33.14초). 실제 KRV를 표시하는 대화형 검토와 의미·권리 판정은 미실행. 승인 0건 유지. 검색 성능 미측정. 원본 바이트 변경 시 검토 이력 자동 이전 없음.

## 2026-12-18 12-3 본문 승인 차단 수정

scripts/domain_review.py와 scripts/domain_review_ui.py에서 이용 조건을 읽기 전용으로 유지하고 본문 승인과 공개 조건 확인을 분리했다. 기존 초안과 이력 형식 유지. 내보낸 reviewed는 본문 검토 결과이며 공개 허가는 별도 확인한다. docs/domain_catalog_v1.md와 docs/domain_metadata.md에 반영.
tests/test_domain_review.py 8개 통과. 합성 Tk 창에서 공개 조건 미확인 그대로 승인하고 이력 및 내보내기에서 값 보존을 확인했다. Windows Conda Python 3.12.15 전체 363개 통과(31.54초). 새 검토 창 실행 및 응답 확인. 실제 항목 자동 승인 없음. 검색 변경 없음.

## 2026-12-18 12-3 승인 후 자동 이동

scripts/domain_review_ui.py에서 본문 승인 저장 성공 시 다음 초안으로 순환 이동한다. 초안이 없으면 완료 안내 후 현재 항목 유지. 반려·수정 저장 동작 유지. docs/domain_catalog_v1.md 갱신. Python 3.12.15 tests/test_domain_review.py 8개 통과(1.35초). 합성 Tk 창으로 순방향·처음으로 순환·완료 안내 확인. 새 창 응답 확인. 전체 회귀와 검색 평가는 이번 변경에서 미실행.

## 2026-12-18 12-3 초안 78건 한정 상용 LLM 예비 검토

사용자가 허용한 초기 78건에 한해 현재 Codex 대화에서 메타데이터·장절 검토 1회. docs/domain_review_v1_78.md에 해시, 판정 기준과 항목별 제안 기록. 수정 권고 3, 확인 권고 14, 잠정 적합 61. 원문 및 검색 문맥 외부 전송 없음. 초안 작성 대화와 동일하여 독립 검증이 아니며 원문 의미와 경계는 사람이 확인한다. 별도 외부 API 호출·자동 승인·정책 변경 없음.
Python 3.12.15 scripts.check_domain_catalog 재실행으로 66권 86범위 확인. 보고서 ID·제목·범위 원본 대조 78/78 일치 및 중복 0. 이번 변경은 문서만 해당하며 pytest 및 검색 성능 평가는 미실행.

## 2026-12-21 12-3 AI 예비 검토 의견 연결

scripts/domain_review_notes.py와 scripts/domain_review_ui.py에서 기존 78건 보고서를 원본과 보고서 해시 확인 후 로컬로 표시한다. 원본 판정 순으로 목록과 초안 이동 순서를 맞췄다. 원본 수정 권고 3건만 편집란에 제안을 불러올 수 있다. 저장·승인은 분리하며 기존 이력과 원본·서비스·검색은 변경하지 않았다. 외부 호출 없음. docs/domain_catalog_v1.md에 사용법 기록.
Windows Conda bible-rag Python 3.12.15. tests/test_domain_review.py에 보고서 검증 및 합성 GUI 미리보기 테스트 추가. python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 365개 통과(36.43초). 실제 로컬 창 실행과 응답 확인. 사람 검토와 검색 성능 평가는 별도다.

## 2026-12-21 12-3 우선 검토 집계 및 12-4 사건 검색 예비 실험

승인본 reviewed_20261221_155135_114477.jsonl SHA256 948e7b7718e5c27a58f8071e435458b338073e440b2b6fc89f2627787927a213. 현재 이력과 21/21 동일, 본문 표시 해시 21/21 일치. AI 수정 권고 3건 중 수정 승인 2, 그대로 승인 1. 확인 권고 14건 중 수정 승인 2, 그대로 승인 11, 반려 1(love_song). 변경 필드는 요약 4건. AI 권고와 최종 승인은 다른 판단이라 일치율 미산출. 사용자 설명에 따라 잠정 적합 61건 전체 제외(초안 56, 기존 승인 기록 creation, sea, commands, atonement, serpent 5건). 원본과 이력 보존. 기존 내보내기 파일 자체를 16건 승인 목록으로 사용하지 않는다.

app/rag/event_retriever.py, scripts/benchmark_events.py, tests/test_event_retriever.py 추가. python -B -m scripts.benchmark_events 실행. 로컬 승인본과 현재 이력, 본문 해시, 원본 및 보고서가 필요하다. 승인본 변경 시 재현을 중단한다. 후보 16개(사건 7, 개념 6, 비유 3), 19개 범위. 제목·별칭·주제·요약으로 메모리에서만 검색. 반환값은 ID와 좌표다. route는 정규화된 전체 이름이 유일할 때만 사용하며 나머지는 호출자가 전달한 폴백으로 보낸다. 서비스 미연결.

Windows CPU Python 3.12.15, E5-small, 한글 bigram BM25, Top5. 1차 events_20261221_155539_072195.json 이후 수기 서술형 16건을 추가해 전부 재검색. 최종 data/domain/reviews/events_20261221_155645_599375.json. 방식별 워밍업 1회, 76개 입력 3회, 순위 변동 0. 초기화 제외. 결과는 동일 목록을 참고한 탐색용 사건 ID 평가다. v3 dev/test 미사용. 본문 검색·문맥 생성이 없어 Range/Verse Recall과 Full Coverage 미산출.

|방식|제목/별칭/제목 포함 문장 Top1 (각 16)|서술형 Top1/Hit@5/MRR@5|평균/P50/P95 ms|
|---|---|---|---|
|이름 일치|16/16/0|0/0/0|0.001/0.001/0.001|
|BM25|16/16/16|13/16/.90625|.091/.075/.189|
|Dense|16/16/16|14/16/.91875|8.317/8.077/10.755|

서술형 naaman 양쪽 2위, faith BM25 2위 Dense 5위, prayer BM25 2위. 모호한 6건에서 후보 반환 0/5/6, 복수 사건 2건 0/2/2, 무관 3건 0/0/3. 후보 반환은 최종 채택과 구별한다. 미수록 samaritan 질문은 이름 일치 보류, BM25 risen, Dense sheep 1위로 두 방식 모두 잘못 연결될 위험. 미검토 항목을 검색기에 넣지 않았다. 독립 검증과 오탐 방지 검토 후에만 통합을 검토한다.
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 368개 통과(33.44초). 기존 인덱스와 서비스, 평가셋 변경 없음.

## 2026-12-21 12-4C 미수록 사건 오탐과 선택적 라우팅

app/rag/event_retriever.py에 policy 옵션을 추가했다. 기본 name은 기존 고유 이름 일치다. phrasing은 질문 끝의 제한된 요청 표현만 제거해 다시 고유 이름을 찾는다. agreement는 추가로 단일 어절·복수 의도 단서 등을 제외하고 BM25와 Dense의 양수 단독 1위가 같을 때 선택한다. margin은 여기에 BM25 (1위-2위)/1위 ≥ 0.30, Dense 1위-2위 ≥ 0.03을 요구한다. 실험용 고정값이며 신뢰 확률이 아니다. 미선택 시 원 질문으로 폴백한다. 서비스 미연결, 기본값 유지.

python -B -m scripts.benchmark_event_routing 실행. 직전 승인본 SHA256 948e7b7718e5c27a58f8071e435458b338073e440b2b6fc89f2627787927a213, 동일 16건만 사용. Windows Conda Python 3.12.15 CPU E5-small 및 bigram BM25. 기존 76개 입력과 승인 사건을 하나씩 제외한 15개 목록 크기의 검색기 16개에서 해당 사건의 제목·별칭·제목 포함 문장·서술형을 다시 검색한 64건이다. 방식별 워밍업 1회, 140건 독립 검색 3회, 선택 변동 0건. 결과 data/domain/reviews/routing_20261221_160406_278161.json에 재현용 코드 해시와 ID 기록. 폴백은 빈 결과로 대체했고 지연은 초기화 및 Hybrid를 제외한 라우팅만 측정했다.

|방식|수록 정답 선택 /64|서술형 정답 /16|정답 제거 오탐 /64|전체 보류 /140|평균/P50/P95 ms|
|---|---|---|---|---|---|
|name|32|0|0|108|.0013/.0013/.0018|
|phrasing|48|0|0|92|.0028/.0022/.0039|
|agreement|56|8|11|73|2.329/.009/9.4252|
|margin|49|1|1|90|1.1673/.0068/8.0649|

수록 오선택은 모두 0건. 모호 6, 복수 2, 무관 3, 미수록 선한 사마리아인 1은 네 방식 모두 단일 사건 선택 보류. margin 오탐은 mutual을 제외한 별칭 입력에서 shema를 선택한 경우다. phrasing 개선 16건은 같은 정형 문구 반복이므로 일반화하지 않는다. 두 검색기 합의만으로 자동 연결하기 어렵다. 다음 비교 후보는 phrasing이며 독립 입력 검증과 정량 기준 합의 전 채택하지 않는다. v3 dev/test와 본문 검색·생성은 사용하지 않아 구절 단위 품질 변화는 미측정이다.

tests/test_event_retriever.py에 폴백·동점·점수 차이·비정상값·집계 테스트 추가. python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 전체 377개 통과(31.37초).

## 2026-12-21 12-5 dev 실행 전 합의

균형형. 기본 경로 대비 dev answerable 28문항 Hit@5 또는 Full Coverage@5 1건 이상 개선, 나머지 Hit·Full·MRR·Range·Verse 하락 없음. 기존 적중 문항과 직접 인용·참조 최초 관련 순위 보호, 미수록 오탐 0건, 반복 순위 일치, 검색 P95 증가 20% 이내. 서비스 변경은 별도 승인. Parent 2048은 추가 문맥 진단으로 분리한다.

### 12-5 재개 및 결과

app/rag/event_hybrid.py에서 승인된 범위를 기존 5절 청크로 연결하고 누락·겹침 검사와 ID 중복 제거를 수행한다. 고유 이름 또는 요청 표현 제거 후 고유 이름이 일치할 때만 사건 후보를 사용한다. route는 직접 매핑 순서, rrf와 weighted는 Dense·BM25·사건 세 목록의 가중치 1/1/1 및 1/1/1.5, expand는 검증된 다른 명칭으로 별도 Hybrid를 수행해 원 질문과 재융합한다. app/rag/fusion.py의 가중치는 선택 사항이다. 기본 서비스 설정과 인덱스 유지.

IDE 종료 당시 완료 파일이 없어 scripts/benchmark_event_hybrid.py로 재실행했다. 전략별 .parts 체크포인트를 보존한다. python -B -m scripts.benchmark_event_hybrid --split catalog 및 --split dev 각각 실행. Windows CPU Python 3.12.15, multilingual-e5-small Exact 50/10/5, 6단계 고정 경로는 라우터·bigram·mMARCO CE10. 기존 v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 승인본 SHA256 948e7b7718e5c27a58f8071e435458b338073e440b2b6fc89f2627787927a213. 잠정 적합 전부 제외, 16건 19범위 유지. 전략별 워밍업 1회와 독립 검색 3회, Parent는 첫 Top5에서 E5 2048 예산으로 1회 재평가. test 및 생성 미실행.

로컬 data/domain/reviews/event_hybrid_catalog_20261221_161743_444580.json. 승인 제목을 입력하고 같은 목록 범위로 검사한 연결 진단이다. Hit/Full은 기본 8/1, 고정 9/2, bigram 10/0, 직접 연결 16/16, RRF 16/6, 가중 16/15, 확장 8/0, bigram 가중 16/14, 고정 가중 14/3. 가중에서 flood 절 재현율 .625, 확장에서 faith 적중 손실. 일반화 지표로 해석하지 않는다.

로컬 data/domain/reviews/event_hybrid_dev_20261221_161955_392275.json. 9개 체크포인트와 전체 결과 대조 완료. 기본 Top5 과거 순서 28/28 재현, 전 전략 반복 순위 변동 0. 별도 140건 라우팅 검사에서 48건 정답 선택, 잘못된 선택 0건, 보류가 필요한 76건 모두 보류. 이는 실제 폴백 검색 정확도와 구분한다.

|dev 28|Hit|MRR|Range|Verse|Full|평균/P50/P95 ms|Parent Full|
|---|---|---|---|---|---|---|---|
|기본|22|.6107|.7679|.6416|13|36.53/35.95/44.63|19|
|6단계 고정|25|.8464|.8929|.7601|16|276.12/299.48/357.70|22|
|bigram|24|.6851|.8571|.7320|15|45.57/44.26/57.37|21|
|직접 연결|22|.6107|.7679|.6416|13|37.60/37.21/48.49|19|
|RRF|22|.6107|.7679|.6416|13|36.30/35.26/44.65|19|
|가중|22|.6107|.7679|.6416|13|36.01/35.26/45.46|19|
|별칭 확장|22|.6107|.7679|.6416|13|36.09/35.78/42.55|19|
|bigram 가중|24|.6851|.8571|.7320|15|45.17/43.88/57.23|21|
|고정 가중|25|.8464|.8929|.7601|16|270.21/290.88/362.00|22|

미채택. 사건 연결 0/28로 각 경로의 사건 추가 전후 Top5가 전부 같다. 사후 집계에서 제목·별칭 부분 일치도 공백 제거 전후 모두 0건, 승인 범위와 Gold의 교집합이 있는 문항은 이미 Full인 q016뿐이다. 이 교집합은 사후 진단에만 사용했다. 고정 조합은 P95 기준 53.56ms 초과, bigram은 P95 초과 및 q014 최초 관련 순위 1→4 하락. 기존 적중 손실 없음. 후속 수록 범위는 Gold에서 역으로 만들지 않는다.

tests/test_event_hybrid.py 신규 14개. 전체 pytest 재개 직후 391개 통과. 체크포인트 추가 후 두 실행은 390개 통과·1개 건너뜀, 마지막 실행에서 Tk 화면 초기화가 불가능했던 test_review_note_preview 확인. 해당 테스트 및 신규 14개 별도 실행 15개 통과. git diff --check 통과.

## 2026-12-21 12-5 후속 개발용 웹 비교

python -B -m scripts.compare_web 로컬 127.0.0.1:8012. app/api/main.py와 metrics.py, app/web/index.html·comparison.html 및 assets, app/rag/event_hybrid.py, scripts/compare_web.py 변경. 개발 서버 전용 POST /v1/compare는 기존 캐시 및 생성과 분리하고 기본 Hybrid와 사건 직접 연결·가중 RRF·동일 가중 RRF·별칭 확장을 비교한다. 시작 시 12-5 고정 검토 이력을 확인한다. 기본 실험 목록 16건, 요청별 명시적 선택으로 미검토 61건 포함 총 77건. 반려 1건 제외. 원본 상태 변경 없음. 비유 제목의 조사 생략을 비교 모드에서만 허용했다. 기존 dev 결과를 새 규칙에 적용하지 않는다.

Windows Conda Python 3.12.15. tests/test_compare_web.py 8개 추가. 전체 최초 실행에서 기존 스트리밍 시간 제한 테스트 1개 실패, API 런타임 및 비교 테스트 재실행 11개 통과. 전체 재실행 399개 통과(32.25초). 첫 실패 원인은 확정되지 않았다. scripts/check_browser.py에 앱 주입 지원, python -B -m scripts.check_compare_web 첫 Chrome 검사 대기 시간 초과 후 페이지 로딩 완료까지 기다리도록 수정하고 통과. 실제 로컬 API 네 방식 및 Chrome 옵션 해제→선택→해제와 구절 뷰어 확인. 직접 연결에서 눅 10:21–25, 26–30, 31–35, 36–40 확인. 기존 5절 청크이므로 목표 13절 외 7절 포함. Python 소켓 감사에서 외부 차단 0건. Ollama 생성 및 dev 재평가 미실행. 표준 서버 8000에는 비교 엔드포인트 미등록.

## 2026-12-21 8012 검색 방식 선택 및 검증된 실험 답변

사용자 요청에 따라 8012에서 승인 16건과 잠정 적합 61건을 같은 검색 규칙으로 처리한다. 전체 77건이 검색 비교와 실험 답변 기본값이며 승인 16건만 선택 가능하다. 반려 제외, 수동 이력 보존. scripts/compare_web.py의 POST /v1/experiment/ask는 선택한 검색기에서 얻은 KRV 청크만 기존 생성기와 검증기에 전달한다. 미검증 초안은 공개하지 않는다. app/web/comparison.html 및 assets, app/api/metrics.py, docs/domain_catalog_v1.md 갱신. 기존 검색 캐시와 8000 API는 유지했다.

Windows Conda Python 3.12.15 전체 pytest 404개 통과(32.36초). tests/test_compare_web.py에서 승인 목록 전환, 근거 오류, 빈 검색, 출처 누락, 요청 검증을 확인했다. python -B -m scripts.check_compare_web --generate 실행으로 Chrome과 로컬 Ollama에서 전체→승인→전체, 뷰어, 생성·검증·보류 표시를 확인했다. 8012 재시작 후 HTTP 200. 대표 질문을 띄어쓰기 두 형태로 검사해 눅 10:21–40 네 청크 반환, 목표 13절 포함, 생성 인용 검증 실패로 보류 확인. 검증 규칙은 유지했다. 77건 dev 성능 및 다른 질문의 답변 품질은 미측정이다.

## 2026-12-21 반려 항목 정정

scripts/domain_review.py --rejected 및 scripts/domain_review_ui.py의 반려 항목 이동 추가. 열기만 해서는 상태를 바꾸지 않는다. 직접 수정 저장 후 재승인한 항목을 scripts/compare_web.py에서 다음 서버 시작 시 읽는다. 초기 승인본을 유지하고 검토 이력 및 본문 해시를 검증한다. 고정 벤치마크는 변경하지 않았다. app/web/comparison.html과 scripts/check_compare_web.py의 초기 고정 건수 의존성 제거. docs/domain_catalog_v1.md 참고.
Python 3.12.15 전체 pytest 405개 통과(32.86초). tests/test_domain_review.py 합성 데이터로 반려→정정 초안→재승인 후 웹 목록 및 내보내기 확인. 실제 정정 창 실행 확인. 사용자의 수정과 승인, 8012 재시작 후 실데이터 검증은 미실행. 검색 품질 재측정 없음.

## 2026-12-21 8012 재승인 반영

love_song v4 승인 및 본문 해시 일치 확인. 8012 재시작 후 HTTP 200. 로컬 이력 reviewed 78건 중 초기 미평가로 분류된 기존 승인 5건은 추가 판정이 없어 전체 78건에만 포함하고 승인 전용은 73건 유지. 실제 /v1/compare에서 두 목록 모두 love_song은 krv:SNG:8:6-10, samaritan은 눅 10:21–40 네 청크로 직접 연결됨. scripts/check_compare_web.py에서 미검토 상태 고정 가정을 제거했다. python -B -m scripts.check_compare_web 로컬 Chrome 목록 전환 및 뷰어 통과. 이번 반영에서 답변 생성 및 전체 pytest는 재실행하지 않았다. 기존 승인본, 고정 실험 및 8000 기본 서비스 변경 없음.

## 2026-12-21 12-6 등록 사건 범위 복원

app/rag/event_context.py, scripts/compare_web.py 및 app/web 비교 화면 변경. 8012 실험용 UI는 복원 기본 선택, API는 event_context=true로 선택한다. Top5는 유지하고 일치 사건의 원본 청크가 하나 이상 검색된 경우 같은 장의 중복·인접 범위를 병합한다. 읽기 전용 SQLite에서 절을 복원하고 출처 ID로 원본 청크를 연결한다. 누락·중복·검색 근거 부재·E5 2048 대리 예산 초과 시 부분 답변을 생성하지 않는다. 미일치 질문은 기존 검색 유지. 별도 문단 경계 추론은 하지 않았다. 8000 서비스·인덱스·평가셋 변경 없음.

Windows Conda Python 3.12.15 CPU. python -B -m scripts.check_event_context 1회, data/domain/reviews/event_context_20261221_172651_739146.json. 등록 범위 SHA256 564690fd75a285676ff9afad2a2795d6bac977ecee3e72fe29c618e0b3eb9e4c. 총 78항목 86범위. 등록 범위에서 직접 매핑한 상위 5개로 전체 포함 70건, Parent 2048로 72건, 사건 복원으로 77건. 항목별 범위 밖 절 합계 180/393/0. goliath 58절 2318토큰으로 전체 보류. 등록 범위 자체를 기준으로 한 구성 검사이며 dev 검색 성능이나 의미적 정확도 평가가 아니다.

tests/test_event_context.py 및 tests/test_compare_web.py 포함 pytest 전체 412개 통과(35.12초). python -B -m scripts.check_compare_web --generate 실제 Chrome·로컬 Ollama 검사 통과. 선한 사마리아인 4개 청크에서 눅 10:25–37 13절 복원, 생성은 인용 검증 실패로 보류. 8012 재시작 및 HTTP 200 확인. /v1/compare에서 samaritan 397토큰, love_song 아가 8:6–7 112토큰 및 goliath 보류 확인. docs/domain_catalog_v1.md 참고.

## 2026-12-22 12-6 후속 로컬 생성 모델 비교

8012 비교 서버 기본 모델을 qwen3.5:9b로 변경. 8000과 BibleGenerator의 기본값, 기존 2개 모델 벤치마크, 검색·검증·데이터셋·인덱스는 유지. 모델 지정은 서버 시작 시에만 가능. scripts.benchmark_generators --model <태그> --event-probe로 각 모델 별도 실행. Windows 11, Python 3.12.15, GPU 사용, Ollama 0.40.25, 컨텍스트 4096, JSON, 온도 0, Qwen3 계열 reasoning=False. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. E5-small Exact + BM25 RRF 50/10/5, 각 실행에서 dev 30건 재검색 후 답변 가능 28건 Top5가 기준과 일치함을 검사. 모델별 1회, 3B는 추가 사전 실행도 동일 집계. test 미사용.

| 모델 / digest | 출처 통과 / 검증 거절 / 출처 없음 | 인용 청크 Gold 적중 / 완전 | 평균 / P50 / P95 초 | GPU 적재 GB | 별도 사건 응답 | 결과 파일 시각 |
|---|---|---|---|---|---|---|
| 2.5 3B 357c53fb659c | 9/16/3 | 7/5 | 1.98/1.76/3.62 | 2.16 | 보류 | 100230 |
| 2.5 7B 845dbda0ea48 | 12/12/4 | 11/6 | 4.00/3.36/9.08 | 4.75 | 보류 | 100050 |
| 3 8B 500a1f067a9f | 15/9/4 | 14/10 | 4.50/3.46/8.50 | 5.58 | 통과 | 095244 |
| 3.5 4B d8b0f5e9760c | 18/6/4 | 17/12 | 2.84/2.30/6.81 | 3.14 | 보류 | 095514 |
| 3.5 9B 56671c2ab938 | 20/1/7 | 20/12 | 3.39/3.21/6.70 | 5.60 | 통과 | 095756 |

모두 GPU 100% 적재, 답변 불가 2건 보류. 시간은 30건 생성·검증 기준으로 모델 사전 적재와 검색 제외. 9B는 적중 수 최대, 완전 포함 공동 최고. 단일 실행이며 의미 정확도나 검색 품질 개선을 뜻하지 않는다. 별도 선한 사마리아인 사례는 8012 사건 복원 경로이며 dev 수치에서 제외. 결과는 generators_dev_20261222_* 파일로 보존.

pytest 416개 통과(33.70초). scripts.check_compare_web --generate 첫 Chrome 검사에서 생성 단계 AssertionError 발생, 원인 미확정. 9B 적재 후 재검사 answered 출처 1건 통과. 실제 8012 /v1/experiment/ask에서도 복원 397토큰, answered 출처 1건 확인. 초기 적재 지연과 30초 제한의 영향은 추가 확인 필요.

## 2026-12-22 사건 메타데이터 없는 로컬 질의 확장 실험

python -B -m scripts.benchmark_query_expansion 기본 JSON, --structured(책 코드 목록과 JSON 스키마), --reference-only(코드와 스키마로 장절만 요청) 순서로 탐색. 출력 보고서 data/evaluation/results/query_expansion_20261222_105014_402098.json, 105218_167947, 105411_447624. 각 조건에서 워밍업 후 독립 재검색 및 추론 2회. Windows Python 3.12.15, GPU 사용, Ollama 0.40.25 qwen3.5:9b 56671c2ab938, think false, temperature 0, seed 42, 4096/256. 기존 v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8 dev 28+2. test 사용 없음. 사건 목록·원문·검색 결과·정답을 모델에 제공하지 않음. E5-small Exact + BM25 RRF 50/10/5. 결합은 원질문과 재작성 각각의 Top50에 RRF 10 적용. 장절 우선은 로컬 KRV 청크에서 범위 존재를 확인하고 해당 청크를 앞에 넣어 중복 제거. 장절 단독 조건에서는 원질문 검색 결과만 보완한다.

1회차 28건. Hit 및 Full은 Top5 건수, Hit50은 융합 후 상위 50건 중 적중 수. 시간은 원질문 검색부터 해당 단계까지의 평균/P50/P95 ms로 재작성 단독은 원질문 검색 제외. 각 조건의 두 실행에서 dev Top5 순위 동일.

| 경로 | Hit | MRR | Range | Verse | Full | Hit50 | ms |
|---|---:|---:|---:|---:|---:|---:|---|
| 기본(장절 단독과 짝지음) |22|.6107|.7679|.6416|13|25|34.61/34.50/40.95|
| JSON 재작성 |18|.5565|.6429|.5366|11|25|1315/1218/2152|
| JSON 결합 |22|.6935|.7679|.6932|15|26|1349/1253/2186|
| JSON 결합+장절 |22|.7440|.7679|.6932|15|26|1349/1253/2186|
| 구조화 재작성 |18|.5101|.6429|.5298|11|24|962/864/1447|
| 구조화 결합 |22|.6440|.7857|.6798|15|25|1001/908/1482|
| 구조화 결합+장절 |24|.7440|.8571|.7729|17|26|1001/908/1483|
| 장절 단독+기본 |27|.8512|.9464|.9238|24|27|954/954/1011|

별도 선한 사마리아인 사례는 기본 및 두 재작성 조건에서 Top50 누락. 장절 단독은 2회 모두 LUK 10:30–37 추정, 5절 청크로 26–40 확보, 목표 13절 중 12절 포함. 장절 단독 dev에서 28건 제안 중 22건 정답 중첩, 15건 전체 포함. q008/018/019/021/027 신규 적중, 기존 적중 유지. q011/012/015/016/028 최초 관련 순위 하락. 미수록 2건 모두 장절 제안 없음. 생성·보류 평가는 미실행. P95 증가 20% 기준 초과, 6개 장절 불일치로 서비스 미적용. 12-7 별도 유지.

tests/test_query_expansion.py 11개 추가. 전체 검사 중 시간 제한 테스트 1건 실패 후 해당 테스트 2건 단독 통과, 전체 재실행 427개 통과(32.70초). 실패 원인 미확정.

## 2026-12-22 8012 로컬 LLM 장절 추정 + Hybrid 웹 비교

app/rag/query_expansion.py 및 local_ollama.py로 벤치마크의 장절 추정과 루프백 호출 코드를 분리했다. scripts/compare_web.py에 reference 전략 추가. app/web/comparison.html과 assets/app.js에서 검색 비교와 실험 답변에만 적용한다. 장절 추정은 9B 고정, 실제 로컬 KRV 청크를 검증된 답변 경로에 전달한다. 사건 목록과 복원 설정은 무시한다. 미제안·잘못된 범위·추정 통신 실패 시 기본 순위 복귀. 8000 및 기본 Hybrid·인덱스·평가 데이터 변경 없음.

전체 pytest 431개 통과(38.50초). scripts.check_compare_web --generate 실제 Chrome과 Ollama 검사 통과. 8012 재시작 후 선한 사마리아인 요청으로 두 API 확인. 기본 Top5 목표 누락, 추정 10:30–37, 실험 순위 1~3위 LUK 10:26–40. 답변 answered, 출처 26–30 및 31–35. 목표 25절 누락 및 인용 범위 제한에 유의. 의미 정확성과 웹 지연 재평가는 수행하지 않았다. 직전 독립 실험의 최초 정답 순위 하락 및 지연 증가 위험 유지. 사용 방법은 docs/domain_catalog_v1.md 참고.

## 2026-12-22 8012 자동 검색

scripts/compare_web.py에서 기존 가중 RRF, 사건 복원과 장절 추정 경로를 재사용한다. app/web/comparison.html과 assets/app.js는 실험 방식 초기값 auto 및 실제 경로를 표시한다. 상단 기본 Hybrid와 8000, 기존 수동 모드는 유지했다. docs/domain_catalog_v1.md 참고. tests/test_compare_web.py와 scripts/check_compare_web.py 보강. pytest 434개 통과(38.33초), Chrome --generate 통과. 실제 8012 /v1/experiment/ask에서 선한 사마리아인 질문은 weighted, restored, answered, 출처 krv:LUK:10:25-37.

Windows Python 3.12.15, GPU 사용, Ollama qwen3.5:9b, 기존 v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. /v1/compare strategy=auto, include_drafts=true, event_context=true, Exact E5-small + BM25 RRF 50/10/5. dev 30문항 1회 실제 재검색. 답변 가능 28건 전부 reference 경로. Hit@5 27/28, MRR .8512, Range .9464, Verse .9238, Full 24/28. 기존 장절 단독 결합과 동일하고 기본 Hybrid 대비 Hit +5, Full +11. 비교 API 왕복 평균/P50/P95 1312/1347/1428ms. 답변 불가 2건은 hybrid로 복귀했으며 생성 미평가. 사건 매칭 문항이 없어 자동 분기의 추가 효과는 평가할 수 없다. 장절 오추정과 지연 위험 유지. 기존 12-7 별도.

## 2026-12-22 README 실행 환경 및 평가 결과 정리

README.md에 8000 Qwen2.5 3B와 8012 Qwen3.5 9B의 역할, 준비 자산, 자동 검색 사용법, 검색 평가와 생성 모델 5종 비교를 구분해 기록했다. docs/domain_catalog_v1.md의 버튼명, 목록 수와 미일치 처리를 갱신했다. README 내부 링크 7개와 실행 모듈 8개의 경로를 확인했다. 문서만 변경하여 기존 측정치를 인용했고 서비스 및 성능 테스트는 재실행하지 않았다.

## 2026-12-22 로컬 Ollama 모델 정리

요청에 따라 qwen2.5:3b, qwen2.5:7b, qwen3:8b, qwen3.5:4b 삭제. ollama list에서 qwen3.5:9b 56671c2ab938 6.6GB만 확인했다. 삭제 태그의 표시 용량 합계는 약 15.1GB이며 실제 디스크 차이는 측정하지 않았다. app/rag/model_config.py의 DEFAULT_MODEL을 8000·8012 기본 생성, 장절 추정, 서비스 측정과 생성 비교 CLI 기본 실행에서 공유한다. 기존 실험 재현용 모델 지정과 기록은 보존했다. 8-6 회귀 검사에는 3B를 명시적으로 주입하며 이전 비교·채점에는 해당 모델의 재설치가 필요하다.

pytest 434개 통과, 1개 건너뜀(37.47초). Tk 검토 및 생성 모델 테스트 파일 재실행 19개 통과. scripts.check_api 실제 로컬 9B로 q003 출처 1건, q025 보류 및 JSON·SSE 확인. 검색 및 인덱스 변경 없음. 성능 재측정과 과거 모델 비교 재실행은 생략했다.

## 2026-12-23 임베딩 4종 비교 완료

scripts/benchmark_e5.py 및 tests/test_benchmark_e5.py 확장. 12월 22일 small, base, bge-m3 결과를 재사용하고 23일 qwen3-embedding-06b를 완료했다. python -B -m scripts.benchmark_e5 뒤에 각 키를 하나씩 붙여 독립 프로세스에서 실행한다. 서비스 설정, Chroma, 원문 및 평가셋 변경 없음. 오프라인 로컬 검색만 사용. Windows, Python 3.12.15, torch 2.15.0 CPU, sentence-transformers 6.3.0, numpy 2.5.4, rank-bm25 0.2.2. v3 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 5절 청크 6703건 SHA256 cdbe2c03c28c5459345921066b90721101c503efbd600efe0a9435e38ca8ce94. dev answerable 28문항, test 제외. 정규화 float32 행렬, Exact squared L2, BM25, RRF 50/10/5. 모델별 완성 행렬 1개, 검색기별 워밍업 1회 + 독립 검색 3회. 반복 Top5 및 깊이별 재평가 대조 불일치 0건. 사건 메타데이터, 생성 모델, 장절 추정은 사용하지 않았다.

E5 기존 query/passage 형식과 로컬 버전 유지. BAAI/bge-m3 5617a9f61b028005a4858fdac845db406aefb181은 접두어 없이 Dense만 사용. Qwen/Qwen3-Embedding-0.6B 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3은 질의에만 영문 지시문, 왼쪽 패딩 및 마지막 토큰 풀링. BF16 정규화 오차로 검증이 실패하여 FP32 연산으로 변경했다. 전날 중단 시 완성 행렬이 없어 100개 단위 체크포인트를 추가하고 처음부터 재측정했다. 이번 Qwen 실행은 캐시 재사용 0건. 이후 같은 체크포인트를 쓰면 인덱싱 시간 직접 비교 불가. 모델이나 문서 인코딩 설정 변경 시 캐시 키도 변경해야 한다.

| 모델 / 검색기 | Hit@5 | MRR | Range | Verse | Full@5 | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| small Dense |20|.5446|.6964|.5796|12|27.00/26.02/32.57|
| base Dense |18|.5357|.6250|.5597|11|53.14/52.37/61.50|
| BGE Dense |20|.5833|.6964|.5967|12|97.71/96.75/109.11|
| Qwen Dense |15|.3625|.5357|.4333|8|144.37/143.94/156.23|
| small Hybrid |22|.6107|.7679|.6416|13|40.10/39.39/51.09|
| base Hybrid |21|.6065|.7321|.6255|14|65.76/64.71/76.28|
| BGE Hybrid |22|.6649|.7679|.7111|16|109.72/108.78/121.62|
| Qwen Hybrid |17|.4851|.6071|.4642|9|153.51/152.11/169.46|

각 검색기 50개 후보 합집합 Hit는 small/base/BGE/Qwen 순으로 25/23/26/25건. BGE는 small 대비 q021 적중 추가, q013 손실. Full은 q003/006/021/022 추가, q013 손실. 직접 인용·참조 등 기존 적중 보호 및 지연을 고려해 기본 small 유지. Qwen은 q021 추가, q006/009/010/013/014/030 손실. 별도 ‘선한 사마리아인 비유를 알려 주세요’ 질문은 LUK 10:25–37 중첩 청크가 Qwen에서만 Dense 13위, Hybrid 28위. 나머지 모델은 각 경로 상위 50건에 없음. 단일 문구, 소규모 dev, 한 가지 Qwen 지시문 및 날짜가 다른 CPU 측정이므로 일반화에 주의한다.

| data/evaluation/results 파일 | 색인 초 | 최대 작업 집합 MiB |
|---|---:|---:|
| e5_small_dev_20261222_152038_693978.json |174.85|1737|
| e5_base_dev_20261222_152416_360680.json |566.31|2513|
| e5_bge-m3_dev_20261222_154009_168308.json |1932.18|2763|
| e5_qwen3-embedding-06b_dev_20261223_092231_421404.json |4249.70|4010|

pytest 전체 438개 통과, 1개 건너뜀(32.58초). 검토 UI 및 벤치마크 테스트 재실행 20개 통과, Tk 화면 미지원 1개 건너뜀. 임베딩 테스트 10개 전부 통과.

## 2026-12-23 임베딩 자산 정리

프로젝트 models 아래 E5-base와 Qwen3-Embedding-0.6B 전용 폴더, 해당 실험 행렬 3개와 Qwen 체크포인트 폴더를 삭제하고 6개 경로가 모두 제거됐음을 확인했다. 대상 파일 크기의 합은 약 2.44GB이다. 기존 평가 결과와 재현 코드는 보존했으며 두 실험을 다시 실행하려면 해당 모델을 별도로 준비해야 한다.

E5-small은 기본 검색, BGE-M3는 독립 비교 실험으로 유지한다. 두 모델의 순위 결합은 적용하지 않았다. 오프라인 합성 질의에서 384차원 및 1024차원 벡터와 단위 노름을 확인했다. Ollama qwen3.5:9b와 mMARCO 재정렬 모델, 서비스 인덱스를 유지했다. 실행 코드 변경과 성능 재측정은 없었다.

## 2026-12-23 E5-small과 BGE-M3 병행 결정

사용자와 두 모델을 유지하고 병행하기로 결정했다. E5-small은 빠른 기본 검색과 재현 가능한 기준선을 담당한다. BGE-M3는 여러 절에 걸친 문맥 확보와 의미 검색 순위 개선을 위해 별도 검색기로 유지한다. 앞선 비교에서 BGE-M3는 E5-small보다 Full@5가 3건 높고 q021을 새로 찾았으나 기존 q013을 놓쳤다. 특정 모델로 일괄 교체하면 이 차이를 잃는다. 비유·상징 표현에서의 우위는 아직 입증되지 않았다.

### 병행 검색의 첫 검증

python -B -m scripts.benchmark_dual_hybrid 실행. E5-small(384차원)과 BGE-M3(1024차원)의 기존 독립 행렬을 읽기 전용으로 재사용했다. 차원이 다른 벡터는 각각 Exact L2 검색하고 청크 ID로 순위를 결합했다. 의미 검색과 어휘 검색의 총 가중치를 같게 유지하도록 첫 실험에서 E5-small, BGE-M3, BM25 순으로 0.5, 0.5, 1을 선택했다. 각 50개 후보, RRF 상수 10, 중복 제거 후 Top5. 단독 조건도 각각 BM25 포함. CPU 순차 실행, 사건 목록·장절 추정·생성 미사용. 8000과 8012의 기본 검색 및 서비스 인덱스 변경 없음.

Windows 11, Python 3.12.15. v3 dev 답변 가능 28문항 SHA256 5d4deb4f828e3877de13027eb0688eaea87204f6687ce891351be0460a953ec8. 기존 6703청크 SHA256 cdbe2c03c28c5459345921066b90721101c503efbd600efe0a9435e38ca8ce94. test 미사용. 경로별 워밍업 1회 및 독립 검색 3회. 단독 두 경로는 기존 보고서와 Top5 순위 일치, 세 경로 모두 반복 간 순위 변화 0건. data/evaluation/results/dual_hybrid_dev_20261223_111429_069843.json에 집계와 ID·순위 보존.

| 임베딩 + BM25 | Hit@5 | MRR | Range | Verse | Full@5 | 평균/P50/P95 ms |
|---|---:|---:|---:|---:|---:|---|
| E5-small |22|.6107|.7679|.6416|13|31.45/30.35/40.42|
| BGE-M3 |22|.6649|.7679|.7111|16|106.19/104.73/120.16|
| 두 모델 결합 |22|.6280|.7679|.6595|14|133.53/132.66/149.23|

결합은 E5-small 대비 q021 적중 추가, q013 손실. 전체 범위 확보는 q003·q021 개선, q013 악화. 최초 정답 순위는 q002·q013·q014 하락. 별도 선한 사마리아인 질문은 세 경로 모두 상위 50건에 목표 구절 없음. 기존 적중 보호와 P95 증가 20% 조건을 충족하지 못해 이 가중치의 결합은 오프라인 실험에만 적용한다. 향후 비유·상징 질문과 자동 검색 결합 효과는 별도 검증한다.

tests/test_dual_hybrid.py 및 tests/test_benchmark_e5.py 12개 통과. 중복 청크 처리, 후보 수, 가중치, 빈 검색을 확인했다.

## 2026-12-23 12-7 dev 비교 및 제거 실험 완료

[실험 설계, 유형별·문항별 비교, 생성·보류율, 리소스, 해시와 결과 파일](docs/ablation_12_7.md). scripts/benchmark_ablation.py에서 기존 E5-small, Hybrid, bigram, 라우터, CE10, 사건 매핑과 로컬 9B 경로를 재사용했다. scripts/benchmark_events.py의 16건 고정 검사를 유지하며 명칭·음성 대조군 생성기를 분리했다. scripts/check_ablation_controls.py로 현행 78건의 사건 매핑을 별도 검증했다. 서비스, 인덱스, 평가 정답, test split 변경 없음.

dev 검색 3회 반복 순위 일치. 기본 Hit 22/28, Full 13/28. 6단계 고정 25/16, 자동 27/24. 자동 + Parent 문맥 Full 25/28, 인용 Full 18/28, 보류 4/28. 미수록 명칭 제거 대조 0/236 오연결. 자동은 보호 대상 q011·q012 최초 순위 하락, P95 1034.98ms로 기본 42.41ms 대비 20% 허용 한도 초과. 기준을 만족한 개선안이 없어 기본 검색을 유지한다. 자동의 dev 사건 연결은 0건이며 실제 사건 일반화와 독립 holdout은 12-8로 남긴다.

tests/test_ablation.py 7개 통과. 최초 전체 실행 1개 실패(요약 출력에서 실패 항목 미확인), 전체 재실행 448개 통과 35.69초. 최초 실패 원인은 미확정이다.

## 2026-12-23 12-8 독립 평가 준비

[로컬 검토와 고정 절차](docs/holdout_v1.md). scripts/holdout_review.py, scripts/holdout_review_ui.py, scripts/evaluate_holdout.py 추가. scripts/benchmark_ablation.py에서 요청한 문맥 방식만 평가할 수 있게 확장했다. 기존 기본 동작은 유지한다. .gitignore에 로컬 초안·승인·평가본 경로 추가. 신규 30문항은 로컬 data/evaluation/holdout_v1/draft.psv에 보존하고 Git에서 제외한다. 초안 SHA256 f6428564b99ef8941222fd598013533df8664fee08abcb4a3882e53d59aa989e.

기존 정답 절과 겹친 h016·h018을 평가 전 교체했다. 별칭·서술·혼동·복합·답변 불가 각 6개, 총 30건에서 자동 검사 오류 0건. 구조와 범위 검증만 수행했으며 의미 정확성은 사람 검토가 필요하다. 기존 v3 test는 중복 검사 외에 사용하지 않았다. 실제 holdout 검색·생성·점수 측정, 서비스·인덱스 변경 없음. 12-7의 기준 미충족 상태를 유지하고 고정 후 진단 전용으로 평가한다.

pytest 455개 통과, 1개 건너뜀(37.27초). 합성 검토 데이터로 승인·수정·반려·고정·변경 감지·재실행 거부를 점검했다. 실제 로컬 검토 창 실행을 확인했다. 검토 후 30개 승인과 고정, 일회성 평가 및 해석이 남았다.
## 2026-12-23 12-9 서비스 통합 전 회귀 점검

12-8 승인 0/30건, 미고정 상태에서 평가 문항을 사용하지 않는 기존 테스트만 실행했다. FastAPI 요청과 SSE 검증 전 응답 차단, 캐시 격리 및 만료, 실험 검색 폴백, 그래프 재시도 등 102개 통과(4.83초). 12-7의 채택 조건 미충족으로 기본값을 유지했다. 실제 Chrome → FastAPI → Ollama, 뷰어와 출처 링크 동작, 검색 품질과 지연은 이번 점검으로 확인할 수 없다.

```powershell
python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests/test_api.py tests/test_api_runtime.py tests/test_api_streaming.py tests/test_compare_web.py tests/test_rag_graph.py tests/test_graph_retries.py --tb=no
```

## 2026-12-24 12-8 독립 평가 완료

30건 사용자 승인 후 고정, 일회성 실행 완료(complete=true). [설정·해시·유형별 결과](docs/holdout_v1.md). 24건에서 기본 Hybrid 대비 자동 검색 Hit@5 11→20, Full@5 4→12, 인용 청크 정답 중첩 9→15. 양쪽 모두 답변 불가 6건 전부 보류. 자동 h021 인용 불일치로 보류. 검색 P95 54.40→1058.12ms로 제한 초과. 12-7 보호 순위 하락도 미해결. 재튜닝·기본값 변경 없음.

고정 전 tests/test_holdout_review.py 8개 통과. 다음 12-9에서는 기존 서비스와 실험 경로를 분리해 실제 브라우저 동작을 확인한다.

## 2026-12-24 12-9 실제 웹 회귀 검증 완료

기존 기본 Hybrid와 실험 자동 검색을 유지했다. 12-7 및 12-8 채택 기준 미충족으로 기본값 변경은 제외했다. Windows Python 3.12.15 로컬 Qwen3.5 9B, 각 명령 1회. 상시 서버 대신 동일 앱의 임시 루프백 포트를 사용했다.

- python -B -m scripts.check_api 통과. 검색·JSON·SSE q003 응답 출처 1, q025 보류 출처 0, 각각 검색 5건. 캐시 적중/미적중 2/2.
- python -B -m scripts.check_browser 통과. 실제 Chrome 검색 5건, 답변 링크 1건 및 구절 뷰어, 보류 링크 0건.
- python -B -m scripts.check_compare_web --generate 통과. 선한 사마리아인 사건 가중 RRF, LUK 10:25–37 복원 및 13절 뷰어, 답변 출처 1건, 장절 추정 경로 확인. 이 사례는 사건 경로의 동작 확인이며 개별 인용이 전체 범위를 포함한다는 뜻은 아니다.
- 세 실행의 Python 소켓 감사 차단 건수 0. OS 전체 트래픽은 측정하지 않았다. 위 12-9 사전 점검 명령 재실행 102개 통과(7.27초). 검증 전 SSE 응답 차단, 캐시 만료·분리, LangGraph 선택 경로는 모의 테스트로 확인했다.

## 2026-12-24 12-10 반복 생성 및 최종 자동 회귀

[검증 방법과 문항별 한계](docs/experiments.md). scripts/check_generation_v12.py와 합성 테스트를 추가했다. 기존 생성·검증·채점 도구를 재사용해 현재 9B의 두 경로에서 3문항씩 2회 생성, 동일 생성물 2회 자체 채점. 로컬 실행 20261224-110000-737370에서 양쪽 인용 검증 각각 6/6, 인용 청크 전체 범위 확보 각각 2/6. q024·q010·q003 과거 이슈의 해결을 단정하지 않는다. 사람 판정은 별도 집계한다.

python -B -m pytest -v --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=no 실행 결과 457개 통과(49.08초). 기본 서비스, 모델, 인덱스, 기존 평가셋 변경 없음.

## 2026-12-24 12-10 사람 검토 완료

실행 20261224-110000-737370이 정상 종료됐다. 판정 12건에 누락·중복·허용 범위 오류가 없고 모두 검증 통과 답변에 연결됐다. 두 경로 각 6건의 세 항목이 모두 긍정이었다. [판정 결과와 해석](docs/experiments.md). 기존 457개 테스트 이후 문서만 변경했고 생성 및 독립 평가는 재실행하지 않았다.

12-10은 완료했다. 12-3은 전체 78건 중 승인 전용 목록에 없는 5건과 공개 조건 확인이 남았다. 12-4는 채택 기준이 합의됐으나 사건 매칭이 실제 발생하는 별도의 독립 표본에서 효과를 확인해야 한다. 기존 독립 평가본은 재사용하지 않는다. 서비스 기본값 유지.

## 2026-12-24 12-3 초기 승인 재확인 완료

고정본의 초기 잠정 승인 5건에 재검토 전용 창을 추가했다. 사용자 검토 후 Review 재로딩 및 validate_catalog로 승인 78건, 본문 해시 일치 78건, 재검토 잔여 0건을 확인했다. 기존 이력·고정본은 그대로 유지한다. 78건의 기존 공개 조건 필드는 변경하지 않고 [공식 공지 확인 범위](docs/licenses.md)를 별도로 기록했다. 외부 조회는 사용자 승인 범위의 두 공지에 한정했다. tests/test_domain_review.py 및 tests/test_compare_web.py 34개 통과. 서비스 재시작과 공개 배포는 수행하지 않았다.

## 2026-12-24 12-4 사건 검색 추가 비교 및 12단계 마감

[실험 구성·수치·한계](docs/experiments.md). 재확인 후 비교 앱 승인 전용 78건으로 새 진단 32건을 실행했다. 사건명 연결 12/20, 대조군 오연결 0/12. 가중 RRF Hit 7→14, Full 6→11. 기존 12-8 결과와 합산하지 않았다. 자동 검색이나 가중 RRF를 기본값으로 채택하지 않았다. git에 로컬 본문과 검토 이력은 포함하지 않는다.

전체 pytest 458개 통과, Tk 표시 문제로 1개 건너뜀(49.24초). 데스크톱 검토 테스트 묶음은 첫 실행에서 설정 오류 후 임시 경로 분리 시 19개 통과, 같은 1개 건너뜀. python -B -m pytest -q -rs --disable-plugin-autoload -p no:cacheprovider tests/test_domain_review.py::test_review_note_preview --tb=line 개별 실행 1개 통과.

## 2026-12-24 실행 사양 및 의존성 대조

README와 환경·라이선스 문서에 모델 역할, 로컬 자산, 평가 표본별 결과를 반영했다. requirements.txt를 용도별로 정리했고 기존 138개 이름·버전은 동일하다. scripts.check_environment에서 누락·변경·추가 0건, pip check 통과. 현재 환경에서 pip install --no-index --no-cache-dir --dry-run -r requirements.txt 성공. tests/test_check_environment.py 5개 통과, README·환경·라이선스 내부 파일 링크 18개와 README 실행 모듈 8개 경로 확인. 신규 설치나 전체 회귀 재실행은 하지 않았다. 서비스와 인덱스 변경 없음.
