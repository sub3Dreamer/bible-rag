# Bible RAG

한국어 개역한글(KRV) 성경을 검색하고, 검색된 구절을 근거로 답하는 로컬 RAG 포트폴리오입니다. 구절 검색과 질의응답을 한 화면에서 제공하며, 모델이 제출한 인용을 확인할 수 없으면 답변을 보류합니다.

## 실행하기

Windows Native와 Conda Python 3.12.15를 기준으로 검증했습니다. 저장소 루트에서 환경을 구성합니다.

```powershell
conda create -n bible-rag python=3.12.15
conda activate bible-rag
python -m pip install -r requirements.txt
python -B -m scripts.check_environment
```

새로 복제한 저장소에서 웹 데모를 실행하려면 개역한글 원자료와 모델을 로컬에 준비하고, 같은 원자료에서 BM25 청크와 Chroma 인덱스를 생성해야 합니다. 현재 GitHub 브랜치에는 원자료 JSONL과 인덱스가 포함되지 않습니다. 이미 준비된 자산이 있다면 그대로 사용할 수 있습니다. [첫 실행 준비 절차](docs/environment.md#새-복제본에서-첫-실행)

로컬 Ollama를 실행한 뒤 FastAPI를 시작합니다.

```powershell
python -B -m app.api.main
```

브라우저에서 [로컬 화면](http://127.0.0.1:8000/)을 열면 구절 검색 결과를 순위순으로 볼 수 있습니다. 질문하기는 검색·생성·검증 상태를 표시하며, 완료된 답변의 인용을 누르면 구절 범위와 본문이 열립니다. FastAPI 종료는 실행 터미널에서 Ctrl+C입니다.

## 기본 검색과 답변 생성

CPU의 multilingual-E5-small로 Exact Dense 검색을 수행하고, BM25 결과와 RRF로 결합합니다. 검색기별 후보는 50개, RRF 상수는 10, 기본 반환은 5개입니다. Qwen2.5 3B는 이 청크를 바탕으로 답변과 인용을 제안합니다. 서비스가 인용을 검사한 뒤 답변·검증된 출처 또는 보류 상태를 반환합니다. ANN 비교와 LangGraph의 라우팅·근거 판단·복구는 선택형 실험으로 구현되어 있습니다. [아키텍처와 API](docs/architecture.md)

## 검증 결과

Gold Standard v3 dev의 답변 가능 28문항에서 측정한 기본 검색 결과입니다.

| 지표 | Top 5 |
|---|---:|
| Hit | 78.57% (22/28) |
| MRR | 0.6107 |
| Range Recall | 76.79% |
| Verse Recall | 64.16% |
| Full Coverage | 46.43% (13/28) |

11-2 회귀 점검에서 전체 dev 30문항의 Top 5 순위가 기준과 일치했습니다. 답변 불가 2문항은 두 실행에서 모두 보류됐습니다. 같은 검색 결과에서도 인용 검증과 자동 채점 결과가 달라진 사례가 있어 생성 품질은 별도로 해석합니다. RTX 4060의 순차 ASGI 측정에서 모델 적재 후 dev 질의 P95는 3.50~4.75초였으며 검색 P95는 39.48~43.00ms였습니다. [실험 보고서](docs/experiments.md)

## 테스트

```powershell
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

실제 검색·JSON·SSE 점검과 Chrome 웹 점검에는 별도로 준비한 v3 평가 입력, 로컬 자산, Ollama가 필요합니다. 준비된 환경에서 `python -B -m scripts.check_api`와 `python -B -m scripts.check_browser`를 실행합니다. [환경과 실험 재현 조건](docs/environment.md)

## 데이터 출처와 이용 조건

**성경전서 개역한글판 (대한성서공회)** · 데이터 제공 [crizin/bible-db](https://github.com/crizin/bible-db). 기본 생성 모델 Qwen2.5 3B의 사용 범위는 연구·평가이며 상업적 사용에는 별도 라이선스 요청이 필요합니다. [라이선스 점검과 배포 전 확인 사항](docs/licenses.md)
