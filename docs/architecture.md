# Bible RAG 아키텍처

## 기본 서비스 경로

```mermaid
flowchart TD
    UI["브라우저"] --> API["FastAPI"]
    API --> Hybrid["HybridRetriever"]
    Hybrid --> Dense["CPU E5-small · Exact Dense"]
    Hybrid --> BM25["BM25"]
    Dense --> RRF["RRF · Top 5"]
    BM25 --> RRF
    RRF --> Search["구절 검색 응답"]
    RRF --> Ollama["Ollama · Qwen2.5 3B"]
    Ollama --> Verify["인용 검증"]
    Verify --> Answer["답변과 출처 또는 보류"]
```

### 데이터와 검색

- 인덱싱 단계에서 KRV 구절을 정규화하고 기본 5절 청크를 만든다. 청크 ID와 권·장·절 범위를 BM25 입력과 Chroma 컬렉션에서 공유한다.
- 서비스 초기화 시 Exact Dense는 Chroma 컬렉션에서 저장된 벡터와 메타데이터를 읽는다. 질의는 CPU의 multilingual-E5-small로 임베딩하고 메모리에서 벡터 거리를 계산한다. Chroma ANN은 비교 경로에서 사용한다.
- BM25는 청크 JSONL을 읽어 어휘 검색에 사용한다. 두 검색기의 최대 50개 후보를 청크 ID로 합치고 각 목록의 순위에 기반한 `1 / (10 + 순위)`를 합산한다. 기본값은 결합 순위 상위 5개다. [검색 설정](../app/rag/hybrid_retriever.py)

인덱스를 별도로 준비하는 절차는 `scripts.normalize_data` → `scripts.validate_data` → `scripts.build_chunks` → `scripts.build_local_vector_store` 순이다. 기존 환경에서는 준비된 자산으로 실행하며, 새로 구축할 때는 데이터 이용 조건과 대상 저장소를 먼저 확인한다. [실행 조건](environment.md)

### 생성과 근거 검증

기본 `BibleRAG`는 상위 청크를 번호가 매겨진 문맥으로 포맷해 로컬 Ollama에 전달한다. 생성기는 답변, 출처 번호, 인용문이 포함된 구조화 응답을 검사한다. 서비스는 출처 번호가 검색 범위에 있는지와 인용문이 공백 정규화 후 지정 청크에 포함되는지 확인한다. 선언한 출처를 모두 확인할 수 없으면 보류한다. 문자열 검증으로 확인할 수 있는 범위는 인용의 존재 여부이며, 답변 의미와 인용의 부합은 별도 품질 평가에서 본다. [서비스](../app/rag/service.py)

## FastAPI와 브라우저

| 경로 | 역할 |
|---|---|
| `GET /` 및 `/assets` | 동일 출처 HTML·CSS·JavaScript |
| `POST /v1/search` | 순위순 청크와 구절 메타데이터 |
| `POST /v1/ask` | 검증된 최종 JSON 응답 |
| `POST /v1/ask/stream` | SSE 진행 상태와 최종 결과 또는 오류 |
| `GET /v1/metrics` | 요청 수·응답 시간·캐시 등 집계 |

질문 API는 `question`과 선택 필드 `translation_id` 및 `k`를 받는다. 현재 역본은 `krv`, `k` 범위는 1~20이다. 결과의 `status`는 `answered`, `abstained`, `no_results` 중 하나다. SSE는 검색·생성·검증 진행 상태를 전송하고, 마지막 이벤트에서 검증된 결과 또는 오류 코드를 보낸다. 검색 결과가 비어 있으면 생성과 검증을 건너뛴다. [API](../app/api/main.py) · [이벤트 처리](../app/api/streaming.py)

백엔드 실행 슬롯은 프로세스당 1개이며 요청 작업의 시간 한도는 30초다. 시간이 초과된 작업이 아직 실행 중이면 슬롯을 유지한다. 검색 API와 SSE는 검색 결과를 60초 동안 최대 64개 보관하며 캐시 키는 질문·역본·요청 개수다. JSON 답변 경로는 `BibleRAG.ask`를 직접 호출한다. [실행 관리](../app/api/runtime.py)

기본 실행은 루프백에 바인딩한다. Host를 제한하고 브라우저가 Origin을 보내면 요청과 동일한 출처인지 확인한다. 사용자 인증은 제공하지 않으므로 지원 범위는 로컬 단일 사용자 환경이다. 오류 응답과 집계는 요청·본문·예외 상세를 담지 않는다. 실제 답변과 검색 API는 화면 표시용으로 해당 구절을 전달한다.

## 선택형 실험 경로

`BibleRAGGraph`는 질문 유형 분류 및 검색 라우팅, 생성 전 근거 충분성 판단, 실패 시 제한된 재검색·재생성과 인용 복구를 평가할 수 있는 LangGraph 경로다. 기본 FastAPI는 기존 `BibleRAG`를 구성한다. 경로 비교는 8-6 실험 기록을 참고한다. [그래프](../app/rag/graph.py) · [실험 이력](../DEVELOPMENT_STATUS.md)
