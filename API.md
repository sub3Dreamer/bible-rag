# Bible RAG 로컬 API

프로젝트 루트에서 기존 인덱스와 로컬 모델이 준비된 bible-rag 환경을 사용한다. 서버 시작 시 검색기를 한 번 초기화한다. 질의에는 127.0.0.1의 Ollama와 qwen2.5:3b가 필요하다.

```powershell
conda activate bible-rag
python -m app.api.main
```

서버는 127.0.0.1:8000에서 실행하며 Ctrl+C로 종료한다. 인증이 없는 로컬 개발용이다. 검색 결과와 출처에 원문이 포함되므로 외부 포트 공개와 요청·응답 로깅을 피한다. 기본 실행에서 접근 로그, LangSmith 추적, 외부 CDN 기반 문서 UI를 끈다. 스키마는 GET /openapi.json으로 확인한다.

## 요청

세 엔드포인트 모두 JSON 본문을 받는다. question은 양끝 공백을 제거한 뒤 1~1000자, translation_id는 krv, k는 정수 1~20이다. 기본값은 krv와 5다. 추가 필드는 거부한다. 서버는 대화 이력과 세션을 저장하지 않으며 이전 요청을 참조하지 않는다.

```powershell
$body = @{ question = '요한복음 3장 16절을 설명해 주세요'; k = 5 } | ConvertTo-Json
$json = [System.Text.Encoding]::UTF8.GetBytes($body)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/search -ContentType 'application/json; charset=utf-8' -Body $json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/ask -ContentType 'application/json; charset=utf-8' -Body $json
```

## 응답

- POST /v1/search는 생성 없이 순위순 results 배열을 반환한다. 검색 결과가 없으면 빈 배열이다.
- POST /v1/ask는 기존 BibleRAG에서 검증한 answer와 sources, 처리 결과 status를 반환한다. answered는 출처 검증 통과, abstained는 근거 미확인으로 답변 보류, no_results는 검색 결과 없음이다. 보류와 검색 결과 없음은 HTTP 200이며 출처 배열은 비어 있다.
- results와 sources의 항목은 chunk_id, book_id, book_name, chapter, start_verse, end_verse, text를 포함한다. 출처 범위는 청크 단위이며 답변에 사용하지 않은 검색 후보는 질의 응답에서 제외한다.

| HTTP | code | 의미 |
|---|---|---|
| 422 | invalid_request | 입력 검증 실패 |
| 502 | invalid_generation | 생성 결과 형식 오류 |
| 503 | backend_unavailable | 백엔드 연결 또는 모델 서비스 오류 |
| 503 | backend_busy | 다른 요청이 로컬 백엔드를 사용 중 |
| 504 | request_timeout | 요청 처리 시간 30초 초과 |
| 500 | internal_error | 내부 처리 오류 |

## 진행 상황 스트리밍

POST /v1/ask/stream에 동일한 JSON을 보내면 text/event-stream(SSE)으로 진행 상황을 받는다. 기본 서버를 실행하고 PowerShell에서 다음 명령으로 확인할 수 있다.

```powershell
$body = @{ question = '요한복음 3장 16절을 설명해 주세요' } | ConvertTo-Json -Compress
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$body | curl.exe --no-buffer -H "Content-Type: application/json" --data-binary "@-" http://127.0.0.1:8000/v1/ask/stream
```

브라우저에서는 POST 본문을 지원하는 fetch로 호출한다. UTF-8을 연속 디코딩하고 빈 줄로 이벤트를 구분한다. 네트워크 청크와 이벤트 경계는 다를 수 있다.

| event | data | 처리 |
|---|---|---|
| progress | stage 값 searching, generating, verifying | 해당 단계가 시작됨을 표시한다. |
| result | /v1/ask와 동일한 JSON | 이 시점에만 답변과 출처를 표시한다. |
| error | 위 표의 공개 오류 코드 | 오류로 종료한다. |

검색 결과가 없으면 searching 다음에 no_results 결과가 온다. 검증 실패는 abstained 결과로 처리한다. 입력 오류는 스트림이 시작되기 전 HTTP 422 JSON으로 반환한다. 스트림이 시작된 뒤에는 HTTP 200이 유지되므로 result 또는 error를 확인해야 한다. 둘 다 없이 연결이 끊기면 미완료로 처리한다. 자동 재연결이나 중단 지점 재개는 지원하지 않는다.

## 동시 요청과 검색 캐시

프로세스당 백엔드 작업을 한 번에 하나만 실행한다. 대기열에 쌓지 않고 슬롯이 사용 중이면 backend_busy를 반환한다. SSE에서는 검색·생성·검증 각 단계가 슬롯을 사용할 때 이를 확인한다. 클라이언트는 잠시 기다렸다 새 요청을 보낼 수 있다.

기본 처리 제한은 30초이며 SSE는 모든 단계가 같은 시간 예산을 공유한다. 이 시간이 지나면 JSON은 504, SSE는 request_timeout 이벤트를 반환한다. 이미 실행 중인 동기 작업의 슬롯은 작업이 끝나야 해제된다. API의 Ollama 연결에는 별도로 HTTP 클라이언트 단계별 30초 타임아웃을 적용한다.

/v1/search와 SSE 검색 단계는 정규화한 질문·번역·k별로 검색 결과를 프로세스 메모리에 최대 64개 저장한다. 저장한 결과는 60초 동안 재사용할 수 있다. 성공한 빈 검색 결과도 저장하며 캐시가 가득 차면 가장 오래 전에 사용한 항목을 제거한다. 일반 /v1/ask는 매번 기존 질의 경로로 검색한다. HTTP 응답에는 Cache-Control: no-store를 적용한다.

## 운영 지표

GET /v1/metrics는 현재 프로세스 시작 이후의 집계를 반환한다. active는 진행 중인 API 요청 수이고 cache의 hit와 miss는 검색 캐시 조회 횟수다. 기록이 없는 카운터는 0으로 해석한다. requests에는 경로·HTTP 상태·처리 결과별 count와 평균 처리 시간 mean_ms를 담는다. SSE는 마지막 본문을 전송할 때까지 측정하며 HTTP 200에서도 outcome에 오류 코드가 올 수 있다. interrupted는 전송 중단을 뜻한다. 질문·본문·요청별 식별자는 지표에서 제외한다.

## 검증

`python -B -m scripts.check_api`로 dev q003·q025의 검색·일반 응답·SSE와 지표를 로컬에서 검사한다. 점검 프로세스에서 Python 감사 훅으로 소켓 연결·주소 조회·데이터그램 전송 이벤트를 검사한다. 루프백 IP 이외의 대상은 차단하고 점검을 실패 처리한다. 출력은 ID·상태·건수로 제한한다. 이 검사의 범위는 Python 감사 이벤트이며 별도 Ollama 프로세스와 네이티브 라이브러리의 직접 통신은 운영체제 수준에서 별도 검증해야 한다.
