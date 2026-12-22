"use strict";
const form = document.querySelector("form");
const question = document.querySelector("#question");
const submitButtons = form.querySelectorAll("button[type=submit]");
const notice = document.querySelector("#notice");
const examples = document.querySelector("#examples");
const viewer = document.querySelector("#verse-viewer");
const experimentPanel = document.querySelector("#comparison");
function syncReferenceMode() {
  if (!experimentPanel) return;
  const active = document.querySelector("#strategy").value === "reference";
  document.querySelector("#scope").disabled = active;
  document.querySelector("#event-context").disabled = active;
  document.querySelector("#reference-note").hidden = !active;
  document.querySelector("#auto-note").hidden = document.querySelector("#strategy").value !== "auto";
}
if (experimentPanel) {
  document.querySelector("#strategy").addEventListener("change", syncReferenceMode);
  syncReferenceMode();
  form.querySelector("button[value=ask]").textContent = "기본 Hybrid 질문";
  form.querySelector("button[value=search]").textContent = "기본 Hybrid 검색";
}
const closeViewer = document.querySelector("#close-viewer");
let busy = false;
let viewerTrigger;

const stageMessages = new Map([
  ["searching", "관련 구절을 찾고 있습니다…"],
  ["generating", "답변을 작성하고 있습니다…"],
  ["verifying", "답변과 인용 구절을 검증하고 있습니다…"],
]);
const errors = new Map([
  ["backend_busy", "다른 요청을 처리 중입니다. 잠시 후 다시 시도하세요."],
  ["request_timeout", "처리 시간이 초과됐습니다. 다시 시도하세요."],
  ["backend_unavailable", "로컬 모델 연결을 확인해 주세요."],
  ["invalid_generation", "답변 형식을 검증하지 못했습니다. 다시 시도하세요."],
]);

async function readAnswer(response) {
  if (!response.headers.get("content-type")?.startsWith("text/event-stream") || !response.body) {
    throw new Error("Expected event stream");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", {fatal: true});
  let buffer = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      // The local API sends LF-terminated event frames.
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const lines = frame.split("\n");
        const kind = lines.find(line => line.startsWith("event: "))?.slice(7);
        if (!["progress", "result", "error"].includes(kind)) continue;
        const payload = JSON.parse(lines.filter(line => line.startsWith("data: "))
          .map(line => line.slice(6)).join("\n"));
        if (kind === "result") {
          if (!["answered", "abstained", "no_results"].includes(payload.status)
              || typeof payload.answer !== "string" || !Array.isArray(payload.sources)) {
            throw new Error("Invalid result");
          }
          return {result: payload};
        }
        if (kind === "error") return {code: payload.code};
        if (stageMessages.has(payload.stage)) notice.textContent = stageMessages.get(payload.stage);
      }
      if (done) throw new Error("Stream ended before final event");
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function append(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function passageLinks(article, passages, ordered) {
  const list = document.createElement(ordered ? "ol" : "ul");
  list.className = "passages";
  for (const passage of passages) {
    const range = passage.start_verse === passage.end_verse
      ? passage.start_verse : passage.start_verse + "–" + passage.end_verse;
    const reference = passage.book_name + " " + passage.chapter + "장 " + range + "절";
    const item = document.createElement("li");
    const link = append(item, "a", reference);
    link.href = "#verse-viewer";
    link.addEventListener("click", event => {
      event.preventDefault();
      document.querySelector("#verse-title").textContent = reference;
      document.querySelector("#verse-text").textContent = passage.text;
      viewerTrigger = link;
      link.focus();
      viewer.showModal();
    });
    list.append(item);
  }
  article.append(list);
}

closeViewer.addEventListener("click", () => viewer.close());
viewer.addEventListener("close", () => viewerTrigger?.focus());

function displayContext(article, result) {
  if (!result.context_status || result.context_status === "original") return;
  const box = append(article, "div", "");
  box.className = "event-context";
  if (result.context_status === "restored") {
    const verses = result.restored.reduce((n, p) => n + p.end_verse - p.start_verse + 1, 0);
    append(box, "h3", "복원한 사건 본문 · " + verses + "절");
    passageLinks(box, result.restored, true);
  } else {
    const reasons = {
      no_anchor: "검색 결과에 해당 사건의 구절이 없습니다.",
      incomplete: "본문이 누락되거나 중복되어 전체 범위를 확인할 수 없습니다.",
      over_budget: "사건 본문이 문맥 한도(E5 기준 2,048토큰)를 초과했습니다.",
    };
    append(box, "p", reasons[result.context_status]);
  }
}

function displayHint(article, result) {
  const messages = {
    applied: "9B 추정 장절 · " + result.hint_label + " (로컬 본문 존재 확인) · 검색 결과는 5절 단위입니다.",
    missing: "모델이 장절을 제안하지 않아 기본 Hybrid 결과를 유지했습니다.",
    invalid: "추정한 범위를 확인할 수 없어 기본 Hybrid 결과를 유지했습니다.",
    unavailable: "장절 추정 요청이 실패해 기본 Hybrid 결과를 유지했습니다.",
  };
  append(article, "p", messages[result.hint_status]).className = "reference-hint";
}

function displayComparison(article, result, strategy) {
  const same = result.baseline.length === result.experiment.length &&
    result.baseline.every((p, i) => p.chunk_id === result.experiment[i].chunk_id);
  const message = !result.matched ? "일치하는 고유 명칭이 없어 기본 결과를 유지했습니다."
    : !result.applied ? "확장할 다른 명칭이 없어 기본 결과를 유지했습니다."
    : "사건 명칭 일치 · " + (same ? "검색 순위가 같습니다." : "검색 결과가 달라졌습니다.");
  if (result.hint_status) displayHint(article, result);
  else append(article, "p", "비교 목록 " + result.catalog_size + "건 · " + message);
  if (result.draft_match) {
    append(article, "p", "미검토 항목과 일치했습니다. 본문 범위를 직접 확인하세요.").className = "draft-warning";
  }
  const grid = append(article, "div", "");
  grid.className = "comparison-grid";
  for (const [label, rows] of [["기본 Hybrid", result.baseline], [strategy, result.experiment]]) {
    const section = append(grid, "section", "");
    append(section, "h3", label + " · " + rows.length + "건");
    if (rows.length) passageLinks(section, rows, true);
    else append(section, "p", "검색 결과가 없습니다.");
  }
  displayContext(article, result);
}

function displayExperiment(article, result, strategy) {
  const method = result.applied ? strategy : "기본 Hybrid로 복귀";
  append(article, "h3", "실험 답변 · " + method + (result.hint_status ? "" : " · 목록 " + result.catalog_size + "건"));
  if (result.hint_status) displayHint(article, result);
  else if (!result.applied) {
    append(article, "p", result.matched
      ? "확장할 다른 명칭이 없습니다."
      : "일치하는 고유 명칭이 없습니다.");
  }
  if (result.draft_match && result.applied) {
    append(article, "p", "미검토 항목으로 본문을 찾았습니다. 인용 구절을 확인하세요.").className = "draft-warning";
  }
  displayContext(article, result);
  displayAnswer(article, result.verified);
  if (result.reason) {
    append(article, "p", result.reason === "citation_rejected"
      ? "구절은 찾았지만 답변의 인용이 검증을 통과하지 못했습니다."
      : "구절은 찾았지만 모델이 답변의 출처를 제시하지 않았습니다.").className = "abstention-reason";
  }
  const details = document.createElement("details");
  details.className = "retrieved";
  details.open = result.verified.status === "abstained";
  append(details, "summary", "검색된 구절 " + result.retrieved.length + "건 보기");
  passageLinks(details, result.retrieved, true);
  article.append(details);
}

function displayAnswer(article, result) {
  if (result.status !== "answered") {
    append(article, "h3", result.status === "no_results" ? "검색 결과 없음" : "답변 보류");
  }
  append(article, "p", result.answer);
  if (result.sources.length) {
    append(article, "h3", "인용 구절");
    passageLinks(article, result.sources, false);
  }
}

function display(query, result, isSearch, strategy) {
  const article = document.createElement("article");
  append(article, "h2", query);
  if (result.auto_route) {
    const paths = {
      weighted: "사건명 일치 → 가중 RRF",
      reference: "사건 미확정 → 로컬 9B 장절 추정 + Hybrid",
      hybrid: "사건 미확정 → 장절 추정 미적용 → 기본 Hybrid",
    };
    append(article, "p", "자동 검색 · " + paths[result.auto_route]).className = "auto-route";
  }
  if (strategy && !isSearch) {
    displayExperiment(article, result, strategy);
  } else if (strategy) {
    displayComparison(article, result, strategy);
  } else if (isSearch) {
    append(article, "h3", (experimentPanel ? "기본 Hybrid · " : "") + "검색 결과 " + result.results.length + "건");
    if (result.results.length) {
      passageLinks(article, result.results, true);
    } else {
      append(article, "p", "검색 결과가 없습니다.");
    }
  } else {
    displayAnswer(article, result);
  }
  document.querySelector("#history").append(article);
  document.querySelector("#intro").hidden = true;
  examples.remove();
  article.tabIndex = -1;
  article.focus();
}

examples.addEventListener("click", event => {
  if (event.target.matches("button") && !busy) {
    question.value = event.target.textContent;
    question.focus();
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const query = question.value.trim();
  if (busy) return;
  if (!query) {
    notice.textContent = "질문을 입력해 주세요.";
    question.focus();
    return;
  }
  const comparing = event.submitter?.value === "compare";
  const experiment = event.submitter?.value === "experiment";
  const strategy = comparing || experiment ? document.querySelector("#strategy").selectedOptions[0] : null;
  const isSearch = comparing || event.submitter?.value === "search";
  busy = question.readOnly = true;
  form.setAttribute("aria-busy", "true");
  submitButtons.forEach(button => { button.disabled = true; });
  experimentPanel?.querySelectorAll("select,input").forEach(select => { select.disabled = true; });
  notice.textContent = experiment ? "선택한 방식으로 검색하고 답변과 인용을 검증하고 있습니다…"
    : isSearch ? stageMessages.get("searching") : "질문을 보내고 있습니다…";
  try {
    const url = experiment ? "/v1/experiment/ask" : comparing ? "/v1/compare" : isSearch ? "/v1/search" : "/v1/ask/stream";
    const response = await fetch(url, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(strategy ? {question: query, strategy: strategy.value,
        event_context: strategy.value !== "reference" && document.querySelector("#event-context").checked,
        include_drafts: document.querySelector("#scope").value === "all"} : {question: query}),
    });
    const outcome = !response.ok ? {code: (await response.json()).code}
      : isSearch || experiment ? {result: await response.json()} : await readAnswer(response);
    if (!outcome.result) {
      notice.textContent = errors.get(outcome.code) || "요청을 처리하지 못했습니다. 다시 시도하세요.";
      if (document.activeElement === document.body) question.focus();
      return;
    }
    display(query, outcome.result, isSearch, strategy?.textContent);
    notice.textContent = isSearch ? "구절 검색이 완료되었습니다." : "처리가 완료되었습니다.";
    if (!isSearch && !experiment) question.value = "";
  } catch {
    notice.textContent = "응답을 받지 못했습니다. 서버 연결을 확인해 주세요.";
    if (document.activeElement === document.body) question.focus();
  } finally {
    busy = question.readOnly = false;
    form.setAttribute("aria-busy", "false");
    submitButtons.forEach(button => { button.disabled = false; });
    experimentPanel?.querySelectorAll("select,input").forEach(select => { select.disabled = false; });
    syncReferenceMode();
  }
});
