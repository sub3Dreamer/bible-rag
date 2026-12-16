"use strict";
const form = document.querySelector("form");
const question = document.querySelector("#question");
const submitButtons = form.querySelectorAll("button[type=submit]");
const notice = document.querySelector("#notice");
const examples = document.querySelector("#examples");
const viewer = document.querySelector("#verse-viewer");
const closeViewer = document.querySelector("#close-viewer");
let busy = false;
let viewerTrigger;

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

function display(query, result, isSearch) {
  const article = document.createElement("article");
  append(article, "h2", query);
  if (isSearch) {
    append(article, "h3", "검색 결과 " + result.results.length + "건");
    if (result.results.length) {
      passageLinks(article, result.results, true);
    } else {
      append(article, "p", "검색 결과가 없습니다.");
    }
  } else {
    if (result.status !== "answered") {
      append(article, "h3", result.status === "no_results" ? "검색 결과 없음" : "답변 보류");
    }
    append(article, "p", result.answer);
    if (result.sources.length) {
      append(article, "h3", "인용 구절");
      passageLinks(article, result.sources, false);
    }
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
  const isSearch = event.submitter?.value === "search";
  busy = question.readOnly = true;
  submitButtons.forEach(button => { button.disabled = true; });
  notice.textContent = isSearch ? "관련 구절을 찾고 있습니다…" : "구절을 찾고 답변을 검증하고 있습니다…";
  try {
    const response = await fetch(isSearch ? "/v1/search" : "/v1/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: query}),
    });
    const result = await response.json();
    if (!response.ok) {
      notice.textContent = ({
        backend_busy: "다른 질문을 처리 중입니다. 잠시 후 다시 시도하세요.",
        request_timeout: "처리 시간이 초과됐습니다. 다시 시도하세요.",
        backend_unavailable: "로컬 모델 연결을 확인해 주세요.",
      })[result.code] || "질문을 처리하지 못했습니다. 다시 시도하세요.";
      return;
    }
    display(query, result, isSearch);
    notice.textContent = isSearch ? "구절 검색이 완료되었습니다." : "처리가 완료되었습니다.";
    if (!isSearch) question.value = "";
  } catch {
    notice.textContent = "응답을 받지 못했습니다. 서버 연결을 확인해 주세요.";
  } finally {
    busy = question.readOnly = false;
    submitButtons.forEach(button => { button.disabled = false; });
  }
});
