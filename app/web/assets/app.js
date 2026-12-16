"use strict";
const form = document.querySelector("form");
const question = document.querySelector("#question");
const submit = form.querySelector("button");
const notice = document.querySelector("#notice");
const examples = document.querySelector("#examples");

function append(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function display(query, result) {
  const article = document.createElement("article");
  append(article, "h2", query);
  if (result.status !== "answered") {
    append(article, "h3", result.status === "no_results" ? "검색 결과 없음" : "답변 보류");
  }
  append(article, "p", result.answer);
  if (result.sources.length) append(article, "h3", "인용 구절");
  for (const source of result.sources) {
    const details = document.createElement("details");
    const range = source.start_verse === source.end_verse
      ? source.start_verse : source.start_verse + "–" + source.end_verse;
    append(details, "summary", source.book_name + " " + source.chapter + "장 " + range + "절");
    append(details, "p", source.text);
    article.append(details);
  }
  document.querySelector("#history").append(article);
  document.querySelector("#intro").hidden = true;
  examples.remove();
  article.tabIndex = -1;
  article.focus();
}

examples.addEventListener("click", event => {
  if (event.target.matches("button") && !submit.disabled) {
    question.value = event.target.textContent;
    question.focus();
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const query = question.value.trim();
  if (submit.disabled) return;
  if (!query) {
    notice.textContent = "질문을 입력해 주세요.";
    question.focus();
    return;
  }
  submit.disabled = question.readOnly = true;
  notice.textContent = "구절을 찾고 답변을 검증하고 있습니다…";
  try {
    const response = await fetch("/v1/ask", {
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
    display(query, result);
    notice.textContent = "처리가 완료되었습니다.";
    question.value = "";
  } catch {
    notice.textContent = "응답을 받지 못했습니다. 서버 연결을 확인해 주세요.";
  } finally {
    submit.disabled = question.readOnly = false;
  }
});
