"""Paired dev regression. Questions, answers and quotes stay in memory."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from scripts.check_api import LocalSocketAudit

ROOT = Path("data/evaluation/generation_v12")
MODEL = "qwen3.5:9b"
CASES = ("q024", "q010", "q003")


def verdict(value, fields):
    return None if value is None else "".join(str(int(value[k])) for k in fields)


def run():
    from scripts.answer_quality import grade, FIELDS
    from scripts.benchmark_generators import prepare_dev, local_api, evaluate_one
    from scripts.benchmark_ablation import Path as Search, build_mapping, s, context
    from app.rag.event_hybrid import EventHybrid

    rag, cached, _ = prepare_dev()
    if rag.generator.llm.model != MODEL:
        raise ValueError("Unexpected generator")
    base = rag.retriever
    mapping = build_mapping(base)[True]
    auto = Search("auto", dict(baseline=base, weighted=EventHybrid(base, mapping, "weighted")), mapping)
    tokenizer = base.dense_retriever.embeddings.model.tokenizer
    builder = s.ContextBuilder(base.bm25_retriever.chunks, lambda text: len(
        tokenizer.encode(text, add_special_tokens=False, truncation=False)))
    selected = {q["id"]: (q, docs) for q, docs in cached}
    rows, pending = [], []
    for qid in CASES:
        item, baseline = selected[qid]
        _, hits, route = auto.search(item["question"])
        key = mapping.match(item["question"])
        pair = [("baseline", baseline, "top5"), (route, hits, "event")]
        for repeat in (1, 2):
            for name, passages, mode in (pair if repeat == 1 else pair[::-1]):
                docs, _, _ = context(passages, mode, builder, mapping, key)
                row = evaluate_one(rag, item, docs, pending)
                row.update(route=name, repeat=repeat, index=len(rows))
                rows.append(row)

    def judge(path, body):
        return local_api(path, dict(body, model=MODEL, think=False))

    for row, payload in pending:
        row["grades"] = [verdict(grade(judge, payload), FIELDS) for _ in range(2)]
    return rows, pending


def review(folder, pending):
    import tkinter as tk
    from tkinter.scrolledtext import ScrolledText

    root = tk.Tk()
    root.title("Bible RAG · 12-10 답변 검토")
    tk.Label(root, text="질문과 인용을 읽고 아래 세 항목을 각각 판단해 주세요. 닫으면 남은 답변은 사라집니다.").pack()
    page = ScrolledText(root, width=85, height=24, wrap="word", font=("Malgun Gothic", 11))
    page.pack(fill="both", expand=True)
    choices = [tk.IntVar(value=-1) for _ in range(3)]
    for title, choice in zip(("인용이 질문과 관련 있나요?", "모든 주장이 인용으로 뒷받침되나요?",
                              "질문의 모든 요구에 답했나요?"), choices):
        line = tk.Frame(root)
        line.pack()
        tk.Label(line, text=title, width=40).pack(side="left")
        for value, label in enumerate(("아니요", "예", "판단 유보")):
            tk.Radiobutton(line, text=label, variable=choice, value=value).pack(side="left")
    todo = list(reversed(pending))

    def show():
        if not todo:
            root.destroy()
            return
        _, data = todo[-1]
        page.configure(state="normal")
        page.delete("1.0", "end")
        page.insert("end", "\n\n".join([f"{len(pending)-len(todo)+1} / {len(pending)}",
                    data["question"], "답변", data["answer"], "인용", *data["quotes"]]))
        page.configure(state="disabled")
        page.yview_moveto(0)
        for choice in choices:
            choice.set(-1)

    def save():
        values = [choice.get() for choice in choices]
        if -1 in values:
            return
        with (folder / "human.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(dict(index=todo[-1][0]["index"], ratings=values)), file=out)
        todo.pop()
        show()

    tk.Button(root, text="판정 저장 후 다음", command=save).pack()
    show()
    root.mainloop()


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            rows, pending = run()
            if audit.counts["blocked"]:
                raise PermissionError
            folder = ROOT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder.mkdir(parents=True)
            (folder / "metrics.json").write_text(json.dumps(rows), encoding="utf8")
            if "--review" in sys.argv and pending:
                review(folder, pending)
    except Exception as error:
        raise SystemExit(type(error).__name__) from None
