"""Desktop-only KRV review window."""
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pydantic import ValidationError

from scripts.domain_review import form, passage

LABELS = dict(event_type="유형", title="제목", aliases="별칭", topics="주제",
              summary="요약", source="출처", license="이용 조건", passage_ranges="범위")
STATES = dict(draft="검토 중", reviewed="승인", rejected="반려")


class Window:
    def __init__(self, root, review):
        self.root, self.review = root, review
        self.keys = list(review.items)
        self.index = next((i for i, e in enumerate(review.items.values()) if e.review_status == "draft"), 0)
        root.title("KRV  ·  본문 검토  ·  승인 후 자동 이동")
        root.geometry("1120x720")
        root.minsize(820, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)
        header = ttk.Frame(root, padding=12)
        header.pack(fill="x")
        self.select = ttk.Combobox(header, state="readonly", width=48)
        self.select.pack(side="left")
        self.select.bind("<<ComboboxSelected>>", lambda _: self.move(self.select.current()))
        for title, step in (("이전", -1), ("다음", 1)):
            ttk.Button(header, text=title, command=lambda n=step: self.move(self.index+n)).pack(side="left")
        ttk.Button(header, text="다음 초안", command=self.next_draft).pack(side="left")
        self.count = ttk.Label(header)
        self.count.pack(side="right")
        footer = ttk.Frame(root, padding=12)
        footer.pack(side="bottom", fill="x")
        for status, title in (("draft", "수정 저장 / 재검토"), ("rejected", "반려"), ("reviewed", "본문 승인")):
            ttk.Button(footer, text=title, command=lambda s=status: self.save(s)).pack(side="left", padx=3)
        ttk.Button(footer, text="승인본 내보내기", command=self.export).pack(side="right")
        left = ttk.Frame(root, padding=12)
        left.pack(side="left", fill="both", expand=True)
        left.columnconfigure(1, weight=1)
        self.info = ttk.Label(left)
        self.info.grid(row=0, columnspan=2, sticky="w", pady=6)
        self.inputs = {}
        for i, (name, label) in enumerate(LABELS.items(), 1):
            ttk.Label(left, text=label).grid(row=i, column=0, padx=6, sticky="w")
            if name == "event_type":
                widget = ttk.Combobox(left, state="readonly", values=("event", "parable", "concept"))
            elif name in ("summary", "passage_ranges"):
                widget = tk.Text(left, width=34, height=5 if name == "summary" else 3, wrap="word")
            else:
                widget = ttk.Entry(left, width=34)
            widget.grid(row=i, column=1, sticky="ew", pady=5)
            self.inputs[name] = widget
        ttk.Label(left, text="별칭·주제·범위는 쉼표로 구분합니다.\n"
                  "범위 예시  LUK 10:25-37, MAT 5:1-3\n"
                  "수정 저장 시 초안으로 돌아갑니다. 원문은 입력하지 마세요.\n"
                  "이용 조건은 읽기 전용이며 본문 승인과 별도로 확인합니다.").grid(
                      row=9, columnspan=2, sticky="w", pady=12)
        ttk.Label(root, text="KRV 본문   ·   [문맥]은 선택 범위 밖의 절입니다.").pack(pady=8)
        self.viewer = ScrolledText(root, wrap="word", width=54, padx=12, pady=8, spacing3=7)
        self.viewer.pack(fill="both", expand=True, padx=12)
        self.refresh()

    def fields(self):
        return {k: w.get("1.0", "end-1c") if isinstance(w, tk.Text) else w.get()
                for k, w in self.inputs.items()}

    def refresh(self):
        items = self.review.items
        item = items[self.keys[self.index]]
        shown = passage(item, self.review.database)
        self.select["values"] = [f"{i}  [{STATES[e.review_status]}] {e.title}"
                                 for i, e in enumerate(items.values(), 1)]
        self.select.current(self.index)
        self.info.config(text=f"{item.event_id}   ·   v{item.version}   ·   {STATES[item.review_status]}")
        self.count.config(text="   ".join(f"{label} {sum(e.review_status == s for e in items.values())}"
                                         for s, label in STATES.items()))
        self.original = form(item)
        for name, value in self.original.items():
            w = self.inputs[name]
            if isinstance(w, ttk.Combobox):
                w.set(value)
            else:
                if name == "license":
                    w.configure(state="normal")
                start = "1.0" if isinstance(w, tk.Text) else 0
                w.delete(start, "end")
                w.insert(start, value)
                if name == "license":
                    w.configure(state="readonly")
        self.viewer.config(state="normal")
        self.viewer.delete("1.0", "end")
        self.viewer.insert("1.0", shown)
        self.viewer.yview_moveto(0)
        self.viewer.config(state="disabled")

    def discard(self):
        return self.fields() == self.original or messagebox.askyesno("확인", "저장하지 않은 수정을 버릴까요?")

    def close(self):
        if self.discard():
            self.root.destroy()

    def move(self, index):
        self.select.current(self.index)
        if 0 <= index < len(self.keys) and index != self.index and self.discard():
            self.index = index
            self.refresh()

    def next_draft_index(self):
        for step in range(1, len(self.keys)):
            index = (self.index + step) % len(self.keys)
            if self.review.items[self.keys[index]].review_status == "draft":
                return index
        return None

    def next_draft(self):
        index = self.next_draft_index()
        if index is None:
            return messagebox.showinfo("검토 진행", "다른 초안이 없습니다.")
        self.move(index)

    def save(self, status):
        if status != "draft" and self.fields() != self.original:
            return messagebox.showwarning("수정 중", "수정 저장 후 새 본문을 검토하세요.")
        if status == "reviewed" and not messagebox.askyesno(
                "본문 승인", "제목·별칭·주제·요약이 본문과 맞고 모든 범위가 정확한가요?\n"
                "이 승인은 내용 검토만 기록합니다. 공개 여부는 별도로 확인하세요."):
            return
        if status == "rejected" and not messagebox.askyesno("반려 확인", "이 항목을 반려할까요?"):
            return
        try:
            self.review.save(self.keys[self.index], self.fields(), status, self.viewer.get("1.0", "end-1c"))
        except ValidationError:
            return messagebox.showerror("저장 실패", "필수 입력, 중복 이름, 범위 순서와 겹침을 확인하세요.")
        except ValueError as exc:
            return messagebox.showerror("저장 실패", str(exc))
        except sqlite3.IntegrityError:
            return messagebox.showerror("저장 실패", "다른 창에서 변경되었습니다. 다시 시작하세요.")
        if status == "reviewed":
            index = self.next_draft_index()
            if index is None:
                self.refresh()
                return messagebox.showinfo("검토 완료", "모든 항목의 검토가 끝났습니다.")
            self.index = index
        self.refresh()

    def export(self):
        if self.fields() != self.original:
            return messagebox.showwarning("수정 중", "수정 사항을 먼저 저장하세요.")
        try:
            target = self.review.export()
        except ValueError as exc:
            return messagebox.showerror("내보내기 실패", str(exc))
        messagebox.showinfo("승인본 저장 완료", str(target))


def launch(review):
    root = tk.Tk()

    def failure(*_):
        messagebox.showerror("검토 중단", "파일 또는 화면 오류입니다. 검토 창을 다시 실행하세요.")
        root.destroy()

    root.report_callback_exception = failure
    Window(root, review)
    root.mainloop()
