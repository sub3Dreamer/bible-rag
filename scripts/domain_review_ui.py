"""Desktop-only KRV review window."""
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pydantic import ValidationError

from scripts.domain_review import form, passage
from scripts.domain_review_notes import LEVELS, load_notes, suggested_edit

LABELS = dict(event_type="유형", title="제목", aliases="별칭", topics="주제",
              summary="요약", source="출처", license="이용 조건", passage_ranges="범위")
STATES = dict(draft="검토 중", reviewed="승인", rejected="반려")


class Window:
    def __init__(self, root, review, *, rejected=False, keys=None):
        self.root, self.review = root, review
        self.notes = load_notes(review.key)
        self.pending = set(keys or ())
        self.keys = sorted(keys if keys is not None else review.items, key=lambda k: LEVELS.index(self.notes[k].level)
                           if k in self.notes else len(LEVELS))
        self.index = next((i for i, k in enumerate(self.keys) if review.items[k].review_status == "draft"), 0)
        if rejected:
            self.index = next((i for i, k in enumerate(self.keys)
                               if review.items[k].review_status == "rejected"), self.index)
        root.title("KRV  ·  본문 검토  ·  반려 항목 정정" if rejected else "KRV  ·  본문 검토  ·  AI 검토 의견")
        if keys is not None:
            root.title("KRV · 초기 잠정 승인 재검토")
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
        ttk.Button(header, text="반려 항목", command=self.next_rejected).pack(side="left")
        self.count = ttk.Label(header)
        self.count.pack(side="right")
        footer = ttk.Frame(root, padding=12)
        footer.pack(side="bottom", fill="x")
        for status, title in (("draft", "수정 저장 / 재검토"), ("rejected", "반려"), ("reviewed", "본문 승인")):
            ttk.Button(footer, text=title, command=lambda s=status: self.save(s)).pack(side="left", padx=3)
        if keys is None:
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
        panel = ttk.Frame(root, padding=10)
        panel.pack(fill="x")
        self.note_label = ttk.Label(panel)
        self.note_label.pack(side="left")
        self.apply_button = ttk.Button(panel, text="수정안 불러오기", command=self.apply_edit)
        self.apply_button.pack(side="right")
        self.reason = ScrolledText(root, wrap="word", width=45, height=5, padx=8, pady=5)
        self.reason.pack(fill="x", padx=12)
        ttk.Label(root, text="KRV 본문   ·   [문맥]은 선택 범위 밖의 절입니다.").pack(pady=8)
        self.viewer = ScrolledText(root, wrap="word", width=54, padx=12, pady=8, spacing3=7)
        self.viewer.pack(fill="both", expand=True, padx=12)
        self.refresh()

    def fields(self):
        return {k: w.get("1.0", "end-1c") if isinstance(w, tk.Text) else w.get()
                for k, w in self.inputs.items()}

    def apply_edit(self):
        item = self.review.items[self.keys[self.index]]
        changes = suggested_edit(item, self.notes)
        if not changes:
            return
        if self.fields() != self.original:
            return messagebox.showwarning("수정 중", "직접 편집한 내용이 있어 수정안을 불러오지 않았습니다.")
        for name, value in changes.items():
            widget = self.inputs[name]
            start = "1.0" if isinstance(widget, tk.Text) else 0
            widget.delete(start, "end")
            widget.insert(start, value)
        self.info.config(text=f"{item.event_id}   ·   수정안 미저장   ·   확인 후 수정 저장을 눌러 주세요")

    def refresh(self):
        items = {k: (self.review.items[k].model_copy(update={"review_status": "draft"})
                     if k in self.pending else self.review.items[k]) for k in self.keys}
        item = items[self.keys[self.index]]
        shown = passage(item, self.review.database)
        self.select["values"] = [
            f"{i}  [{STATES[items[k].review_status]}] "
            + (f"[{self.notes[k].level}] " if k in self.notes else "") + items[k].title
            for i, k in enumerate(self.keys, 1)]
        note = self.notes.get(item.event_id)
        label = f"AI 예비 검토 · 원본 v1 · {note.level}" if note else "AI 검토 의견 없음"
        if note and item.version != 1:
            label += "  (이전 버전 참고용)"
        self.note_label.config(text=label)
        self.reason.config(state="normal")
        self.reason.delete("1.0", "end")
        self.reason.insert("1.0", note.reason if note else "원본 또는 보고서가 일치하지 않아 수동 검토만 가능합니다.")
        self.reason.yview_moveto(0)
        self.reason.config(state="disabled")
        self.apply_button.config(state="normal" if suggested_edit(item, self.notes) else "disabled")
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
        if item.review_status == "rejected":
            self.info.config(text=f"{item.event_id} · v{item.version} · 반려 · 수정 저장 후 본문 승인")
            self.inputs["summary"].focus_set()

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
            if self.keys[index] in self.pending or self.review.items[self.keys[index]].review_status == "draft":
                return index
        return None

    def next_draft(self):
        index = self.next_draft_index()
        if index is None:
            return messagebox.showinfo("검토 진행", "다른 초안이 없습니다.")
        self.move(index)

    def next_rejected(self):
        for step in range(1, len(self.keys) + 1):
            index = (self.index + step) % len(self.keys)
            if self.review.items[self.keys[index]].review_status == "rejected":
                if index == self.index:
                    self.inputs["summary"].focus_set()
                else:
                    self.move(index)
                return
        messagebox.showinfo("반려 항목", "현재 반려된 항목이 없습니다.")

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
            key = self.keys[self.index]
            self.review.save(key, self.fields(), status, self.viewer.get("1.0", "end-1c"),
                             reconfirm=key in self.pending)
            self.pending.discard(key)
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


def launch(review, *, rejected=False, keys=None):
    root = tk.Tk()

    def failure(*_):
        messagebox.showerror("검토 중단", "파일 또는 화면 오류입니다. 검토 창을 다시 실행하세요.")
        root.destroy()

    root.report_callback_exception = failure
    Window(root, review, rejected=rejected, keys=keys)
    root.mainloop()
