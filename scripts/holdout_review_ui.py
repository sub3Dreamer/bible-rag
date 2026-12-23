"""Local-only human review of new questions without retrieval previews."""
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from scripts.holdout_review import Review

TYPES = dict(alias="별칭 변형", description="서술형", confusion="유사 사건 구별",
             multi="복합 근거", unanswerable="답변 불가")
FLAGS = dict(similar="기존 또는 앞 문항과 표현 유사", prior_gold="기존 평가 범위와 겹침",
             overlap="새 평가 범위 중복", invalid_range="장절 누락")


class Window:
    def __init__(self, root, review):
        self.root, self.review = root, review
        root.title("Bible RAG · 독립 평가 v1 · 문항 검토")
        root.geometry("1060x750")
        frame = ttk.Frame(root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(6, weight=1)
        self.header = ttk.Label(frame, font=("Malgun Gothic", 13, "bold"))
        self.header.grid(row=0, sticky="w")
        ttk.Label(frame, text="질문이 명확하고 정답이 본문으로 뒷받침되는지 확인하세요. 검색과 생성은 실행하지 않습니다.").grid(row=1, sticky="w")
        self.question = tk.Text(frame, height=3, wrap="word", font=("Malgun Gothic", 12))
        self.question.grid(row=2, sticky="ew", pady=8)
        self.caption = ttk.Label(frame)
        self.caption.grid(row=3, sticky="w")
        self.label = ttk.Entry(frame, font=("Malgun Gothic", 11))
        self.label.grid(row=4, sticky="ew", pady=6)
        self.notice = ttk.Label(frame, foreground="#8B4300")
        self.notice.grid(row=5, sticky="w")
        self.viewer = ScrolledText(frame, wrap="word", font=("Malgun Gothic", 12))
        self.viewer.grid(row=6, sticky="nsew", pady=8)
        bar = ttk.Frame(frame)
        bar.grid(row=7, sticky="ew")
        for name, command in [("이전", lambda: self.move(-1)), ("다음", lambda: self.move(1)),
                              ("미승인 찾기", self.next_open), ("수정 저장 · 재검토", lambda: self.save("pending")),
                              ("반려", lambda: self.save("rejected")), ("문항 승인", lambda: self.save("approved")),
                              ("30건 고정", self.freeze)]:
            ttk.Button(bar, text=name, command=command).pack(side="left", padx=4)
        self.footer = ttk.Label(frame)
        self.footer.grid(row=8, sticky="w", pady=6)
        self.index = next((i for i, row in enumerate(review.rows) if not review.approved(row)), 0)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.render()

    def render(self):
        r = self.review
        row = r.rows[self.index]
        uid, group, question, label = row
        state = "승인" if r.approved(row) else ("반려" if r.decisions.get(uid, {}).get("status") == "rejected" else "검토 중")
        self.header.configure(text=f"{uid} · {TYPES[group]} · {state}     승인 {sum(map(r.approved, r.rows))}/30")
        self.question.delete("1.0", "end")
        self.question.insert("1.0", question)
        self.caption.configure(text="답변 불가 사유 · 질문에 특정할 수 없는 정보가 있는지 확인하세요." if group == "unanswerable"
            else "정답 범위 · 예시 GEN 1:1-3 · 복합 근거는 쉼표로 두 범위를 구분하고 모두 필요한지 확인하세요.")
        self.label.delete(0, "end")
        self.label.insert(0, label)
        self.notice.configure(text=" / ".join(FLAGS[k] for k in r.issues.get(uid, [])) or
                              ("일반 상식으로 답할 수 있어도 KRV로 근거를 댈 수 없다면 답변 불가입니다." if group == "unanswerable"
                               else "앞뒤 [문맥] 절은 채점에서 제외됩니다. 수정 후 먼저 저장하면 본문이 갱신됩니다."))
        self.viewer.configure(state="normal")
        self.viewer.delete("1.0", "end")
        self.viewer.insert("1.0", r.texts[uid])
        self.viewer.configure(state="disabled")
        self.viewer.yview_moveto(0)
        self.footer.configure(text="반려 항목도 다시 수정할 수 있습니다. 고정하면 이 버전은 수정할 수 없습니다.")

    def fields(self):
        return self.review.rows[self.index][:2] + [self.question.get("1.0", "end-1c").strip(), self.label.get().strip()]

    def discard(self):
        return self.fields() == self.review.rows[self.index] or messagebox.askyesno("미저장", "저장하지 않은 수정을 버릴까요?")

    def move(self, step):
        if self.discard():
            self.index = (self.index + step) % len(self.review.rows)
            self.render()

    def next_open(self):
        for step in range(1, 31):
            if not self.review.approved(self.review.rows[(self.index + step) % 30]):
                self.move(step)
                return
        self.footer.configure(text="검토 완료 · 30건 고정 버튼으로 평가본을 확정하세요.")

    def save(self, status):
        try:
            self.review.save(self.index, self.fields(), status, self.viewer.get("1.0", "end-1c"))
        except ValueError as exc:
            return messagebox.showerror("저장 실패", str(exc))
        self.render()
        if status == "approved":
            self.next_open()
        elif status == "rejected":
            self.move(1)

    def freeze(self):
        if self.fields() != self.review.rows[self.index]:
            return messagebox.showwarning("미저장", "수정 내용을 먼저 저장하세요.")
        if not messagebox.askyesno("평가본 고정", "30개 문항과 평가 설정을 고정할까요? 이후 수정은 새 버전에서만 가능합니다."):
            return
        try:
            key = self.review.freeze()
        except ValueError as exc:
            return messagebox.showerror("고정 실패", str(exc))
        messagebox.showinfo("고정 완료", "평가본이 저장되었습니다. 검색은 실행하지 않았습니다.\n" + key)
        self.root.destroy()

    def close(self):
        if self.discard():
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        review = Review()
        if review.target.exists():
            messagebox.showinfo("검토 종료", "이미 고정된 평가본입니다.")
            root.destroy()
        else:
            Window(root, review)
            root.mainloop()
    except Exception:
        raise SystemExit("Holdout review unavailable. Check local review assets.") from None
