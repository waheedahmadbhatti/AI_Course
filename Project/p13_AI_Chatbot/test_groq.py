import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

from dotenv import load_dotenv

load_dotenv()

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-safeguard-20b",
    "meta-llama/llama-prompt-guard-2-22m",
    "meta-llama/llama-prompt-guard-2-86m",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
]


class GroqTestApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Groq API Tester")
        root.geometry("720x560")
        root.configure(padx=16, pady=16)

        api_key = os.environ.get("GROQ_API_KEY", "")
        self.client = None
        self._client_err = ""
        if api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=api_key)
            except Exception as e:
                self._client_err = str(e)
        else:
            self._client_err = "GROQ_API_KEY not found in .env"

        self._build_ui()

    def _build_ui(self) -> None:
        frm = ttk.Frame(self.root)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Model:").grid(row=0, column=0, sticky=tk.W, pady=(0, 8))
        self.model_var = tk.StringVar(value=GROQ_MODELS[0])
        ttk.Combobox(
            frm, textvariable=self.model_var, values=GROQ_MODELS,
            state="readonly", width=30,
        ).grid(row=0, column=1, sticky=tk.W, pady=(0, 8))

        ttk.Label(frm, text="Prompt:").grid(row=1, column=0, sticky=tk.NW, pady=(0, 8))
        self.prompt_text = tk.Text(frm, width=70, height=6)
        self.prompt_text.grid(row=1, column=1, sticky=tk.NSEW, pady=(0, 8))
        self.prompt_text.insert("1.0", "Say hello in one sentence.")

        self.run_btn = ttk.Button(frm, text="Run", command=self._on_run)
        self.run_btn.grid(row=2, column=1, sticky=tk.W, pady=(0, 8))

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(frm, textvariable=self.status_var, foreground="gray").grid(
            row=3, column=1, sticky=tk.W, pady=(0, 8)
        )

        ttk.Label(frm, text="Response:").grid(row=4, column=0, sticky=tk.NW, pady=(0, 4))
        self.response_text = tk.Text(frm, width=70, height=14, state=tk.DISABLED)
        self.response_text.grid(row=4, column=1, sticky=tk.NSEW, pady=(0, 4))

        self.latency_var = tk.StringVar(value="")
        ttk.Label(frm, textvariable=self.latency_var, foreground="gray").grid(
            row=5, column=1, sticky=tk.W
        )

        frm.rowconfigure(4, weight=1)
        frm.columnconfigure(1, weight=1)

        if self._client_err:
            self.status_var.set(f"Client error: {self._client_err}")

    def _on_run(self) -> None:
        if self.client is None:
            messagebox.showerror("Error", f"Groq client not initialized:\n{self._client_err}")
            return
        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("Warning", "Prompt is empty.")
            return
        model = self.model_var.get()
        self.run_btn.config(state=tk.DISABLED)
        self.status_var.set(f"Running {model} …")
        self.latency_var.set("")
        self._set_response("")
        threading.Thread(
            target=self._worker, args=(model, prompt), daemon=True
        ).start()

    def _worker(self, model: str, prompt: str) -> None:
        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content or ""
            latency = (time.perf_counter() - start) * 1000
            self.root.after(0, self._on_done, text, latency, None)
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            self.root.after(0, self._on_done, "", latency, str(e))

    def _on_done(self, text: str, latency: float, error: str | None) -> None:
        self.run_btn.config(state=tk.NORMAL)
        self.latency_var.set(f"Latency: {latency:.0f} ms")
        if error:
            self.status_var.set("Error")
            self._set_response(f"ERROR:\n{error}")
        else:
            self.status_var.set("Done")
            self._set_response(text)

    def _set_response(self, text: str) -> None:
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete("1.0", tk.END)
        self.response_text.insert("1.0", text)
        self.response_text.config(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    GroqTestApp(root)
    root.mainloop()