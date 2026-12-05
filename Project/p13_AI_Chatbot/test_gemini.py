import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

from dotenv import load_dotenv

load_dotenv()

GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-decision-1",
    "gemini-embedding-2",
]


class GeminiTestApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Gemini API Tester")
        root.geometry("720x560")
        root.configure(padx=16, pady=16)

        api_key = os.environ.get("GEMINI_API_KEY", "")
        self.client = None
        if api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=api_key)
            except Exception as e:
                self._client_err = str(e)
            else:
                self._client_err = ""
        else:
            self._client_err = "GEMINI_API_KEY not found in .env"

        self._build_ui()

    def _build_ui(self) -> None:
        frm = ttk.Frame(self.root)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Model:").grid(row=0, column=0, sticky=tk.W, pady=(0, 8))
        self.model_var = tk.StringVar(value=GEMINI_MODELS[0])
        ttk.Combobox(
            frm, textvariable=self.model_var, values=GEMINI_MODELS,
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
            messagebox.showerror("Error", f"Gemini client not initialized:\n{self._client_err}")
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
            resp = self.client.models.generate_content(model=model, contents=prompt)
            text = resp.text if hasattr(resp, "text") else str(resp)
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
    GeminiTestApp(root)
    root.mainloop()