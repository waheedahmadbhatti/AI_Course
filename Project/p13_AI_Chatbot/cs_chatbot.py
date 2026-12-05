"""
cs_chatbot.py — RAG chatbot over CS Technologies knowledge base.

Features:
  - Pure-Python BM25/keyword section chunking + retrieval (RAGRetriever).
  - Dual-API auto-switching (AutoSwitchLLM) Gemini <-> Groq with failover.
  - Grounded system prompt (answer strictly from retrieved context).
  - Tkinter GUI (routing dropdown, chat history, RAG context inspector,
    background threading, provider/latency/source status) + --cli mode.

Usage:
    python cs_chatbot.py            # GUI mode
    python cs_chatbot.py --cli      # terminal mode
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from typing import List, Dict, Tuple, Optional

from dotenv import load_dotenv

load_dotenv()

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
KB_PATH = os.path.join(ASSETS_DIR, "cs.txt")

GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash"]
GROQ_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]

ROUTING_MODES = [
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
]

SYSTEM_PROMPT = """You are the CS Technologies assistant, a helpful chatbot for
CS Technologies (Blue Area, Islamabad). Answer the user's question STRICTLY using
the information in the provided CONTEXT below.

Rules:
1. If the answer is in the context, respond clearly and concisely.
2. If the context contains [SAMPLE] markers for the requested detail, answer using
   that sample data but explicitly note that it is sample/placeholder information.
3. If the requested detail is NOT in the context at all, say you do not have that
   information and share the official contact details:
   Phone: (051) 2348287, WhatsApp: (+92) 301 5468049,
   Address: First Floor Eastern Side, Al Malik Center, 70 West, Jinnah Avenue,
   Blue Area, Islamabad, Pakistan. Website: https://cstechnologies.com.pk
4. Never invent facts not present in the context.
5. Be friendly and professional.

CONTEXT:
{context}
"""


# =============================================================================
# RAGRetriever — pure-Python BM25 over section-chunked text
# =============================================================================
class RAGRetriever:
    STOPWORDS = {
        "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "at",
        "is", "are", "was", "were", "be", "been", "being", "this", "that",
        "it", "as", "by", "with", "from", "we", "you", "your", "our", "i",
        "do", "does", "did", "not", "no", "yes", "if", "then", "so", "but",
        "what", "which", "who", "whom", "how", "when", "where", "why",
    }

    def __init__(self, path: str, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: List[Dict[str, str]] = []
        self.tokenized: List[List[str]] = []
        self.df: Counter = Counter()
        self.avg_len: float = 0.0
        self._load(path)

    def _load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        self.chunks = self._section_chunk(text)
        for c in self.chunks:
            toks = self._tokenize(c["text"])
            self.tokenized.append(toks)
            for t in set(toks):
                self.df[t] += 1
        lengths = [len(t) for t in self.tokenized]
        self.avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0

    def _section_chunk(self, text: str) -> List[Dict[str, str]]:
        """Split on [SECTION HEADER] markers; fall back to paragraph chunks."""
        pattern = re.compile(r"^\[(.+?)\]$", re.MULTILINE)
        chunks: List[Dict[str, str]] = []
        matches = list(pattern.finditer(text))
        if not matches:
            for para in text.split("\n\n"):
                para = para.strip()
                if para:
                    chunks.append({"section": "General", "text": para})
            return chunks
        for i, m in enumerate(matches):
            section = m.group(1).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                chunks.append({"section": section, "text": body})
        return chunks

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [w for w in words if w not in self.STOPWORDS and len(w) > 1]

    def _bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        doc = self.tokenized[doc_idx]
        doc_len = len(doc)
        tf = Counter(doc)
        score = 0.0
        N = len(self.tokenized)
        for qt in query_tokens:
            if qt not in self.df:
                continue
            idf = math.log((N - self.df[qt] + 0.5) / (self.df[qt] + 0.5) + 1.0)
            f = tf.get(qt, 0)
            denom = f + self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []
        scored: List[Tuple[float, int]] = []
        for i in range(len(self.tokenized)):
            s = self._bm25_score(q_tokens, i)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        results = []
        for s, i in scored[:top_k]:
            results.append({
                "section": self.chunks[i]["section"],
                "text": self.chunks[i]["text"],
                "score": round(s, 4),
            })
        return results

    def build_context(self, query: str, top_k: int = 3) -> str:
        results = self.retrieve(query, top_k)
        if not results:
            return "No relevant context found."
        parts = []
        for r in results:
            parts.append(f"[{r['section']}] (score {r['score']})\n{r['text']}")
        return "\n\n".join(parts)


# =============================================================================
# AutoSwitchLLM — dual-provider with failover
# =============================================================================
class AutoSwitchLLM:
    def __init__(self) -> None:
        self.gemini_client = None
        self.groq_client = None
        self._init_gemini()
        self._init_groq()

    def _init_gemini(self) -> None:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return
        try:
            from google import genai
            self.gemini_client = genai.Client(api_key=key)
        except Exception:
            pass

    def _init_groq(self) -> None:
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            return
        try:
            from groq import Groq
            self.groq_client = Groq(api_key=key)
        except Exception:
            pass

    def _call_gemini(self, model: str, messages: List[Dict[str, str]]) -> str:
        contents = "\n\n".join(
            f"{m['role']}: {m['content']}" for m in messages
        )
        resp = self.gemini_client.models.generate_content(
            model=model, contents=contents
        )
        return resp.text if hasattr(resp, "text") else str(resp)

    def _call_groq(self, model: str, messages: List[Dict[str, str]]) -> str:
        resp = self.groq_client.chat.completions.create(
            model=model, messages=messages
        )
        return resp.choices[0].message.content or ""

    def chat(
        self,
        user_msg: str,
        system_prompt: str,
        history: List[Dict[str, str]],
        mode: str,
    ) -> Tuple[str, str, str]:
        """Return (answer, provider, model_used). Raises on total failure."""
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_msg})

        if mode == "Gemini Only":
            return self._call_gemini(GEMINI_MODELS[0], messages), "Gemini", GEMINI_MODELS[0]
        if mode == "Groq Only":
            return self._call_groq(GROQ_MODELS[0], messages), "Groq", GROQ_MODELS[0]

        if mode == "Auto (Gemini -> Groq)":
            order = [("gemini", GEMINI_MODELS[0]), ("gemini", GEMINI_MODELS[1]),
                     ("groq", GROQ_MODELS[0]), ("groq", GROQ_MODELS[1])]
        else:  # Auto (Groq -> Gemini)
            order = [("groq", GROQ_MODELS[0]), ("groq", GROQ_MODELS[1]),
                     ("gemini", GEMINI_MODELS[0]), ("gemini", GEMINI_MODELS[1])]

        last_err = None
        for provider, model in order:
            try:
                if provider == "gemini" and self.gemini_client:
                    return self._call_gemini(model, messages), "Gemini", model
                if provider == "groq" and self.groq_client:
                    return self._call_groq(model, messages), "Groq", model
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"All providers failed. Last error: {last_err}")


# =============================================================================
# Chat engine — ties retriever + LLM
# =============================================================================
class ChatEngine:
    def __init__(self, kb_path: str = KB_PATH) -> None:
        self.retriever = RAGRetriever(kb_path)
        self.llm = AutoSwitchLLM()
        self.history: List[Dict[str, str]] = []
        self.max_history: int = 8

    def ask(self, user_msg: str, mode: str) -> Dict[str, object]:
        start = time.perf_counter()
        context = self.retriever.build_context(user_msg, top_k=3)
        sources = [r["section"] for r in self.retriever.retrieve(user_msg, top_k=3)]
        prompt = SYSTEM_PROMPT.format(context=context)
        answer, provider, model = self.llm.chat(
            user_msg, prompt, self.history[-self.max_history:], mode
        )
        latency = (time.perf_counter() - start) * 1000
        self.history.append({"role": "user", "content": user_msg})
        self.history.append({"role": "assistant", "content": answer})
        return {
            "answer": answer,
            "provider": provider,
            "model": model,
            "latency_ms": round(latency, 0),
            "sources": sources,
            "context": context,
        }


# =============================================================================
# CLI mode
# =============================================================================
def run_cli() -> None:
    print("CS Technologies Chatbot — CLI mode (type 'quit' to exit)\n")
    engine = ChatEngine()
    mode = ROUTING_MODES[0]
    print("Routing modes:")
    for i, m in enumerate(ROUTING_MODES):
        print(f"  {i + 1}. {m}")
    try:
        choice = int(input(f"Select mode [1-{len(ROUTING_MODES)}] (default 1): ").strip() or "1")
        mode = ROUTING_MODES[choice - 1]
    except (ValueError, IndexError):
        pass
    print(f"Using: {mode}\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Goodbye!")
            break
        if not user_input:
            continue
        try:
            result = engine.ask(user_input, mode)
        except Exception as e:
            print(f"[Error] {e}\n")
            continue
        print(f"\nBot: {result['answer']}")
        print(f"[{result['provider']} / {result['model']} | "
              f"{result['latency_ms']:.0f} ms | sources: {', '.join(result['sources']) or 'none'}]\n")


# =============================================================================
# Tkinter GUI
# =============================================================================
def run_gui() -> None:
    import tkinter as tk
    from tkinter import ttk, messagebox

    engine = ChatEngine()

    root = tk.Tk()
    root.title("CS Technologies — RAG Chatbot")
    root.geometry("900x650")
    root.configure(padx=12, pady=12)

    # --- Top controls ---
    top = ttk.Frame(root)
    top.pack(fill=tk.X, pady=(0, 8))

    ttk.Label(top, text="Routing:").pack(side=tk.LEFT)
    mode_var = tk.StringVar(value=ROUTING_MODES[0])
    ttk.Combobox(
        top, textvariable=mode_var, values=ROUTING_MODES,
        state="readonly", width=24,
    ).pack(side=tk.LEFT, padx=(6, 16))

    show_ctx_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(top, text="Show RAG Context", variable=show_ctx_var,
                    command=lambda: _toggle_ctx()).pack(side=tk.LEFT)

    def _toggle_ctx() -> None:
        if show_ctx_var.get():
            ctx_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        else:
            ctx_frame.pack_forget()

    # --- Chat area ---
    chat_frame = ttk.Frame(root)
    chat_frame.pack(fill=tk.BOTH, expand=True)

    chat_text = tk.Text(chat_frame, wrap=tk.WORD, state=tk.DISABLED,
                        font=("Segoe UI", 10), padx=8, pady=8)
    chat_scroll = ttk.Scrollbar(chat_frame, command=chat_text.yview)
    chat_text.configure(yscrollcommand=chat_scroll.set)
    chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # --- Context inspector ---
    ctx_frame = ttk.LabelFrame(root, text="RAG Context Inspector")
    ctx_text = tk.Text(ctx_frame, wrap=tk.WORD, state=tk.DISABLED,
                       font=("Consolas", 9), height=8, padx=6, pady=6)
    ctx_scroll = ttk.Scrollbar(ctx_frame, command=ctx_text.yview)
    ctx_text.configure(yscrollcommand=ctx_scroll.set)
    ctx_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    ctx_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # --- Status bar ---
    status_var = tk.StringVar(value="Ready")
    ttk.Label(root, textvariable=status_var, foreground="gray").pack(
        anchor=tk.W, pady=(6, 4)
    )

    # --- Input ---
    input_frame = ttk.Frame(root)
    input_frame.pack(fill=tk.X, pady=(4, 0))
    entry = tk.Entry(input_frame, font=("Segoe UI", 10))
    entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
    send_btn = ttk.Button(input_frame, text="Send", command=lambda: _on_send())
    send_btn.pack(side=tk.RIGHT)
    root.bind("<Return>", lambda e: _on_send())

    def _append(text: str, tag: Optional[str] = None) -> None:
        chat_text.config(state=tk.NORMAL)
        if tag:
            chat_text.insert(tk.END, text, tag)
        else:
            chat_text.insert(tk.END, text)
        chat_text.config(state=tk.DISABLED)
        chat_text.see(tk.END)

    chat_text.tag_config("user", foreground="#2563eb", font=("Segoe UI", 10, "bold"))
    chat_text.tag_config("bot", foreground="#111827")
    chat_text.tag_config("meta", foreground="#6b7280", font=("Segoe UI", 8))

    def _on_send() -> None:
        msg = entry.get().strip()
        if not msg:
            return
        entry.delete(0, tk.END)
        _append(f"You: {msg}\n\n", "user")
        send_btn.config(state=tk.DISABLED)
        status_var.set("Thinking…")
        threading.Thread(target=_worker, args=(msg,), daemon=True).start()

    def _worker(msg: str) -> None:
        try:
            result = engine.ask(msg, mode_var.get())
        except Exception as e:
            root.after(0, _on_error, str(e))
            return
        root.after(0, _on_done, result)

    def _on_done(result: Dict[str, object]) -> None:
        _append(f"Bot: {result['answer']}\n\n", "bot")
        meta = (f"[{result['provider']} / {result['model']} | "
                f"{result['latency_ms']:.0f} ms | "
                f"sources: {', '.join(result['sources']) or 'none'}]\n\n")
        _append(meta, "meta")
        status_var.set(
            f"Provider: {result['provider']} | Model: {result['model']} | "
            f"Latency: {result['latency_ms']:.0f} ms | "
            f"Sources: {', '.join(result['sources']) or 'none'}"
        )
        if show_ctx_var.get():
            ctx_text.config(state=tk.NORMAL)
            ctx_text.delete("1.0", tk.END)
            ctx_text.insert("1.0", result["context"])
            ctx_text.config(state=tk.DISABLED)
        send_btn.config(state=tk.NORMAL)

    def _on_error(err: str) -> None:
        _append(f"[Error] {err}\n\n", "meta")
        status_var.set(f"Error: {err}")
        send_btn.config(state=tk.NORMAL)

    _append("Welcome to the CS Technologies chatbot! Ask me about courses, "
            "instructors, fees, schedule, or contact details.\n\n", "bot")
    root.mainloop()


# =============================================================================
# Entry point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="CS Technologies RAG Chatbot")
    parser.add_argument("--cli", action="store_true", help="Run in terminal mode")
    args = parser.parse_args()
    if args.cli:
        run_cli()
    else:
        run_gui()


if __name__ == "__main__":
    main()