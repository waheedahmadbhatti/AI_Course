"""
search_agent.py — General-purpose web-search agent built on LangChain.

Features
--------
- DuckDuckGoSearchResults wrapped as a @tool (web_search) with error handling.
- The agent answers timeless questions directly and automatically calls
  web_search whenever current/live information is needed, citing source URLs.
- Uses langchain.agents.create_agent with:
    * ChatGoogleGenerativeAI  -> gemini-4-hydrogen, gemini-3.8-flash
    * ChatGroq                -> openai/gpt-oss-120b, llama-3.3-70b-versatile
- Provider routing modes with failover:
    * Auto (Gemini -> Groq)
    * Auto (Groq  -> Gemini)
    * Gemini Only
    * Groq Only
- Short conversation history (rolling window).
- Tkinter GUI: routing dropdown, background threading, toggleable
  "Show Search Trace" panel (queries + results), provider/latency/search
  status per turn.
- `--cli` flag for terminal mode.

Usage
-----
    python search_agent.py            # launches Tkinter GUI
    python search_agent.py --cli      # terminal/CLI mode

Requires a .env file with:
    GEMINI_API_KEY=...
    GROQ_API_KEY=...
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

# LangChain imports
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchResults


# -----------------------------------------------------------------------------
# Model registries
# -----------------------------------------------------------------------------
GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash"]
GROQ_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]

ROUTING_MODES = [
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
]

SYSTEM_PROMPT = (
    "You are a helpful general-purpose research assistant with web-search capability.\n\n"
    "Rules:\n"
    "1. For timeless/factual questions you already know (math, definitions, general "
    "knowledge, coding concepts, etc.), answer directly and concisely WITHOUT calling "
    "web_search.\n"
    "2. Whenever the question needs CURRENT or LIVE information (news, weather, prices, "
    "recent events, latest releases, live stats, today's date, etc.), automatically call "
    "the web_search tool to fetch up-to-date results, then synthesize the answer.\n"
    "3. When you use web_search, ALWAYS cite the source URLs returned by the tool at the "
    "end of your answer under a 'Sources:' section, formatted as a bulleted list of links.\n"
    "4. If web_search fails or returns no useful results, say so explicitly and answer "
    "from your own knowledge if possible.\n"
    "5. Keep answers focused and well-structured."
)

# Rolling history window (in user/assistant turns)
MAX_HISTORY_TURNS = 6


# -----------------------------------------------------------------------------
# Search-trace callback handler
# -----------------------------------------------------------------------------
class SearchTraceCollector(BaseCallbackHandler):
    """Captures every web_search invocation (query + results) for the UI trace panel."""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []
        self.search_performed = False

    def reset(self) -> None:
        self.events = []
        self.search_performed = False

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: Any, **kwargs: Any
    ) -> None:
        name = serialized.get("name", "")
        if name == "web_search":
            query = input_str if isinstance(input_str, str) else str(input_str)
            self.events.append({"tool": name, "query": query, "result": None})
            self.search_performed = True

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if self.events and self.events[-1]["result"] is None:
            self.events[-1]["result"] = str(output)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        if self.events:
            self.events[-1]["result"] = f"[ERROR] {error}"


# -----------------------------------------------------------------------------
# Tool: web_search
# -----------------------------------------------------------------------------
def _make_web_search_tool():
    """Build the web_search @tool with error handling around DuckDuckGo."""

    @tool("web_search")
    def web_search(query: str) -> str:
        """Search the web (DuckDuckGo) for current/live information.

        Args:
            query: A concise search query string.

        Returns:
            A string of search results (title, snippet, source URL per result),
            or an error message if the search fails.
        """
        try:
            searcher = DuckDuckGoSearchResults(max_results=5, verbose=False)
            results = searcher.invoke(query)
            if not results or not str(results).strip():
                return f"No results found for: {query}"
            return str(results)
        except Exception as exc:  # noqa: BLE001
            return f"web_search failed for query '{query}': {exc}"

    return web_search


WEB_SEARCH_TOOL = _make_web_search_tool()


# -----------------------------------------------------------------------------
# Provider / model construction
# -----------------------------------------------------------------------------
def _build_gemini_model(model_id: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_id,
        temperature=0.3,
        max_retries=1,
    )


def _build_groq_model(model_id: str) -> ChatGroq:
    return ChatGroq(
        model=model_id,
        temperature=0.3,
        max_retries=1,
    )


def _gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "").strip()


def build_model_chain(routing: str) -> List[Tuple[str, Any]]:
    """Return an ordered list of (label, model) candidates to try with failover."""
    chain: List[Tuple[str, Any]] = []
    gkey = _gemini_key()
    rkey = _groq_key()

    def gemini_candidates() -> List[Tuple[str, Any]]:
        if not gkey:
            return []
        out = []
        for m in GEMINI_MODELS:
            try:
                out.append((f"Gemini/{m}", _build_gemini_model(m)))
            except Exception:
                pass
        return out

    def groq_candidates() -> List[Tuple[str, Any]]:
        if not rkey:
            return []
        out = []
        for m in GROQ_MODELS:
            try:
                out.append((f"Groq/{m}", _build_groq_model(m)))
            except Exception:
                pass
        return out

    if routing == "Auto (Gemini -> Groq)":
        chain = gemini_candidates() + groq_candidates()
    elif routing == "Auto (Groq -> Gemini)":
        chain = groq_candidates() + gemini_candidates()
    elif routing == "Gemini Only":
        chain = gemini_candidates()
    elif routing == "Groq Only":
        chain = groq_candidates()
    else:
        chain = gemini_candidates() + groq_candidates()

    return chain


# -----------------------------------------------------------------------------
# Agent invocation with failover
# -----------------------------------------------------------------------------
def run_agent(
    user_query: str,
    history: List[Dict[str, str]],
    routing: str,
    trace: SearchTraceCollector,
) -> Dict[str, Any]:
    """Run the search agent with provider failover.

    Returns a dict with keys:
        answer   : str            final answer text
        provider : str            label of the provider that succeeded
        latency  : float          milliseconds
        used_search : bool        whether web_search was called
        error    : Optional[str]  error message if all providers failed
    """
    chain = build_model_chain(routing)
    if not chain:
        return {
            "answer": "",
            "provider": "none",
            "latency": 0.0,
            "used_search": False,
            "error": "No providers available. Check GEMINI_API_KEY / GROQ_API_KEY in .env",
        }

    # Build the message list: system + short history + new user query
    messages: List[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
    recent = history[-(MAX_HISTORY_TURNS * 2):] if history else []
    for m in recent:
        if m["role"] == "user":
            messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            messages.append(AIMessage(content=m["content"]))
    messages.append(HumanMessage(content=user_query))

    last_error: Optional[str] = None
    for label, model in chain:
        trace.reset()
        start = time.perf_counter()
        try:
            agent = create_agent(
                model=model,
                tools=[WEB_SEARCH_TOOL],
            )
            result = agent.invoke(
                {"messages": messages},
                config={"callbacks": [trace]},
            )
            latency = (time.perf_counter() - start) * 1000.0
            answer_text = _extract_answer(result)
            if not answer_text.strip():
                raise RuntimeError("Empty response from model.")
            return {
                "answer": answer_text,
                "provider": label,
                "latency": latency,
                "used_search": trace.search_performed,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            latency = (time.perf_counter() - start) * 1000.0
            last_error = f"{label}: {exc}"
            continue

    return {
        "answer": "",
        "provider": "none",
        "latency": 0.0,
        "used_search": False,
        "error": f"All providers failed. Last error: {last_error}",
    }


def _extract_answer(result: Any) -> str:
    """Pull the final AI text out of the agent invoke() result."""
    if isinstance(result, dict) and "messages" in result:
        msgs = result["messages"]
        for m in reversed(msgs):
            content = getattr(m, "content", None)
            if content and isinstance(content, str) and content.strip():
                # Skip tool-call messages that have empty content
                if getattr(m, "tool_calls", None):
                    continue
                return content
        # Fallback: last message content regardless
        if msgs:
            return getattr(msgs[-1], "content", "") or ""
    if isinstance(result, str):
        return result
    return str(result)


# -----------------------------------------------------------------------------
# CLI mode
# -----------------------------------------------------------------------------
def cli_mode() -> None:
    print("=" * 72)
    print("  Web Search Agent  (LangChain + Gemini/Groq failover)")
    print("=" * 72)
    print("Providers available:")
    if _gemini_key():
        print(f"  - Gemini: {', '.join(GEMINI_MODELS)}")
    else:
        print("  - Gemini: (no GEMINI_API_KEY in .env)")
    if _groq_key():
        print(f"  - Groq:   {', '.join(GROQ_MODELS)}")
    else:
        print("  - Groq:   (no GROQ_API_KEY in .env)")
    print()

    routing = "Auto (Gemini -> Groq)"
    print(f"Routing: {routing}")
    print(f"Type 'exit' or 'quit' to leave. Type 'routing <mode>' to change routing.")
    print()

    history: List[Dict[str, str]] = []
    trace = SearchTraceCollector()

    while True:
        try:
            user_query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit"}:
            break
        if user_query.lower().startswith("routing "):
            new_mode = user_query[len("routing "):].strip()
            if new_mode in ROUTING_MODES:
                routing = new_mode
                print(f"Routing set to: {routing}")
            else:
                print(f"Unknown routing. Choices: {ROUTING_MODES}")
            continue

        print("Agent> ", end="", flush=True)
        out = run_agent(user_query, history, routing, trace)
        if out["error"]:
            print(f"[ERROR] {out['error']}")
            continue
        print(out["answer"])
        print(
            f"\n[provider={out['provider']}  "
            f"latency={out['latency']:.0f}ms  "
            f"search={'yes' if out['used_search'] else 'no'}]"
        )
        if out["used_search"] and trace.events:
            print("--- search trace ---")
            for ev in trace.events:
                print(f"  query : {ev['query']}")
                res = ev["result"] or ""
                preview = res if len(res) <= 400 else res[:400] + " ..."
                print(f"  result: {preview}")
            print("--------------------")
        print()
        history.append({"role": "user", "content": user_query})
        history.append({"role": "assistant", "content": out["answer"]})


# -----------------------------------------------------------------------------
# Tkinter GUI
# -----------------------------------------------------------------------------
class SearchAgentApp:
    """Tkinter GUI for the web-search agent with threaded execution."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Web Search Agent — LangChain (Gemini/Groq)")
        root.geometry("900x720")
        root.configure(padx=14, pady=14)

        self.history: List[Dict[str, str]] = []
        self.trace = SearchTraceCollector()
        self.routing_var = tk.StringVar(value="Auto (Gemini -> Groq)")
        self.show_trace_var = tk.BooleanVar(value=True)
        self._busy = False

        self._build_ui()
        self._refresh_provider_status()

    # ---- UI construction --------------------------------------------------
    def _build_ui(self) -> None:
        top = ttk.Frame(self.root)
        top.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(top, text="Routing:").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        ttk.Combobox(
            top, textvariable=self.routing_var, values=ROUTING_MODES,
            state="readonly", width=22,
        ).grid(row=0, column=1, sticky=tk.W)
        self.routing_var.trace_add("write", lambda *_: self._refresh_provider_status())

        ttk.Checkbutton(
            top, text="Show Search Trace", variable=self.show_trace_var,
        ).grid(row=0, column=2, padx=(16, 0))

        self.provider_status_var = tk.StringVar(value="")
        ttk.Label(
            top, textvariable=self.provider_status_var, foreground="gray",
        ).grid(row=0, column=3, padx=(16, 0), sticky=tk.W)

        # Chat display
        ttk.Label(self.root, text="Conversation:").pack(anchor=tk.W)
        self.chat_text = tk.Text(
            self.root, height=18, wrap=tk.WORD, state=tk.DISABLED,
        )
        self.chat_text.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.chat_text.tag_configure("user", foreground="#1a5fb4", spacing3=4)
        self.chat_text.tag_configure("assistant", foreground="#1d6b1d", spacing3=4)
        self.chat_text.tag_configure("meta", foreground="gray", font=("TkDefaultFont", 8, "italic"))

        # Search trace panel
        ttk.Label(self.root, text="Search Trace:").pack(anchor=tk.W)
        self.trace_text = tk.Text(
            self.root, height=8, wrap=tk.WORD, state=tk.DISABLED,
        )
        self.trace_text.pack(fill=tk.BOTH, pady=(0, 6))
        self._apply_trace_visibility()

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        self.latency_var = tk.StringVar(value="")
        status_frm = ttk.Frame(self.root)
        status_frm.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(status_frm, textvariable=self.status_var, foreground="gray").pack(side=tk.LEFT)
        ttk.Label(status_frm, textvariable=self.latency_var, foreground="gray").pack(side=tk.RIGHT)

        # Input row
        input_frm = ttk.Frame(self.root)
        input_frm.pack(fill=tk.X)
        self.input_entry = ttk.Entry(input_frm)
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.input_entry.bind("<Return>", lambda *_: self._on_send())
        self.send_btn = ttk.Button(input_frm, text="Send", command=self._on_send)
        self.send_btn.pack(side=tk.LEFT)
        self.clear_btn = ttk.Button(input_frm, text="Clear", command=self._on_clear)
        self.clear_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.show_trace_var.trace_add("write", lambda *_: self._apply_trace_visibility())

    def _apply_trace_visibility(self) -> None:
        if self.show_trace_var.get():
            self.trace_text.pack(fill=tk.BOTH, pady=(0, 6))
        else:
            self.trace_text.pack_forget()

    def _refresh_provider_status(self) -> None:
        g = "yes" if _gemini_key() else "no"
        r = "yes" if _groq_key() else "no"
        self.provider_status_var.set(f"Gemini key:{g}  Groq key:{r}")

    # ---- Chat helpers -----------------------------------------------------
    def _append_chat(self, text: str, tag: str = "") -> None:
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.insert(tk.END, text + "\n", tag or ())
        self.chat_text.see(tk.END)
        self.chat_text.config(state=tk.DISABLED)

    def _set_trace(self, text: str) -> None:
        self.trace_text.config(state=tk.NORMAL)
        self.trace_text.delete("1.0", tk.END)
        if text:
            self.trace_text.insert("1.0", text)
        self.trace_text.config(state=tk.DISABLED)

    # ---- Actions ----------------------------------------------------------
    def _on_clear(self) -> None:
        if self._busy:
            return
        self.history.clear()
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.config(state=tk.DISABLED)
        self._set_trace("")
        self.status_var.set("Ready")
        self.latency_var.set("")

    def _on_send(self) -> None:
        if self._busy:
            return
        query = self.input_entry.get().strip()
        if not query:
            return
        self.input_entry.delete(0, tk.END)
        self._append_chat(f"You: {query}", "user")
        self._busy = True
        self.send_btn.config(state=tk.DISABLED)
        self.status_var.set("Working …")
        self.latency_var.set("")
        self._set_trace("")
        routing = self.routing_var.get()
        threading.Thread(
            target=self._worker, args=(query, routing), daemon=True
        ).start()

    def _worker(self, query: str, routing: str) -> None:
        out = run_agent(query, self.history, routing, self.trace)
        # Build trace text
        trace_lines: List[str] = []
        if out["used_search"] and self.trace.events:
            for ev in self.trace.events:
                trace_lines.append(f"query : {ev['query']}")
                res = ev["result"] or "(no result)"
                trace_lines.append(f"result: {res}")
                trace_lines.append("-" * 60)
        trace_text = "\n".join(trace_lines)
        self.root.after(0, self._on_done, query, out, trace_text)

    def _on_done(self, query: str, out: Dict[str, Any], trace_text: str) -> None:
        self._busy = False
        self.send_btn.config(state=tk.NORMAL)
        if out["error"]:
            self._append_chat(f"[ERROR] {out['error']}", "meta")
            self.status_var.set("Error")
        else:
            self._append_chat(f"Agent: {out['answer']}", "assistant")
            self.history.append({"role": "user", "content": query})
            self.history.append({"role": "assistant", "content": out["answer"]})
            self.status_var.set(
                f"Done  (provider={out['provider']}, "
                f"search={'yes' if out['used_search'] else 'no'})"
            )
        self.latency_var.set(f"Latency: {out['latency']:.0f} ms")
        self._set_trace(trace_text)


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain web-search agent (Gemini/Groq).")
    parser.add_argument("--cli", action="store_true", help="Run in terminal/CLI mode.")
    args = parser.parse_args()

    if args.cli:
        cli_mode()
        return

    root = tk.Tk()
    SearchAgentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()