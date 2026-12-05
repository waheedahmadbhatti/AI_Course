"""
compiler_agent.py — LangChain Python code-execution and file-creation agent.

Features
--------
- Custom subprocess Python tool (run_python) — no langchain-experimental:
    * Executes Python 3 via subprocess.run([sys.executable, "-c", code], ...)
      inside the generated/ working directory with a 15-second timeout
      (TimeoutExpired handled gracefully).
    * Captures Exit Code, STDOUT, STDERR (safely truncated) and snapshots
      files before/after execution to report created/updated files.
- AutoSwitchCompilerAgent — dual-provider failover via
  langchain.agents.create_agent:
    * ChatGoogleGenerativeAI -> gemini-4-hydrogen, gemini-3.8-flash
    * ChatGroq               -> qwen/qwen3.8-27b, openai/gpt-oss-120b,
                               openai/gpt-oss-20b, llama-3.1-8b-instant
    * Routing: Auto (Gemini -> Groq), Auto (Groq -> Gemini),
      Gemini Only, Groq Only — plus short conversation history.
- Tkinter GUI (CompilerAgentApp): routing dropdown, background threading,
  toggleable "Show Code Trace" panel (executed code + subprocess outputs),
  optional "Confirm before run" dialog toggle, "Open Output Dir" button, and
  a status bar showing provider, model, latency, run count, changed files.
- `--cli` flag for terminal mode.

Usage
-----
    python compiler_agent.py            # launches Tkinter GUI
    python compiler_agent.py --cli      # terminal/CLI mode

Requires a .env file with:
    GEMINI_API_KEY=...
    GROQ_API_KEY=...
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


# -----------------------------------------------------------------------------
# Environment fix: httpx cannot parse bracketed IPv6 literals in NO_PROXY
# (e.g. "[::1]" -> "Invalid port: ':1]'"), which breaks ChatGroq construction.
# Strip bracketed entries before any httpx client is built.
# -----------------------------------------------------------------------------
def _sanitize_no_proxy_env() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if val and ("[" in val or "]" in val):
            parts = [p.strip() for p in val.split(",") if "[" not in p and "]" not in p]
            os.environ[key] = ",".join(parts)


_sanitize_no_proxy_env()


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash"]
GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]

ROUTING_MODES = [
    "Auto (Gemini -> Groq)",
    "Auto (Groq -> Gemini)",
    "Gemini Only",
    "Groq Only",
]

GENERATED_DIR = Path(__file__).resolve().parent / "generated"
TIMEOUT_SECONDS = 15
MAX_HISTORY_TURNS = 6
MAX_CODE_ATTEMPTS_HINT = 3

SYSTEM_PROMPT = (
    "You are a Python code-execution and file-creation agent.\n\n"
    "You have exactly one tool: run_python. It executes a complete Python 3 "
    "program via subprocess inside the working directory generated/ (15-second "
    "timeout) and returns a report with Exit Code, STDOUT, STDERR, and any "
    "created/updated files.\n\n"
    "Rules:\n"
    "1. Call run_python with ONLY one argument: {\"code\": \"...\"} — the complete "
    "Python program as a single string. Never pass any other argument.\n"
    "2. ALWAYS use print(...) to emit final results and file details — the tool "
    "only captures what is printed to STDOUT.\n"
    "3. The subprocess runs with generated/ as its CURRENT WORKING DIRECTORY. "
    "To create files, use bare relative paths (e.g. open('data.txt', 'w') — NOT "
    "'generated/data.txt'), then print each file's path, size, and a short "
    "content preview.\n"
    "4. SELF-CORRECT: if the report shows a non-zero Exit Code or STDERR, analyze "
    f"the error, fix the code, and call run_python again (at most "
    f"{MAX_CODE_ATTEMPTS_HINT} attempts per task).\n"
    "5. After a successful run, summarize the result, the exit code, and every "
    "created/updated file for the user.\n"
    "6. If execution is declined by the user, do NOT retry — explain and ask how "
    "to proceed.\n"
    "7. Keep programs self-contained: no interactive input(), standard library only."
)


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _truncate(text: Any, limit: int = 4000) -> str:
    """Safely truncate long output, keeping head and tail."""
    s = _as_text(text)
    if len(s) <= limit:
        return s
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(s) - limit
    return s[:head] + f"\n... [truncated {omitted} chars] ...\n" + s[-tail:]


def _snapshot_files() -> Dict[str, float]:
    """Map of relative posix path -> mtime for every file under generated/."""
    snap: Dict[str, float] = {}
    if GENERATED_DIR.is_dir():
        for p in GENERATED_DIR.rglob("*"):
            if p.is_file():
                try:
                    snap[p.relative_to(GENERATED_DIR).as_posix()] = p.stat().st_mtime
                except OSError:
                    pass
    return snap


def _diff_snapshots(
    before: Dict[str, float], after: Dict[str, float]
) -> Tuple[List[str], List[str]]:
    """Return (created, updated) file lists between two snapshots."""
    created = sorted(set(after) - set(before))
    updated = sorted(k for k in set(after) & set(before) if after[k] != before[k])
    return created, updated


def _extract_changed_files(report: str) -> List[str]:
    """Pull '+ path' / '~ path' entries out of an execution report."""
    changed: List[str] = []
    for line in report.splitlines():
        s = line.strip()
        if s.startswith("+ ") or s.startswith("~ "):
            changed.append(s[2:])
    return changed


# -----------------------------------------------------------------------------
# Confirmation gate (pluggable; GUI installs a main-thread dialog)
# -----------------------------------------------------------------------------
class ConfirmGate:
    """Pluggable confirmation hook invoked before each subprocess run."""

    def __init__(self) -> None:
        self._handler: Optional[Callable[[str], bool]] = None

    def set_handler(self, handler: Callable[[str], bool]) -> None:
        self._handler = handler

    def clear(self) -> None:
        self._handler = None

    def allow(self, code: str) -> bool:
        if self._handler is None:
            return True
        try:
            return bool(self._handler(code))
        except Exception:  # noqa: BLE001
            return False


CONFIRM_GATE = ConfirmGate()


# -----------------------------------------------------------------------------
# Code-trace callback handler
# -----------------------------------------------------------------------------
def _extract_tool_code(input_str: Any) -> str:
    """Pull the source code out of a tool-start input (dict, repr, or raw str)."""
    if isinstance(input_str, dict):
        return _as_text(input_str.get("code", input_str))
    s = _as_text(input_str)
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, dict) and "code" in parsed:
            return _as_text(parsed["code"])
    except (ValueError, SyntaxError):
        pass
    return s


def _extract_tool_output(output: Any) -> str:
    """Pull the text out of a tool-end output (ToolMessage or plain str)."""
    content = getattr(output, "content", None)
    return _as_text(content if content is not None else output)


class CodeTraceCollector(BaseCallbackHandler):
    """Captures every run_python invocation (code + subprocess output) for the UI."""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []
        self.run_count = 0
        self.changed_files: List[str] = []

    def reset(self) -> None:
        self.events = []
        self.run_count = 0
        self.changed_files = []

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: Any, **kwargs: Any
    ) -> None:
        if serialized.get("name") == "run_python":
            self.events.append({"code": _extract_tool_code(input_str), "output": None})
            self.run_count += 1

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if self.events and self.events[-1]["output"] is None:
            text = _extract_tool_output(output)
            self.events[-1]["output"] = text
            self.changed_files.extend(_extract_changed_files(text))

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        if self.events:
            self.events[-1]["output"] = f"[ERROR] {error}"


# -----------------------------------------------------------------------------
# Tool: run_python (custom subprocess executor — no langchain-experimental)
# -----------------------------------------------------------------------------
@tool("run_python")
def run_python(code: str) -> str:
    """Execute a complete Python 3 program and report the results.

    Runs the code via subprocess in the generated/ working directory with a
    15-second timeout. Returns Exit Code, STDOUT, STDERR, and a list of any
    created or updated files. Always print() your final results.

    Args:
        code: The complete Python 3 program source as a single string.

    Returns:
        A formatted execution report (exit code, stdout, stderr, file changes).
    """
    if not CONFIRM_GATE.allow(code):
        return "Execution declined by the user. Do not retry; ask how to proceed."

    try:
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        return f"Failed to create working directory {GENERATED_DIR}: {exc}"

    before = _snapshot_files()
    timed_out = False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            cwd=str(GENERATED_DIR),
        )
        exit_code = proc.returncode
        stdout = _truncate(proc.stdout)
        stderr = _truncate(proc.stderr)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = -1
        stdout = _truncate(exc.stdout)
        stderr = _truncate(exc.stderr) + (
            f"\n[Process timed out after {TIMEOUT_SECONDS} seconds and was killed.]"
        )
    except Exception as exc:  # noqa: BLE001
        return f"Failed to launch Python subprocess: {exc}"

    after = _snapshot_files()
    created, updated = _diff_snapshots(before, after)

    lines: List[str] = ["=== Python Execution Report ==="]
    lines.append(f"Exit Code: {exit_code}")
    if timed_out:
        lines.append(f"Status: TIMED OUT after {TIMEOUT_SECONDS} seconds")
    lines.append("--- STDOUT ---")
    lines.append(stdout if stdout.strip() else "(empty)")
    lines.append("--- STDERR ---")
    lines.append(stderr if stderr.strip() else "(empty)")
    lines.append("--- Files Created ---")
    lines.append("\n".join(f"+ {f}" for f in created) if created else "(none)")
    lines.append("--- Files Updated ---")
    lines.append("\n".join(f"~ {f}" for f in updated) if updated else "(none)")
    lines.append("=== End Report ===")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Provider / model construction
# -----------------------------------------------------------------------------
def _gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "").strip()


def _build_gemini_model(model_id: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model_id, temperature=0.2, max_retries=1)


def _build_groq_model(model_id: str) -> ChatGroq:
    return ChatGroq(model=model_id, temperature=0.2, max_retries=1)


def build_model_chain(routing: str) -> List[Tuple[str, str, Any]]:
    """Ordered list of (provider, model_id, llm) candidates to try with failover."""
    gkey, rkey = _gemini_key(), _groq_key()

    def gemini_candidates() -> List[Tuple[str, str, Any]]:
        if not gkey:
            return []
        out: List[Tuple[str, str, Any]] = []
        for m in GEMINI_MODELS:
            try:
                out.append(("Gemini", m, _build_gemini_model(m)))
            except Exception:  # noqa: BLE001
                pass
        return out

    def groq_candidates() -> List[Tuple[str, str, Any]]:
        if not rkey:
            return []
        out: List[Tuple[str, str, Any]] = []
        for m in GROQ_MODELS:
            try:
                out.append(("Groq", m, _build_groq_model(m)))
            except Exception:  # noqa: BLE001
                pass
        return out

    if routing == "Auto (Gemini -> Groq)":
        return gemini_candidates() + groq_candidates()
    if routing == "Auto (Groq -> Gemini)":
        return groq_candidates() + gemini_candidates()
    if routing == "Gemini Only":
        return gemini_candidates()
    if routing == "Groq Only":
        return groq_candidates()
    return gemini_candidates() + groq_candidates()


# -----------------------------------------------------------------------------
# AutoSwitchCompilerAgent
# -----------------------------------------------------------------------------
def _extract_answer(result: Any) -> str:
    """Pull the final AI text out of an agent invoke() result."""
    if isinstance(result, dict) and "messages" in result:
        msgs = result["messages"]
        for m in reversed(msgs):
            content = getattr(m, "content", None)
            if content and isinstance(content, str) and content.strip():
                if getattr(m, "tool_calls", None):
                    continue
                return content
        if msgs:
            return _as_text(getattr(msgs[-1], "content", ""))
    return _as_text(result)


class AutoSwitchCompilerAgent:
    """Dual-provider (Gemini/Groq) code-execution agent with failover."""

    def __init__(
        self,
        routing: str = "Auto (Gemini -> Groq)",
        max_history_turns: int = MAX_HISTORY_TURNS,
    ) -> None:
        self.routing = routing
        self.max_history_turns = max_history_turns
        self.history: List[Dict[str, str]] = []
        self.trace = CodeTraceCollector()
        self.total_runs = 0

    def _build_messages(self, user_query: str) -> List[Any]:
        messages: List[Any] = []
        recent = self.history[-(self.max_history_turns * 2):]
        for m in recent:
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["content"]))
            elif m["role"] == "assistant":
                messages.append(AIMessage(content=m["content"]))
        messages.append(HumanMessage(content=user_query))
        return messages

    def run(self, user_query: str) -> Dict[str, Any]:
        """Run the agent with provider failover.

        Returns a dict with keys:
            answer       : str            final answer text
            provider     : str            provider that succeeded ("Gemini"/"Groq")
            model        : str            model id that succeeded
            latency      : float          milliseconds
            run_count    : int            run_python executions this turn
            changed_files: List[str]     files created/updated this turn
            error        : Optional[str]  error if all providers failed
        """
        chain = build_model_chain(self.routing)
        if not chain:
            return {
                "answer": "",
                "provider": "none",
                "model": "none",
                "latency": 0.0,
                "run_count": 0,
                "changed_files": [],
                "error": (
                    "No providers available. "
                    "Check GEMINI_API_KEY / GROQ_API_KEY in .env"
                ),
            }

        messages = self._build_messages(user_query)
        last_error: Optional[str] = None

        for provider, model_id, llm in chain:
            self.trace.reset()
            start = time.perf_counter()
            try:
                agent = create_agent(
                    model=llm,
                    tools=[run_python],
                    system_prompt=SYSTEM_PROMPT,
                )
                result = agent.invoke(
                    {"messages": messages},
                    config={"callbacks": [self.trace]},
                )
                latency = (time.perf_counter() - start) * 1000.0
                answer_text = _extract_answer(result)
                if not answer_text.strip():
                    raise RuntimeError("Empty response from model.")
                self.total_runs += self.trace.run_count
                return {
                    "answer": answer_text,
                    "provider": provider,
                    "model": model_id,
                    "latency": latency,
                    "run_count": self.trace.run_count,
                    "changed_files": list(self.trace.changed_files),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                last_error = f"{provider}/{model_id}: {exc}"
                continue

        return {
            "answer": "",
            "provider": "none",
            "model": "none",
            "latency": 0.0,
            "run_count": 0,
            "changed_files": [],
            "error": f"All providers failed. Last error: {last_error}",
        }


# -----------------------------------------------------------------------------
# CLI mode
# -----------------------------------------------------------------------------
def _cli_confirm(code: str) -> bool:
    print("\n--- code to execute ---")
    print(_truncate(code, 1200))
    try:
        ans = input("Run this code? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in {"y", "yes"}


def cli_mode() -> None:
    print("=" * 72)
    print("  Compiler Agent  (LangChain + Gemini/Groq failover)")
    print("=" * 72)
    print(f"Working directory: {GENERATED_DIR}")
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
    print("Commands: 'exit'/'quit' | 'routing <mode>' | 'confirm on|off' | 'history'")
    print()

    agent = AutoSwitchCompilerAgent()
    confirm_on = False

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
                agent.routing = new_mode
                print(f"Routing set to: {agent.routing}")
            else:
                print(f"Unknown routing. Choices: {ROUTING_MODES}")
            continue
        if user_query.lower() in {"confirm on", "confirm off"}:
            confirm_on = user_query.lower() == "confirm on"
            CONFIRM_GATE.set_handler(_cli_confirm) if confirm_on else CONFIRM_GATE.clear()
            print(f"Confirm before run: {'ON' if confirm_on else 'OFF'}")
            continue
        if user_query.lower() == "history":
            for m in agent.history:
                print(f"  [{m['role']}] {m['content'][:100]}")
            continue

        print("Agent> ", end="", flush=True)
        out = agent.run(user_query)
        if out["error"]:
            print(f"[ERROR] {out['error']}")
            continue
        print(out["answer"])
        print(
            f"\n[provider={out['provider']}  model={out['model']}  "
            f"latency={out['latency']:.0f}ms  runs={out['run_count']}  "
            f"files={', '.join(out['changed_files']) or 'none'}]"
        )
        if agent.trace.events:
            print("--- code trace ---")
            for i, ev in enumerate(agent.trace.events, 1):
                print(f"  ({i}) code:")
                for ln in _truncate(ev["code"], 800).splitlines():
                    print(f"      {ln}")
                print(f"  ({i}) output:")
                for ln in _truncate(ev["output"], 800).splitlines():
                    print(f"      {ln}")
            print("------------------")
        print()
        agent.history.append({"role": "user", "content": user_query})
        agent.history.append({"role": "assistant", "content": out["answer"]})


# -----------------------------------------------------------------------------
# Tkinter GUI
# -----------------------------------------------------------------------------
class CompilerAgentApp:
    """Tkinter GUI for the compiler agent with threaded execution."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Compiler Agent — LangChain (Gemini/Groq)")
        root.geometry("960x760")
        root.configure(padx=14, pady=14)

        self.agent = AutoSwitchCompilerAgent()
        self.routing_var = tk.StringVar(value="Auto (Gemini -> Groq)")
        self.show_trace_var = tk.BooleanVar(value=True)
        self.confirm_var = tk.BooleanVar(value=False)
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
            top, text="Confirm before run", variable=self.confirm_var,
            command=self._on_confirm_toggle,
        ).grid(row=0, column=2, padx=(16, 0))

        ttk.Checkbutton(
            top, text="Show Code Trace", variable=self.show_trace_var,
        ).grid(row=0, column=3, padx=(12, 0))
        self.show_trace_var.trace_add("write", lambda *_: self._apply_trace_visibility())

        ttk.Button(
            top, text="Open Output Dir", command=self._on_open_dir,
        ).grid(row=0, column=4, padx=(12, 0))

        self.provider_status_var = tk.StringVar(value="")
        ttk.Label(
            top, textvariable=self.provider_status_var, foreground="gray",
        ).grid(row=0, column=5, padx=(16, 0), sticky=tk.W)

        # Chat display
        ttk.Label(self.root, text="Conversation:").pack(anchor=tk.W)
        self.chat_text = tk.Text(self.root, height=16, wrap=tk.WORD, state=tk.DISABLED)
        self.chat_text.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.chat_text.tag_configure("user", foreground="#1a5fb4", spacing3=4)
        self.chat_text.tag_configure("assistant", foreground="#1d6b1d", spacing3=4)
        self.chat_text.tag_configure("meta", foreground="gray",
                                     font=("TkDefaultFont", 8, "italic"))

        # Code trace panel
        ttk.Label(self.root, text="Code Trace:").pack(anchor=tk.W)
        self.trace_text = tk.Text(self.root, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self._apply_trace_visibility()

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        self.latency_var = tk.StringVar(value="")
        status_frm = ttk.Frame(self.root)
        status_frm.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(status_frm, textvariable=self.status_var, foreground="gray").pack(
            side=tk.LEFT
        )
        ttk.Label(status_frm, textvariable=self.latency_var, foreground="gray").pack(
            side=tk.RIGHT
        )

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

    # ---- Confirmation (main-thread dialog via ConfirmGate) -----------------
    def _on_confirm_toggle(self) -> None:
        if self.confirm_var.get():
            CONFIRM_GATE.set_handler(self._confirm_dialog)
        else:
            CONFIRM_GATE.clear()

    def _confirm_dialog(self, code: str) -> bool:
        """Show a yes/no dialog on the main thread; block the worker until done."""
        preview = _truncate(code, 1200)
        event = threading.Event()
        result = [False]

        def _show() -> None:
            result[0] = messagebox.askyesno(
                "Confirm code execution",
                f"Run this Python code in generated/?\n\n{preview}\n\nProceed?",
            )
            event.set()

        self.root.after(0, _show)
        event.wait(timeout=300)
        return result[0]

    # ---- Actions ----------------------------------------------------------
    def _on_open_dir(self) -> None:
        try:
            GENERATED_DIR.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(GENERATED_DIR))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(GENERATED_DIR)])
            else:
                subprocess.Popen(["xdg-open", str(GENERATED_DIR)])
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", f"Could not open output dir:\n{exc}")

    def _on_clear(self) -> None:
        if self._busy:
            return
        self.agent.history.clear()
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
        self.agent.routing = self.routing_var.get()
        threading.Thread(target=self._worker, args=(query,), daemon=True).start()

    def _worker(self, query: str) -> None:
        out = self.agent.run(query)
        trace_lines: List[str] = []
        for i, ev in enumerate(self.agent.trace.events, 1):
            trace_lines.append(f"--- run {i}: code ---")
            trace_lines.append(_truncate(ev["code"], 2500))
            trace_lines.append(f"--- run {i}: output ---")
            trace_lines.append(_truncate(ev["output"], 2500))
            trace_lines.append("=" * 60)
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
            self.agent.history.append({"role": "user", "content": query})
            self.agent.history.append({"role": "assistant", "content": out["answer"]})
            self.status_var.set(
                f"provider={out['provider']}  model={out['model']}  "
                f"runs={out['run_count']} (total {self.agent.total_runs})"
            )
        files = ", ".join(out["changed_files"]) or "none"
        self.latency_var.set(f"latency={out['latency']:.0f} ms  files: {files}")
        self._set_trace(trace_text)


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain Python code-execution agent (Gemini/Groq)."
    )
    parser.add_argument("--cli", action="store_true", help="Run in terminal/CLI mode.")
    args = parser.parse_args()

    if args.cli:
        cli_mode()
        return

    root = tk.Tk()
    CompilerAgentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()