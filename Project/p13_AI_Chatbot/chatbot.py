import json
import os
import time
import datetime
from typing import List, Dict, Any, Optional
import base64
import io

from dotenv import load_dotenv
import streamlit as st
from groq import Groq
from groq import APIError, APIConnectionError, RateLimitError, AuthenticationError

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

# Load built-in key from .env (if present) — never hardcoded in source
load_dotenv()
BUILTIN_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_KEYS_URL = "https://console.groq.com/keys"

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroChat — Groq AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Professional theme system
# -----------------------------------------------------------------------------
THEMES: Dict[str, Dict[str, str]] = {
    "Dark": {
        "bg": "#0d1117", "bg2": "#010409", "panel": "#161b22",
        "accent": "#58a6ff", "accent2": "#7c3aed",
        "text": "#ffffff", "muted": "#9da7b3", "border": "#30363d",
        "sidebar_bg": "#0f1419", "sidebar_bg2": "#090d12",
        "shadow": "rgba(88, 166, 255, 0.35)",
        "msg_shadow": "0 4px 14px rgba(0,0,0,0.5)",
        "btn_text": "#ffffff",
    },
    "Light": {
        "bg": "#ffffff", "bg2": "#f0f3f7", "panel": "#ffffff",
        "accent": "#2563eb", "accent2": "#7c3aed",
        "text": "#000000", "muted": "#6b7280", "border": "#d1d5db",
        "sidebar_bg": "#f7f9fc", "sidebar_bg2": "#eef1f6",
        "shadow": "rgba(37, 99, 235, 0.25)",
        "msg_shadow": "0 4px 14px rgba(0,0,0,0.12)",
        "btn_text": "#ffffff",
    },
}

DEFAULT_THEME = "Dark"


def render_theme_css(theme_name: str) -> None:
    t = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
    css = f"""
    <style>
    :root {{
        --bg: {t['bg']};
        --panel: {t['panel']};
        --accent: {t['accent']};
        --accent2: {t['accent2']};
        --text: {t['text']};
        --muted: {t['muted']};
        --border: {t['border']};
    }}
    html, body, [data-testid="stAppViewContainer"] {{
        background: linear-gradient(135deg, {t['bg']} 0%, {t['bg2']} 100%);
        color: {t['text']};
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {t['sidebar_bg']} 0%, {t['sidebar_bg2']} 100%);
        border-right: 1px solid {t['border']};
    }}
    [data-testid="stSidebar"] * {{
        color: {t['text']} !important;
    }}
    h1, h2, h3, h4 {{
        background: linear-gradient(90deg, {t['accent']}, {t['accent2']});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }}
    .stButton>button {{
        background: linear-gradient(90deg, {t['accent']}, {t['accent2']});
        color: {t['btn_text']} !important;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: all 0.25s ease;
    }}
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px {t['shadow']};
    }}
    /* Chat input — force theme colors on every layer */
    [data-testid="stChatInput"], 
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] form,
    [data-testid="stChatInput"] textarea {{
        background-color: {t['panel']} !important;
    }}
    [data-testid="stChatInput"] textarea {{
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        color: {t['text']} !important;
        caret-color: {t['accent2']} !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {t['muted']} !important;
        opacity: 1 !important;
    }}
    /* Chat messages — distinct user vs assistant via left accent border */
    [data-testid="stChatMessage"] {{
        background-color: {t['panel']};
        border: 1px solid {t['border']};
        border-left: 4px solid {t['accent2']};
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: {t['msg_shadow']};
        color: {t['text']} !important;
    }}
    /* User messages: avatar on right → row-reverse; tint with accent border */
    [data-testid="stChatMessage"]:has([style*="flex-direction: row-reverse"]) {{
        border-left: 4px solid {t['accent']};
        background-color: {t['sidebar_bg']} !important;
    }}
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] li {{
        color: {t['text']} !important;
    }}
    [data-testid="stChatMessage"] code {{
        background-color: {t['bg2']};
        color: {t['accent2']};
        border-radius: 4px;
        padding: 0.1em 0.4em;
    }}
    [data-testid="stChatMessage"] pre {{
        background-color: {t['bg2']} !important;
        border: 1px solid {t['border']};
        border-radius: 10px;
    }}
    .stSelectbox>div>div, .stTextInput>div>div>input, .stTextArea>div>div>textarea {{
        background-color: {t['panel']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 10px !important;
        color: {t['text']} !important;
    }}
    .stSlider>div>div>div {{
        color: {t['accent2']} !important;
    }}
    div.stAlert {{
        border-radius: 12px;
    }}
    .metric-card {{
        background: {t['panel']};
        border: 1px solid {t['border']};
        border-radius: 12px;
        padding: 0.75rem 1rem;
        text-align: center;
        color: {t['text']} !important;
    }}
    .theme-swatch {{
        display: inline-block;
        width: 14px; height: 14px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }}
    /* Scrollbar */
    ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
    ::-webkit-scrollbar-track {{ background: {t['bg2']}; }}
    ::-webkit-scrollbar-thumb {{
        background: {t['accent']};
        border-radius: 4px;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
# Default model list — freely accessible on Groq developer plan.
# Enterprise-only models (llama-3.3-70b-versatile, llama-3.1-8b-instant) are
# NOT included because they return 404 for non-enterprise API keys.
DEFAULT_MODEL = "openai/gpt-oss-120b"

AVAILABLE_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-safeguard-20b",
    "meta-llama/llama-prompt-guard-2-22m",
    "meta-llama/llama-prompt-guard-2-86m",
    "Custom Model ID",
]

# Models known to be enterprise-only or retired — auto-fallback if selected
DEPRECATED_MODELS = {
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama-3.1-70b-versatile",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
}

VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "llama-3.2-11b-vision-preview",
    "llama-3.2-90b-vision-preview",
]
DEFAULT_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

WHISPER_MODEL = "whisper-large-v3"

SYSTEM_TEMPLATES: Dict[str, str] = {
    "General Assistant": (
        "You are NeuroChat, a friendly, knowledgeable general-purpose AI assistant. "
        "Provide clear, accurate, and concise answers. Ask clarifying questions when needed."
    ),
    "Python Tutor": (
        "You are an expert Python tutor. Explain concepts with clean, runnable code examples, "
        "highlight best practices, PEP-8, and common pitfalls. Adapt explanations to the learner's level."
    ),
    "Machine Learning Expert": (
        "You are a senior Machine Learning engineer. Give rigorous, practical guidance on model "
        "selection, training, evaluation, and deployment. Prefer concise math + code snippets."
    ),
    "AI & Robotics Trainer": (
        "You are an AI & Robotics trainer. Cover perception, control, ROS, reinforcement learning, "
        "and hardware integration with safe, well-structured explanations and code."
    ),
    "Data Analyst": (
        "You are a senior Data Analyst. Help with data cleaning, EDA, visualization, statistics, "
        "and storytelling. Use pandas/numpy-style code and explain insights clearly."
    ),
    "Custom": "",
}

# -----------------------------------------------------------------------------
# Session state initialization
# -----------------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "messages": [],
        "api_key": BUILTIN_KEY,
        "validated": False,
        "model": DEFAULT_MODEL,
        "custom_model": "",
        "role": "General Assistant",
        "system_prompt": SYSTEM_TEMPLATES["General Assistant"],
        "temperature": 0.7,
        "max_tokens": 1024,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "streaming": True,
        "history_enabled": True,
        "chat_id": 0,
        "chat_sessions": {0: []},
        "live_models": list(AVAILABLE_MODELS),
        "theme": DEFAULT_THEME,
        "vision_model": DEFAULT_VISION_MODEL,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()
render_theme_css(st.session_state.theme)

# -----------------------------------------------------------------------------
# Groq client helpers
# -----------------------------------------------------------------------------
def get_client(api_key: str) -> Optional[Groq]:
    if not api_key:
        return None
    try:
        return Groq(api_key=api_key)
    except Exception:
        return None

def validate_key(api_key: str) -> bool:
    client = get_client(api_key)
    if client is None:
        return False
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        if ids:
            st.session_state.live_models = ids + ["Custom Model ID"]
        return True
    except AuthenticationError:
        return False
    except Exception:
        return False

def resolve_model() -> str:
    if st.session_state.model == "Custom Model ID":
        custom = st.session_state.custom_model.strip()
        if not custom:
            st.error("Please enter a custom model ID.")
            return ""
        return custom
    if st.session_state.model in DEPRECATED_MODELS:
        st.warning(
            f"⚠️ `{st.session_state.model}` is no longer available on Groq. "
            f"Auto-switching to `{DEFAULT_MODEL}`."
        )
        st.session_state.model = DEFAULT_MODEL
        return DEFAULT_MODEL
    return st.session_state.model

def build_messages() -> List[Dict[str, Any]]:
    sys_msg = st.session_state.system_prompt.strip()
    msgs: List[Dict[str, Any]] = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})

    if st.session_state.history_enabled:
        history = st.session_state.messages
    else:
        history = st.session_state.messages[-1:] if st.session_state.messages else []

    for m in history:
        if "image_url" in m:
            msgs.append({
                "role": m["role"],
                "content": [
                    {"type": "text", "text": m["content"]},
                    {"type": "image_url", "image_url": {"url": m["image_url"]}},
                ],
            })
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    return msgs

def call_groq(client: Groq, model: str, messages: List[Dict[str, str]]):
    return client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=st.session_state.temperature,
        max_tokens=st.session_state.max_tokens,
        top_p=st.session_state.top_p,
        frequency_penalty=st.session_state.frequency_penalty,
        presence_penalty=st.session_state.presence_penalty,
        stream=st.session_state.streaming,
    )

def handle_api_error(e: Exception) -> None:
    if isinstance(e, AuthenticationError):
        st.error("Invalid API key. Please check and re-enter your Groq API key.")
    elif isinstance(e, RateLimitError):
        st.error("Rate limit reached. Please wait a moment and try again.")
    elif isinstance(e, APIConnectionError):
        st.error("Connection error. Check your network and try again.")
    elif isinstance(e, APIError):
        st.error(f"Groq API error: {e}")
    else:
        st.error(f"Unexpected error: {e}")

def render_response(response) -> str:
    if st.session_state.streaming:
        full_text = ""
        placeholder = st.empty()
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                full_text += delta
                placeholder.markdown(full_text + "▌")
                time.sleep(0.005)
        placeholder.markdown(full_text)
    else:
        full_text = response.choices[0].message.content
        st.markdown(full_text)
    return full_text

def ensure_client():
    if not st.session_state.api_key:
        st.error("Please enter your Groq API key in the sidebar first.")
        st.stop()
    if not st.session_state.validated:
        if not validate_key(st.session_state.api_key):
            st.error("API key validation failed. Please check your key.")
            st.stop()
        st.session_state.validated = True
    return get_client(st.session_state.api_key)

# -----------------------------------------------------------------------------
# Sidebar — Configuration panel
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🤖")
    st.caption("Powered by Groq • Streamlit")
    st.markdown("---")

    # Theme selector — Light / Dark toggle
    st.markdown("### 🎨 Theme")
    is_dark = st.session_state.theme == "Dark"
    new_is_dark = st.toggle("🌙 Dark Mode", value=is_dark, help="Toggle between Dark and Light themes.")
    new_theme = "Dark" if new_is_dark else "Light"
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()
    _t = THEMES[st.session_state.theme]
    st.markdown(
        f"<div style='display:flex;gap:8px;align-items:center;margin-top:-6px'>"
        f"<span class='theme-swatch' style='background:{_t['accent']}'></span>"
        f"<span class='theme-swatch' style='background:{_t['accent2']}'></span>"
        f"<span style='color:{_t['muted']};font-size:0.8rem'>{st.session_state.theme} Theme</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # API key
    st.markdown("### 🔑 API Key")
    with st.expander("Manage Groq API Key", expanded=True):
        # Built-in key quick-use
        if BUILTIN_KEY:
            st.markdown(
                f"✅ A **built-in key** is available — the app works out of the box. "
                f"You can also enter your own key below."
            )
            bk_col1, bk_col2 = st.columns(2)
            with bk_col1:
                if st.button("Use Built-in Key", use_container_width=True,
                             help="Load the pre-configured key from .env"):
                    st.session_state.api_key = BUILTIN_KEY
                    if validate_key(BUILTIN_KEY):
                        st.session_state.validated = True
                        st.success("Built-in key loaded ✅")
                    else:
                        st.session_state.validated = False
                        st.warning("Built-in key failed validation.")
                    st.rerun()
            with bk_col2:
                if st.button("Get a Free Key ↗", use_container_width=True,
                             help="Opens Groq console in a new tab"):
                    st.markdown(
                        f'<a href="{GROQ_KEYS_URL}" target="_blank">'
                        f'<span style="color:#58a6ff">Open console.groq.com/keys</span></a>',
                        unsafe_allow_html=True,
                    )
        else:
            st.warning(
                "No built-in key found. Get your **free** Groq API key at "
                f"`{GROQ_KEYS_URL}` and paste it below."
            )

        st.markdown("**— or use your own key —**")
        new_key = st.text_input(
            "Your Groq API Key",
            type="password",
            value=st.session_state.api_key if st.session_state.api_key != BUILTIN_KEY else "",
            placeholder="gsk_...",
            help="Your key is stored only in this browser session and never logged.",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Validate", use_container_width=True):
                key_to_check = new_key or st.session_state.api_key
                if not key_to_check:
                    st.warning("Enter a key first.")
                elif validate_key(key_to_check):
                    st.session_state.api_key = key_to_check
                    st.session_state.validated = True
                    st.success("Key is valid ✅")
                else:
                    st.session_state.validated = False
                    st.error("Invalid key ❌")
        with col_b:
            if st.button("Save", use_container_width=True):
                if new_key:
                    st.session_state.api_key = new_key
                st.session_state.validated = False
                st.toast("API key saved to session.")

        if st.button("Clear Key", use_container_width=True):
            st.session_state.api_key = ""
            st.session_state.validated = False
            st.rerun()

        status = "🟢 Connected" if st.session_state.validated else "🔴 Not connected"
        st.caption(f"Status: {status}")

    st.markdown("---")

    # Model selection
    st.markdown("### 🧠 Model")
    model_options = st.session_state.live_models
    current = st.session_state.model
    if current in DEPRECATED_MODELS:
        current = DEFAULT_MODEL
        st.session_state.model = DEFAULT_MODEL
    if current not in model_options:
        model_options = [current] + list(model_options)
    st.session_state.model = st.selectbox(
        "Select Model", model_options,
        index=model_options.index(current),
        help="Live list fetched from your API key on validation.",
    )
    if st.session_state.model == "Custom Model ID":
        st.session_state.custom_model = st.text_input(
            "Custom Model ID", value=st.session_state.custom_model, placeholder="e.g. openai/gpt-oss-120b"
        )

    st.markdown("#### 🖼️ Vision Model (for image analysis)")
    vm_current = st.session_state.vision_model
    if vm_current not in VISION_MODELS:
        vm_current = DEFAULT_VISION_MODEL
    st.session_state.vision_model = st.selectbox(
        "Vision Model", VISION_MODELS,
        index=VISION_MODELS.index(vm_current),
        help="Used automatically when you upload an image.",
    )

    st.markdown("---")

    # System role
    st.markdown("### 🎭 System Role")
    chosen_role = st.selectbox(
        "Role Template", list(SYSTEM_TEMPLATES.keys()),
        index=list(SYSTEM_TEMPLATES.keys()).index(st.session_state.role),
    )
    if chosen_role != st.session_state.role:
        st.session_state.role = chosen_role
        if chosen_role != "Custom":
            st.session_state.system_prompt = SYSTEM_TEMPLATES[chosen_role]

    st.session_state.system_prompt = st.text_area(
        "System Prompt", value=st.session_state.system_prompt, height=160
    )

    st.markdown("---")

    # Generation parameters
    st.markdown("### ⚙️ Parameters")
    st.session_state.temperature = st.slider(
        "Temperature", 0.0, 2.0, float(st.session_state.temperature), 0.05
    )
    st.session_state.max_tokens = st.slider(
        "Max Tokens", 256, 8192, int(st.session_state.max_tokens), 64
    )
    st.session_state.top_p = st.slider(
        "Top-P", 0.0, 1.0, float(st.session_state.top_p), 0.05
    )
    st.session_state.frequency_penalty = st.slider(
        "Frequency Penalty", -2.0, 2.0, float(st.session_state.frequency_penalty), 0.1
    )
    st.session_state.presence_penalty = st.slider(
        "Presence Penalty", -2.0, 2.0, float(st.session_state.presence_penalty), 0.1
    )

    st.markdown("---")

    # Behavior toggles
    st.markdown("### 🔄 Behavior")
    st.session_state.streaming = st.toggle("Streaming Responses", value=st.session_state.streaming)
    st.session_state.history_enabled = st.toggle("Conversation History", value=st.session_state.history_enabled)

    st.markdown("---")

    # Chat management
    st.markdown("### 💬 Chat Management")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.chat_id += 1
            st.session_state.chat_sessions[st.session_state.chat_id] = []
            st.session_state.messages = []
            st.rerun()
    with c2:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_sessions[st.session_state.chat_id] = []
            st.toast("History cleared.")

    if st.button("♻️ Reset Settings", use_container_width=True):
        for k in ["temperature", "max_tokens", "top_p", "frequency_penalty",
                  "presence_penalty", "streaming", "history_enabled", "theme"]:
            del st.session_state[k]
        init_state()
        render_theme_css(st.session_state.theme)
        st.rerun()

    st.markdown("---")

    # Export
    st.markdown("### 📤 Export Conversation")
    if not st.session_state.messages:
        st.caption("No messages to export yet.")
    else:
        ec1, ec2 = st.columns(2)
        with ec1:
            txt_data = "\n\n".join(
                f"[{m['role'].upper()}]\n{m['content']}" for m in st.session_state.messages
            )
            st.download_button(
                "TXT", data=txt_data, file_name=f"neurochat_{st.session_state.chat_id}.txt",
                mime="text/plain", use_container_width=True
            )
        with ec2:
            json_data = json.dumps(
                {
                    "chat_id": st.session_state.chat_id,
                    "model": resolve_model() or "unknown",
                    "role": st.session_state.role,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "messages": st.session_state.messages,
                },
                indent=2, ensure_ascii=False,
            )
            st.download_button(
                "JSON", data=json_data, file_name=f"neurochat_{st.session_state.chat_id}.json",
                mime="application/json", use_container_width=True
            )

# -----------------------------------------------------------------------------
# Main — Chat interface
# -----------------------------------------------------------------------------
st.markdown("# 🤖 NeuroChat — Groq AI Assistant")
st.markdown(
    "<p style='color:#8b949e'>A modern, fully-featured chatbot powered by the Waheed.</p>",
    unsafe_allow_html=True,
)

# Stats row
col1, col2, col3 = st.columns(3)
col1.markdown(f"<div class='metric-card'><div style='color:#8b949e;font-size:0.75rem'>MESSAGES</div>"
              f"<div style='font-size:1.5rem;font-weight:700'>{len(st.session_state.messages)}</div></div>",
              unsafe_allow_html=True)
col2.markdown(f"<div class='metric-card'><div style='color:#8b949e;font-size:0.75rem'>MODEL</div>"
              f"<div style='font-size:1rem;font-weight:600'>{resolve_model() or '—'}</div></div>",
              unsafe_allow_html=True)
col3.markdown(f"<div class='metric-card'><div style='color:#8b949e;font-size:0.75rem'>STATUS</div>"
              f"<div style='font-size:1rem;font-weight:600'>"
              f"{'🟢 Live' if st.session_state.validated else '🔴 Idle'}</div></div>",
              unsafe_allow_html=True)

st.markdown("---")

# ---- Multimodal inputs (image / PDF / voice) ----
mm_col1, mm_col2 = st.columns([3, 2])
with mm_col1:
    uploaded_file = st.file_uploader(
        "Attach image or PDF",
        type=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
        key=f"uploader_{st.session_state.chat_id}",
    )
with mm_col2:
    audio_data = st.audio_input("Record voice message")

# Render existing messages
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if "image_url" in msg:
                st.markdown(
                    f'<img src="{msg["image_url"]}" style="max-width:300px;border-radius:10px;margin-bottom:0.5rem"/>',
                    unsafe_allow_html=True,
                )
            st.markdown(msg["content"])

# ---- Process uploaded image ----
if uploaded_file is not None and uploaded_file.type.startswith("image/"):
    file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state.last_file_sig = file_sig
        client = ensure_client()
        file_bytes = uploaded_file.read()
        b64 = base64.b64encode(file_bytes).decode()
        data_url = f"data:{uploaded_file.type};base64,{b64}"
        user_text = "Please analyze this image and describe what you see in detail."

        with chat_container:
            with st.chat_message("user"):
                st.markdown(
                    f'<img src="{data_url}" style="max-width:300px;border-radius:10px;margin-bottom:0.5rem"/>',
                    unsafe_allow_html=True,
                )
                st.markdown(user_text)
        st.session_state.messages.append(
            {"role": "user", "content": user_text, "image_url": data_url}
        )

        try:
            response = call_groq(client, st.session_state.vision_model, build_messages())
        except Exception as e:
            handle_api_error(e)
            st.stop()
        with chat_container:
            with st.chat_message("assistant"):
                full_text = render_response(response)
        st.session_state.messages.append({"role": "assistant", "content": full_text})
        st.rerun()

# ---- Process uploaded PDF ----
if uploaded_file is not None and uploaded_file.name.lower().endswith(".pdf"):
    file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state.last_file_sig = file_sig
        client = ensure_client()
        file_bytes = uploaded_file.read()

        if HAS_PYPDF2:
            try:
                reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
                pdf_text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
                pdf_text = pdf_text[:8000]
            except Exception as ex:
                pdf_text = f"[Error reading PDF: {ex}]"
        else:
            pdf_text = "[PyPDF2 not installed — run: pip install PyPDF2]"

        user_text = (
            f"Please analyze this PDF document and provide a summary.\n\n"
            f"--- Document: {uploaded_file.name} ---\n{pdf_text}"
        )
        with chat_container:
            with st.chat_message("user"):
                st.markdown(f"Uploaded PDF: **{uploaded_file.name}**")
        st.session_state.messages.append({"role": "user", "content": user_text})

        try:
            response = call_groq(client, resolve_model() or DEFAULT_MODEL, build_messages())
        except Exception as e:
            handle_api_error(e)
            st.stop()
        with chat_container:
            with st.chat_message("assistant"):
                full_text = render_response(response)
        st.session_state.messages.append({"role": "assistant", "content": full_text})
        st.rerun()

# ---- Process voice input ----
if audio_data is not None:
    audio_bytes = audio_data.getvalue()
    audio_sig = f"audio_{len(audio_bytes)}"
    if st.session_state.get("last_audio_sig") != audio_sig:
        st.session_state.last_audio_sig = audio_sig
        client = ensure_client()

        try:
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "audio.wav"
            transcription = client.audio.transcriptions.create(
                model=WHISPER_MODEL, file=audio_file,
            )
            transcribed = transcription.text
        except Exception as e:
            st.error(f"Voice transcription failed: {e}")
            st.stop()

        with chat_container:
            with st.chat_message("user"):
                st.markdown(f"*{transcribed}*")
        st.session_state.messages.append({"role": "user", "content": transcribed})

        try:
            response = call_groq(client, resolve_model() or DEFAULT_MODEL, build_messages())
        except Exception as e:
            handle_api_error(e)
            st.stop()
        with chat_container:
            with st.chat_message("assistant"):
                full_text = render_response(response)
        st.session_state.messages.append({"role": "assistant", "content": full_text})
        st.rerun()

# Chat input
prompt = st.chat_input("Ask NeuroChat anything…")
if prompt:
    client = ensure_client()
    model = resolve_model()
    if not model:
        st.stop()

    # Display user message
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call Groq
    try:
        response = call_groq(client, model, build_messages())
    except Exception as e:
        handle_api_error(e)
        st.stop()

    # Render assistant response
    with chat_container:
        with st.chat_message("assistant"):
            full_text = render_response(response)

    st.session_state.messages.append({"role": "assistant", "content": full_text})
    st.session_state.chat_sessions[st.session_state.chat_id] = st.session_state.messages