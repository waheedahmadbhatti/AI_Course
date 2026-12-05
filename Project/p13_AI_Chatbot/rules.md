# Model Rules — Active API Model IDs

> Last updated: 2026-12-05
> These are the model IDs currently active and usable in this project's test scripts.

## Google Gemini (google-genai SDK)

Set `GEMINI_API_KEY` in `.env`.

### Text / Chat Models
| Model ID | Notes |
|---|---|
| `gemini-4-hydrogen` | Flagship text model |
| `gemini-4-neon` | Text model |
| `gemini-4-carbon` | Text model |
| `gemini-3.8-flash` | Fast text model |
| `gemini-3.7-flash` | Fast text model |
| `gemini-3.5-flash-lite` | Lightweight fast model |
| `gemini-decision-1` | Decision / reasoning model |

### Embedding Models
| Model ID | Notes |
|---|---|
| `gemini-embedding-2` | Text embeddings |

## Groq (groq SDK)

Set `GROQ_API_KEY` in `.env`.

### Text / Chat Models
| Model ID | Notes |
|---|---|
| `openai/gpt-oss-120b` | OpenAI GPT-OSS 120B |
| `openai/gpt-oss-20b` | OpenAI GPT-OSS 20B |
| `qwen/qwen3.8-27b` | Qwen 3.8 27B |
| `llama-3.3-70b-versatile` | Llama 3.3 70B (enterprise) |
| `llama-3.1-8b-instant` | Llama 3.1 8B (enterprise) |

### Safety Models
| Model ID | Notes |
|---|---|
| `openai/gpt-oss-safeguard-20b` | Safety / moderation |
| `meta-llama/llama-prompt-guard-2-22m` | Prompt guard 22M |
| `meta-llama/llama-prompt-guard-2-86m` | Prompt guard 86M |

### Audio Models
| Model ID | Notes |
|---|---|
| `whisper-large-v3` | Speech-to-text |
| `whisper-large-v3-turbo` | Speech-to-text (turbo) |