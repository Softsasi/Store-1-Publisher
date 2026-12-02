# Store-1-Publisher (24B) — ASO/SEO Copywriter & Legal Policy Generator

Built by **[Softsasi](https://www.softsasi.com)** — *Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company*.

- **Live Production App:** [Softsasi Store](https://store.softsasi.com)
- **Ollama:** [`ollama run Softsasi/store-1-publisher`](https://ollama.com/Softsasi/store-1-publisher)
- **Hugging Face:** [Model](https://huggingface.co/Softsasi/Store-1-Publisher) · [GGUF](https://huggingface.co/Softsasi/Store-1-Publisher-GGUF) · [Dataset](https://huggingface.co/datasets/Softsasi/Store-1-Publisher-Dataset) · [Demo Space](https://huggingface.co/spaces/Softsasi/Store-1-Publisher-Demo)
- **Kaggle:** [Model](https://www.kaggle.com/models/shakilanowersamrat/store-1-publisher) · [Dataset](https://www.kaggle.com/datasets/shakilanowersamrat/store-1-publisher-dataset-aso-and-legal-compliance) · [Notebook](https://www.kaggle.com/code/shakilanowersamrat/store-1-publisher-24b-quickstart-explorer)
- **License:** Apache 2.0

---

## Why We Built `Store-1-Publisher`

App developers submitting to Softsasi Store often write short Banglish/English notes and skip required legal documents. Generic small models leave `[Insert Company Name]` placeholders in Privacy Policies and Terms.

## Role in Softsasi Software

Powers `enhanceDescription()` (ASO/SEO Markdown + `#Hashtags`) and `generateLegalPolicy()` (zero-placeholder Privacy Policy, Terms & Conditions, Cookie Policy) inside **[Softsasi Store](https://store.softsasi.com)**.

## Why `unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit` (24B params) Is Optimal Here

`Mistral-Small-24B-Instruct-2501` (`14.3 GB` `Q4_K_M`, `32K` context) provides the nuanced long-form copywriting quality and strict legal compliance needed to eliminate unfilled template placeholders across all 6 Store categories (`Apps`, `Games`, `Websites`, `Assets`, `Themes`, `Plugins`).

## Training & Evaluation Metrics

- **Dataset:** `660` ChatML rows (`600` train / `60` validation across all 6 Store categories & 3 policy types)
- **Training Loss:** `6.8557` (Step 1) → `4.7711` (Step 12) → `3.6360` (Step 24) → `2.9835` (Step 35 min) → **`3.0921` (Step 36)**
- **Validation Loss (`60` unseen apps):** `4.5429` (Step 12) → `3.6283` (Step 24) → **`3.1287` (Step 36)**

---

## Quickstart

### 1. Run Locally with Ollama

```bash
ollama run Softsasi/store-1-publisher
```

### 2. Python Inference (`inference.py`)

```bash
pip install -r requirements.txt
python inference.py
```

### 3. Production FastAPI Server (`server.py`) & Docker

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or with Docker:
docker build -t softsasi-store-1-publisher .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 softsasi-store-1-publisher
```

### 4. Evaluation (`evaluate.py`)

```bash
python evaluate.py
```

---

## Connect with Softsasi

**Softsasi** — Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company.

| Platform | Link |
| :--- | :--- |
| **Website** | [softsasi.com](https://www.softsasi.com) |
| **Sitemap** | [softsasi.com/sitemap](https://www.softsasi.com/sitemap) |
| **GitHub Suite** | [github.com/Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite) |
| **Hugging Face** | [huggingface.co/Softsasi](https://huggingface.co/Softsasi) ([Suite Collection](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)) |
| **Kaggle** | [kaggle.com/shakilanowersamrat](https://www.kaggle.com/shakilanowersamrat) ([Suite Collection](https://www.kaggle.com/work/collections/19710065)) |
| **Ollama** | [ollama.com/Softsasi](https://ollama.com/Softsasi) |
| **LinkedIn** | [linkedin.com/company/softsasi](https://linkedin.com/company/softsasi) |
| **YouTube** | [youtube.com/@softsasillc](https://www.youtube.com/@softsasillc) |
| **X (Twitter)** | [x.com/Softsasillc](https://x.com/Softsasillc) |
| **Facebook** | [facebook.com/softsasi](https://www.facebook.com/softsasi) |

---

## Verified Proof (`Base Model` vs. `Softsasi Fine-Tune`)

Evaluated deterministically (`temperature=0.0`, `think=False`) via **[Softsasi Evals](https://github.com/Softsasi/-Softsasi-AI-Suite/tree/main/evals)** ([`softsasi-evals`](https://github.com/Softsasi/softsasi-evals)):

| Task & Compute | Model | Cases | Valid JSON Schema % | Task Accuracy % | Speed & Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Store Search (CPU, EN/BN/Banglish)** | Stock `qwen3.5:0.8b` (Base) | `50` | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `1.2 tok/s` · `79.73 s` · `520.2 MB` RAM |
| **Store Search (CPU, EN/BN/Banglish)** | **`Softsasi/store-1-search`** | `50` | **`100.0%` (`50/50`)** | **`86.0%` (`43/50`)** | **`4.4 tok/s` (`3.7×`) · `15.54 s` (`5.1×`) · `626.8 MB` RAM** |
| **Kanban Export v1 (`2× T4`)** | Stock `Qwen3-14B` (Base) | Unseen Probe | Failed hex/enums | Failed (`1,2,3` IDs) | Non-thinking 16-bit / QLoRA |
| **Kanban Export v1 (`2× T4`)** | **`Softsasi/Kanban-1-Planner`** | Unseen Probe | **`100.0%` Pass** | **`100.0%` Pass** | **`9.0 GB` `Q4_K_M` GGUF** |

- **Technical Report (4-Page PDF):** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Full 430-Case Benchmark Runner (`SQLite` Text-to-SQL, `FEVER`, `<tool_call>`, `JSON`):** [`eval_runner.py`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/eval_runner.py)
