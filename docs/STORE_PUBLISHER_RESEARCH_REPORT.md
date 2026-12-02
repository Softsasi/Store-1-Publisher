# Experiment & Research Technical Report: `Softsasi/Store-1-Publisher` (Mistral-Small-24B QLoRA via FSDP2 on 2× Tesla T4)

> **Experiment ID:** `job_20261130_224607_af2d14af` · **Date:** December 1, 2026  
> **Organization:** [Softsasi](https://huggingface.co/Softsasi) · **Target Application:** [Softsasi Store](https://store.softsasi.com) (`lib/data/services/openai_service.dart`)  
> **Published Model (HF):** [`Softsasi/Store-1-Publisher`](https://huggingface.co/Softsasi/Store-1-Publisher) · **Dataset (HF):** [`Softsasi/Store-1-Publisher-Dataset`](https://huggingface.co/datasets/Softsasi/Store-1-Publisher-Dataset)

---

## 1. Abstract & Executive Summary

We fine-tuned **`unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit`** (**24B** dense Apache-2.0 text model) using **QLoRA** (4-bit NF4, LoRA rank `r=16`, `alpha=16`) distributed via **FSDP2 (`dp=2, fsdp=1`, NCCL)** across **2× NVIDIA Tesla T4 GPUs (`15 GiB` VRAM each)** inside Unsloth Studio for publisher authoring workflows in **Softsasi Store**:
1. **ASO / SEO Listing Enhancer (`enhanceDescription`)** across all 6 Store categories (`Apps`, `Games`, `Websites`, `Assets`, `Themes`, `Plugins`) and multilingual developer inputs (**English**, **Bangla**, and **Romanized Banglish**).
2. **Legal Compliance Generator (`generateLegalPolicy`)** producing publication-ready **Privacy Policy**, **Terms & Conditions**, and **Cookie Policy** Markdown with zero unfilled `[...]` template placeholders.

Across **36 optimizer steps (`2.12` epochs, `1,343,000` packed tokens, `1h 57m 20s`)**, training loss dropped by **`54.9%`** from **`6.8557`** (Step 1) to **`3.0921`** at Step 36 (`2.9835` min at Step 35), while held-out validation loss on `60` unseen apps/studios improved monotonically across every evaluation checkpoint: **`4.5429`** (Step 12) → **`3.6283`** (Step 24) → **`3.1287`** (Step 36).

---

## 2. Dataset Design & Codebase Grounding (`Softsasi/Store-1-Publisher-Dataset`)

Dataset structure and prompt contracts were derived directly from `C:\Users\softs\Documents\Softsasi Store`:
- `lib/data/services/openai_service.dart`: `enhanceDescription()` and `generateLegalPolicy()` prompt templates and post-processing constraints
- `lib/core/constants/app_constants.dart`: 6 categories, 60+ subcategories, platforms (`Android`, `Windows`, `Web`), age ratings (`3+`, `7+`, `12+`, `16+`, `18+`)
- `lib/data/models/app_model.dart` & `lib/features/profile/profile_page.dart`: publisher metadata fields (`developerName`, `contactEmail`, `officialWebsite`, `existingDraft`, `pricingType`, `currency`)

### Split Summary & Zero-PII Isolation
| Split | File | Total Rows | ASO Enhance | Legal Policies | `bn`/`banglish` | Avg / Max Chars |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | `train.jsonl` | `600` | `240` | `360` (`120` each) | `38` | `4,758` / `6,975` (`~1,743` est tok) |
| `validation` | `validation.jsonl` | `60` | `24` | `36` (`12` each) | `2` | `4,734` / `6,784` (`~1,696` est tok) |

- **Zero Entity Overlap:** `0` shared app titles and `0` shared developer studios between `train` and `validation`.
- **Automated Schema Assertions (`generate_store_publisher_dataset.py`):** Rejects code fences (` ``` `), meta prefaces (`Here is...`, `Sure...`), and unfilled placeholder brackets (`[Insert...]`, `[Company...]`, `{...}`).

---

## 3. Model Selection & Hardware Feasibility (24B on 2× T4)

| Candidate (4-Bit) | Safetensors Size | Outcome on `2× T4 (15 GiB)` | Notes |
| :--- | :---: | :---: | :--- |
| `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` | `22.34 GB` | ❌ OOM'd in prior 4K test (`14.42 / 14.56 GiB`) | Multimodal/hybrid weights leave insufficient activation headroom |
| **`unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit`** | **`14.15 GB`** | ✅ **Passed (`11.00 GiB` peak allocated)** | Pure text-only `MistralForCausalLM`, Apache-2.0, `3+ GiB` headroom/GPU at `2,560` ctx |

---

## 4. Training Telemetry & Convergence

- **Peak GPU Allocated:** `11.00 GiB` (`11,813,542,400` bytes) · **Peak GPU Reserved:** `11.66 GiB` · **Peak Host RSS:** `8.76 GiB`
- **Train Loss:** `6.8557` (Step 1) → `6.0690` (Step 5) → `4.9569` (Step 10) → `4.7711` (Step 12) → `4.1070` (Step 20) → `3.6360` (Step 24) → `3.1191` (Step 30) → `2.9835` (Step 35) → **`3.0921`** (Step 36)
- **Eval Loss (`60` held-out rows):** `4.5429` (Step 12) → `3.6283` (Step 24) → **`3.1287`** (Step 36)

---

## 5. Artifacts & Integration

- **Dataset (HF):** [`Softsasi/Store-1-Publisher-Dataset`](https://huggingface.co/datasets/Softsasi/Store-1-Publisher-Dataset)
- **Dataset (Kaggle):** [`Store-1-Publisher Dataset (ASO & Legal Compliance)`](https://www.kaggle.com/datasets/shakilanowersamrat/store-1-publisher-dataset-aso-and-legal-compliance)
- **LoRA Model (HF):** [`Softsasi/Store-1-Publisher`](https://huggingface.co/Softsasi/Store-1-Publisher) (`370 MB` adapter + `17.1 MB` Tekken tokenizer)
- **GGUF Merge Pipeline:** [`Softsasi_Store_Publisher_GGUF_Merge_Push.ipynb`](file:///c:/Users/softs/Documents/Unsloth/Softsasi_Store_Publisher_GGUF_Merge_Push.ipynb) (10-shard sequential CPU merge -> `Q4_K_M` ~14.3 GB)
- **Static Space Workbench:** [`hf_store_publisher_static_space/index.html`](file:///c:/Users/softs/Documents/Unsloth/hf_store_publisher_static_space/index.html)
