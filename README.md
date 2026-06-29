<div align="center">

# RAG·DX

### Don't score your RAG. **Diagnose it.**

When a RAG answer is wrong, ragdx tells you **which half broke** — the retriever or the generator — and the one fix that matters.

[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-116%20passing-brightgreen.svg)](tests/)
[![Runs local](https://img.shields.io/badge/runs-100%25%20local-success.svg)](#-quickstart)
[![Built with](https://img.shields.io/badge/built%20with-FastAPI%20%C2%B7%20scikit--learn%20%C2%B7%20Ollama-orange.svg)](#-tech--features)

**[Quickstart](#-quickstart)** · **[How it works](#-how-it-works)** · **[Verdicts](#-the-verdicts)** · **[Validation](#-validation)** · **[Features](#-tech--features)**

</div>

<div align="center">
  <img src="docs/hero.png" alt="ragdx — Where did it break? The diagnosis UI localizing a RAG failure to retrieval vs. generation." width="840">
</div>

---

## The problem

A RAG answer fails for exactly two reasons: **the retriever never found the evidence**, or **the model had the evidence and fumbled it**. Those failures need opposite fixes — and every other tool hands you a single similarity score and a shrug.

**ragdx localizes the fault.** It reads the retrieved chunks *and* the generated answer, judges them against the question, and routes the result through a deterministic decision tree to a single, actionable verdict — `retrieval_miss`, `generation_failure`, and three more — each with the fix that actually applies.

## 🔬 How the diagnosis flows

```mermaid
flowchart LR
    Q(["Question"]) --> RAG["RAG endpoint<br/>(your system under test)"]
    RAG -->|"retrieved chunks"| J["ragdx judge<br/>(one LLM call)"]
    RAG -->|"generated answer"| J
    J --> B{{"reachable · faithful<br/>correct · complete"}}
    B --> TREE["deterministic<br/>verdict tree"]
    TREE --> V(["Verdict + the fix"])
```

The LLM produces four boolean **signals**; Python pins the **classification**. The judge never picks the verdict — the tree does. (More in [How it works](#-how-it-works).)

## 🧭 The verdicts

| | Verdict | What it means | The fix |
|---|---|---|---|
| 🟥 | `retrieval_miss` | The info needed for the answer is in **no** retrieved chunk. | Fix retrieval: chunking, embeddings, or top-k. Prompt/model changes won't help. |
| 🟧 | `retrieval_noise` | The info **was** retrieved, but the answer is wrong — distracted by irrelevant chunks. | Fix ranking: add a reranker or relevance filter. |
| 🟪 | `generation_failure` | The chunks support an answer, but the model **contradicts or invents** facts. | Fix generation: tighten the prompt or change the model. |
| 🟨 | `incomplete` | Correct but **partial** — it misses part of what the question asks. | Increase retrieval depth (top-k) or prompt for full coverage. |
| 🟩 | `healthy` | Reachable, faithful, correct, and complete. | Nothing to fix. |

## 🌳 The decision tree

The same four signals always route to the same verdict — first failing check wins, so every failure is localized to one stage:

```mermaid
flowchart TD
    A{"reachable?"} -->|"no"| RM["retrieval_miss"]
    A -->|"yes"| B{"faithful?"}
    B -->|"no"| GF["generation_failure"]
    B -->|"yes"| C{"correct?"}
    C -->|"no"| RN["retrieval_noise"]
    C -->|"yes"| D{"complete?"}
    D -->|"no"| IN["incomplete"]
    D -->|"yes"| H["healthy"]

    classDef miss  fill:#e5484d,stroke:#111,color:#fff;
    classDef noise fill:#f76b15,stroke:#111,color:#fff;
    classDef gen   fill:#8e4ec6,stroke:#111,color:#fff;
    classDef inc   fill:#ffb224,stroke:#111,color:#111;
    classDef ok    fill:#30a46c,stroke:#111,color:#fff;
    class RM miss
    class RN noise
    class GF gen
    class IN inc
    class H ok
```

## 🚀 Quickstart

> **Runs 100% local with [Ollama](https://ollama.com) — no API key, nothing leaves your machine.** Or point it at any OpenAI-compatible endpoint.

```bash
# 1 · Install (with the web UI extras)
git clone https://github.com/YOUR-USERNAME/ragdx.git && cd ragdx
pip install -e ".[web]"
```

```bash
# 2 · Configure the judge endpoint
cp .env.example .env
ollama pull qwen2.5:7b      # for the local path
```

```ini
# .env  — local default (Ollama). For a hosted API, set all three.
RAGDX_BASE_URL=http://localhost:11434/v1
RAGDX_MODEL=qwen2.5:7b
RAGDX_API_KEY=ollama        # local servers ignore it; real APIs need a key
```

```bash
# 3 · Start the two servers (separate terminals)
uvicorn server:app --port 8000          # ragdx web UI
uvicorn demo_rag.app:app --port 8100    # a demo RAG system to diagnose

# 4 · Open the UI
#    → http://localhost:8000
```

<details>
<summary><b>Prefer the CLI?</b></summary>

```bash
ragdx check          # verify your endpoint is reachable
ragdx demo           # diagnose the built-in sample traces
ragdx run    --cases data/cases_template.json --module demo_rag.ragdx_client:make_pipeline
ragdx benchmark --n 60        # validate against human labels (see Validation)
```
</details>

## 🎛️ The three input modes

| Mode | Use it when |
|---|---|
| **Sample** | Kick the tires — built-in HR-policy traces spanning every verdict. Just hit Run. |
| **Traces** | You have logs — paste/upload `{question, expected_answer, retrieved_chunks, generated_answer}` JSON. |
| **Live endpoint** | Diagnose a running system — ragdx POSTs each question to your RAG service and judges the response. |

> ⚠️ **Live mode requires your endpoint to return the retrieved chunks**, not just an answer. Those chunks are exactly what lets ragdx tell a retrieval failure apart from a generation one.

<div align="center">
  <img src="docs/diagnosis.png" alt="ragdx diagnosis output — a per-trace verdict localizing the failure to retrieval or generation, with the fix that applies." width="840">
</div>

## 📊 Validation

ragdx is measured against **[RAGTruth](https://huggingface.co/datasets/wandb/RAGTruth-processed)**, an independent, human-labeled hallucination dataset — so the "right answer" comes from people, not from ragdx.

<div align="center">
  <img src="docs/benchmark.png" alt="ragdx benchmark page — validated against human labels on RAGTruth." width="840">
</div>

**With a capable judge (gpt-oss-120b): `0.70 F1` · `81.7%` agreement** on 60 traces (49/60). The method correctly localizes faithfulness when the judge can actually detect hallucination.

> ℹ️ The 120b figures are from a **prior engine version**; a controlled re-run on the current engine is pending (gated, one-step — see [`benchmark/README.md`](benchmark/README.md)). They're carried forward honestly, not presented as a fresh number.

**The judge matters — and we measured it.** Same 60 traces, swap only the judge:

| Judge | Runs | Recall | F1 | Agreement |
|---|---|---:|---:|---:|
| **gpt-oss-120b** · capable | via API | **0.76** | **0.70** | 81.7% |
| **qwen2.5:7b** · small, local | fully local | 0.06 | 0.11 | 73.3% |

Small models **under-detect** hallucinations: the local 7b flagged just one answer in 60 (caught 1 of 17), where the capable judge caught 13. The takeaway is the whole point —

> **The method works; its accuracy depends on the judge you give it.** ragdx runs fully locally, but for accurate faithfulness *judging*, point it at a capable model. *(The two rows differ in both judge and engine version, so this is indicative, not a controlled A/B — the pending re-run closes that out.)*

## ⚙️ How it works

The diagnosis is split so the verdict is **logic, not vibes**:

- **The LLM judges** — one call returns four signals about the answer: `reachable`, `faithful`, `correct`, `complete` (plus the chunk it's grounded in and a short rationale).
- **Python pins the classification** — `compute_verdict` is a pure, total function over those signals (the [decision tree](#-the-decision-tree) above). Same judgment in → same verdict out, every time.
- **An abstention guard** keeps an honest *"I don't know"* from being mislabeled a hallucination — it routes to `retrieval_miss`/`incomplete`, never `generation_failure`, and a correct refusal of an unanswerable question reads as `healthy`.

The web layer adds **zero** diagnosis logic — it renders exactly what the engine decided and cannot re-judge.

## 🧱 Tech / features

- **Provider-agnostic** — any OpenAI-compatible endpoint (OpenAI, Groq, Together, vLLM, **Ollama**…).
- **Fully local** — run end-to-end on Ollama with no API key; nothing leaves your machine.
- **Deterministic** — `temperature 0` + a fixed seed, so two runs on the same questions agree.
- **Validated** — measured against human labels on RAGTruth, with the judge-dependency reported openly.
- **116 tests** — the engine logic (verdict tree, abstention guard, JSON parsing) is pinned.
- **Polished UI** — Brutalist × Signal design, dark / light themes, keyboard-accessible.

## 🤝 Contributing

Issues and feedback are welcome. As this is pre-publication research, code contributions are by prior arrangement only — please open an issue to discuss before any code changes.

## 📄 License

**All rights reserved.** © 2026 Shivam Rane. This source is made publicly available for **viewing and academic reference only** — no permission is granted to use, copy, modify, distribute, sublicense, sell, or republish any part of it under another name without prior written permission. This project is associated with ongoing research intended for academic publication. See [LICENSE](LICENSE).

<div align="center">

**Don't score your RAG. Diagnose it.**

Created & maintained by [shivam-rane](https://github.com/shivam-rane).

</div>
