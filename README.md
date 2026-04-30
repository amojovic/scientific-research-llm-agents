# Scientific Research LLM Agents

A multi-agent LLM system that helps with **scientific research**: it takes a natural-language query, figures out what kind of help the user actually wants, and dispatches the work to one of several specialised agents that retrieve real sources, synthesise findings, generate reports, or quiz the user on the topic.

The system runs **fully locally** via [LM Studio](https://lmstudio.ai/) — no external LLM API calls, no per-token cost.

## What it does

A pure LLM has well-known limits in a research context: it hallucinates facts, has a knowledge cutoff, and cannot verify its own claims. This project addresses that by giving the LLM a **brain-and-hands** architecture: the model handles reasoning and synthesis, while explicit *tools* (Wikipedia, arXiv, Semantic Scholar, PyPDF2, pdflatex) provide grounded, up-to-date data.

The agents follow the **ReAct** pattern (Reason → Act → Observe → Iterate) and cooperate through **dynamic handoff** — any agent can call another when it needs help.

## Agents

| Agent | Role |
|---|---|
| **Agent 0** | Coordinator. Validates input, asks clarifying questions, classifies intent (`DEFINE` / `RESEARCH` / `COMPARE` / `REPORT` / `QUIZ`), and dispatches to the right specialist. |
| **Agent 1** | Term definitions. Retrieves Wikipedia articles and condenses them into 1–2-sentence definitions. |
| **Agent 2** | Conclusion synthesis. Searches arXiv + Semantic Scholar, extracts the main findings of each paper, and produces a synthesis covering shared themes, contradictions, and open questions. |
| **Agent 3** | Study comparison. Performs a relevance-checked literature search and writes a narrative comparison of methodologies, findings, pros, cons, and gaps across multiple studies. |
| **Agent 4** | PDF report generation. Extracts content (from a local PDF or arXiv), structures it into Problem / Methodology / Data / Results / Conclusion, enriches it with key-term definitions from Agent 1, and compiles a LaTeX → PDF report via `pdflatex`. |
| **Agent 5** | Knowledge testing. Generates a 10-question multiple-choice quiz with options, correct answers, explanations, and difficulty levels — designed across Bloom's taxonomy levels. |

## Dynamic handoff

If a search returns nothing, the system **degrades gracefully** rather than failing:

- `Agent 2 → Agent 1` when no papers are found, so the user at least gets the relevant definitions.
- `Agent 3 → Agent 1` when there is not enough material for a comparison.
- `Agent 4 → Agent 1` to enrich generated reports with a "Key Terms" section.

## Tools

- **Wikipedia API** — encyclopaedic context (search + extract endpoints).
- **arXiv API** — primary scientific-paper source for CS / physics / math.
- **Semantic Scholar API** — secondary source with citation metadata.
- **PyPDF2** — text extraction from local PDFs.
- **pdflatex** — compilation of generated LaTeX into PDFs.

## Robustness

The system is built to keep working when external APIs misbehave:

- **Exponential back-off** on Semantic Scholar 429 (rate limit) and 5xx (server) errors: 2 s → 4 s → 8 s.
- **Fallback** to arXiv-only when Semantic Scholar is unavailable.
- **Timeout / connection-error handling** with `requests.get(..., timeout=10)`.
- **LLM-based input validation** — distinguishes `VALID` from `UNCLEAR` queries (catches "tell me about it", "asdfgh", "...", etc.) and runs continuous clarification with up to 3 retries.
- **Reasoning-token filtering** — strips `<think>...</think>` blocks from models like DeepSeek that emit chain-of-thought before the final answer.
- **Verbose / silent mode** — `set_verbose_mode(True/False)` toggles debug output across all agents.

## Files

- `agent0.py` — coordinator / orchestrator.
- `agent1.py` — Wikipedia definitions agent.
- `agent2.py` — research conclusions agent.
- `agent3.py` — study comparison agent.
- `agent4.py` — PDF report generator.
- `agent5.py` — quiz generator.
- `paper1.pdf` — sample paper used during development.
- `report.pdf` — full project report (architecture, theory, sub-problem analysis, implementation notes, lessons learnt).

## Running

1. Install **LM Studio** and load a chat model (the project was developed against `gpt-oss-20b`; `DeepSeek-R1-0528-Qwen3-8B` also works well).
2. Start LM Studio's local server — it exposes `http://localhost:1234/v1/chat/completions`.
3. Install Python dependencies:
   ```bash
   pip install requests PyPDF2
   ```
4. For PDF report generation (Agent 4), install a TeX distribution that provides `pdflatex` (TeX Live or MiKTeX).
5. Run:
   ```bash
   python agent0.py
   ```

## Authors

- Aleksa Mojović (77/2023)
- Luka Stojiljković (34/2023) — [@lukastojiljkovic](https://github.com/lukastojiljkovic)
- Ivan Klikovac (145/2023) — [@Ivan-Klikovac](https://github.com/Ivan-Klikovac)

Course project for **Deep Learning** at the School of Computing, Union University in Belgrade (Project 2 — Design of an Agent System), December 2025.
