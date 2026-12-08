# civil-code-llm

**Fine-tune → serve → agent**: a small open model (Qwen2.5-3B) fine-tuned with QLoRA to answer Egyptian Civil Code questions *only* from retrieved articles, served with vLLM next to its base model, and wrapped in a tool-calling agent.

This is the next step of [egyptian-civil-code-rag](https://github.com/0Xuser100/egyptian-civil-code-rag), which already has a 1,093-article bilingual corpus, a BGE-M3 + FAISS index and a 25-question evaluation set. Its RAG baseline shows that retrieval is not the bottleneck any more; generation is:

| Baseline (qwen2.5:3b on Ollama, from [`docs/rag_evaluation.md`](https://github.com/0Xuser100/egyptian-civil-code-rag/blob/main/docs/rag_evaluation.md)) | Score |
|---|---:|
| Retrieval recall@5 | 100% |
| **Citation accuracy** | **60%** |
| Answer correctness signal | 74.2% |
| **Abstention accuracy** (refuses out-of-scope questions) | **80%** |
| Answers containing a number not in the context | 20% |
| Mean latency per question | 23.3 s |

The model finds the right article but often cites the wrong one, sometimes answers questions it should refuse, and is slow on the current serving stack. This project targets exactly those three gaps.

```mermaid
flowchart LR
    subgraph Data
        C[Civil Code corpus<br/>1,093 articles] --> T[Teacher LLM<br/>QA pairs + validation]
        T --> D[SFT set<br/>grounded + abstention]
    end
    subgraph Train
        Q[QLoRA SFT<br/>TRL + PEFT, 4-bit] --> A[LoRA adapter]
    end
    subgraph Serve["vLLM (one GPU)"]
        B[Qwen2.5-3B base<br/>tool calling]
        L[civil-code adapter]
    end
    D --> Q
    A --> L
    U[User question] --> P[Planner agent<br/>search / get_article] --> B
    P -->|articles| S[Specialist answer] --> L
```

## What's in here

| Step | Script | What it does |
|---|---|---|
| 1. Data | `scripts/build_sft_dataset.py` | A teacher model writes Arabic + English questions per article. A pair is kept only if its answer cites the right article, cites no other article, and uses no number that is not in the article. Each pair becomes a training example with the gold article hidden among FAISS hard negatives; some become **abstention** examples with the gold article removed. |
| 2. Train | `scripts/train_qlora.py` | QLoRA (4-bit NF4, r=16, all linear layers) with TRL `SFTTrainer`. Prompt-completion format, so loss is on the answer only. |
| 3. Serve | `serve/docker-compose.vllm.yml` | One vLLM server exposes the base model **and** the adapter (`--enable-lora`), with prefix caching and Hermes tool-call parsing. |
| 4. Evaluate | `scripts/export_eval_contexts.py`, `scripts/evaluate.py` | Freezes the top-5 retrieved articles per question, then scores any OpenAI-compatible endpoint with the **same metrics** as the baseline, plus a false-abstention rate. |
| 5. Benchmark | `scripts/benchmark_serving.py` | Async load test at increasing concurrency: req/s, output tok/s, TTFT and latency p50/p95. Same script for Ollama and vLLM. |
| 6. Agent | `scripts/run_agent.py` | The base model plans (searches, follows article cross-references) and the fine-tuned adapter writes the cited answer. |

## Results

Results are added here after the runs finish, with the exact commit, GPU and vLLM version. No numbers are reported before they are measured.

| Model | Serving | Citation acc. | Abstention acc. | False abstention | Unsupported numbers | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B base | Ollama | | | | | |
| Qwen2.5-3B base | vLLM | | | | | |
| Qwen2.5-3B + civil-code LoRA | vLLM | | | | | |

Serving benchmark: see `results/bench_*.md`.

## Run it

Needs the processed corpus and FAISS index from `egyptian-civil-code-rag` checked out next to this repo (`dvc repro` there builds them).

```bash
uv sync --extra retrieval
export OPENAI_API_KEY=...                      # teacher model; OPENAI_BASE_URL for any compatible API

# 1. data (≈4 pairs × ~1,090 articles; try --max-articles 20 first)
uv run --extra retrieval python scripts/build_sft_dataset.py --teacher-model gpt-4.1-mini
uv run --extra retrieval python scripts/export_eval_contexts.py

# 2. train (one 24 GB GPU; see the config for T4 settings)
uv sync --extra train
uv run python scripts/train_qlora.py --config configs/qlora_qwen2.5_3b.yaml

# 3. serve base + adapter
docker compose -f serve/docker-compose.vllm.yml up -d

# 4. evaluate
uv run python scripts/evaluate.py --base-url http://localhost:11434/v1 --model qwen2.5:3b --name ollama-base
uv run python scripts/evaluate.py --model Qwen/Qwen2.5-3B-Instruct --name vllm-base
uv run python scripts/evaluate.py --model civil-code --name vllm-finetuned

# 5. benchmark
uv run python scripts/benchmark_serving.py --base-url http://localhost:11434/v1 --model qwen2.5:3b --name ollama
uv run python scripts/benchmark_serving.py --model civil-code --name vllm-lora

# 6. agent
uv run --extra retrieval python scripts/run_agent.py "ماذا يحدث لمن بلغ سن الرشد وكان سفيها؟"
```

Tests run on CPU with no model or network: `uv run pytest`.

## Design decisions

- **Same base model as the baseline.** The RAG service runs `qwen2.5:3b`, so fine-tuning `Qwen2.5-3B-Instruct` isolates the effect of training.
- **No evaluation leakage.** Articles 44, 45 and 46 (every article the evaluation asks about) are excluded from training data and from distractors, and training/validation are split by article. The out-of-scope training questions avoid the topics of the five out-of-scope evaluation questions.
- **Hard negatives.** Distractors come from the same FAISS index used at inference, so the model learns to pick the right article among similar-looking ones, which is where the baseline fails.
- **Abstention is trained explicitly**, and the evaluation reports false abstentions too, so a model cannot score well by refusing everything.
- **Frozen contexts.** Retrieval runs once; every model sees identical articles, so differences come from generation only.
- **One server, two models.** vLLM serves the adapter on top of the base weights. The agent uses the base model for tool-calling plans and the adapter for answers, without loading a second model.
- **Teacher outputs are checked by code.** Citation, extra-citation and number checks reuse the evaluation metrics, so bad synthetic pairs never reach training.

## Limitations

- The 25-question evaluation set is small and concentrated on legal capacity (Articles 44–46). It is the baseline's set, kept for comparability; a larger held-out set is the next step.
- Citation and correctness metrics are string-based signals, not a semantic or legal judgement.
- Synthetic training data inherits the teacher model's style and errors; the validation filters catch citation and number errors, not every factual error.

## License

MIT
