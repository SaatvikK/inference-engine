# inference-engine

A dead-simple single-request inference server: one small model, one request at a time, no batching. Pure plumbing — a FastAPI endpoint over a tokenise → model pass → detokenise loop — built to get comfortable with the shape of LLM serving before adding a scheduler or a KV cache.

Standalone copy of `inf-engine/` from `learning-ml-systems`.

## What is here

| File | What it is |
|---|---|
| `infeng.py` | `InferenceEngine`: loads the tokeniser and model, `engine(msg)` runs tokenise → `model.generate` → decode |
| `api.py` | FastAPI app, `POST /chat` with `{"msg": "..."}`, uvicorn on `127.0.0.1:4393` |
| `model/` | A small Llama-architecture checkpoint in Hugging Face format (bfloat16, 30 layers, hidden 576) |
| `inference-engines.html` | Illustrated explainer: autoregressive decoding, KV cache, roofline, scheduler and paged KV cache design. Also published at http://saatserv:8098/ml/inference-engines.html |
| `classical-concepts.md` | Table mapping each inference-engine idea to the classical systems concept it is a version of |
| `prometheus/LICENSE` | MIT licence of the upstream engine this leans on |

## Run

A `venv/` (Python 3.12, torch 2.15.0+cu132) is already built in this directory and is gitignored. Rebuild it with:

```bash
uv venv --python 3.12 venv && uv pip install --python venv/bin/python -r requirements.txt
```

Then:

```bash
./venv/bin/python api.py
```

```bash
curl -X POST http://127.0.0.1:4393/chat -H 'Content-Type: application/json' -d '{"msg": "hello"}'
```

## Note on the weights

`model/model.safetensors` is 269 MB, over GitHub's 100 MB per-file limit, so it is gitignored here and not in the repository. Everything else in `model/` (config, tokenizer, merges, vocab) is. Drop the checkpoint in `model/` and `infeng.py` loads it with `local_files_only=True`.

## Credit

The design of this engine is heavily based on [Prometheus](https://github.com/Thrasher-Software/prometheus) (MIT, © 2025 Jacob Eaker); the licence is kept in `prometheus/LICENSE`.
