# hhem-gate

A shared, GPU-resident **faithfulness scorer** for RAG answers. It wraps
[Vectara HHEM-2.1-open](https://huggingface.co/vectara/hallucination_evaluation_model)
(a ~110M cross-encoder) behind a tiny HTTP service so that multiple apps on one
box share a single copy of the model on the GPU instead of each loading its own.

Given a retrieved **context** and a generated **answer**, it returns a score in
`[0, 1]` — `1.0` fully grounded, `0.0` hallucinated. It's meant as a cheap,
independent second gate layered on top of an LLM self-judge: it catches
grounded-hallucinations the generator misses, and only ever makes a decision
*stricter*.

## Why a service (and not an in-process model)

- **One GPU can't hold a per-process copy.** Each in-process load costs a
  ~400 MB CUDA context on top of the ~220 MB bf16 weights. Next to a large
  generation model (e.g. a 30B on a 24 GB card) there's room for exactly **one**
  HHEM. A second app loading its own copy OOMs. So HHEM becomes one resident,
  HTTP callers — the same pattern the generation model itself uses.
- **CPU torch inference is banned.** The scoring is windowed: dozens of T5
  forward passes per answer. On CPU that saturates every core and starves the
  host (observed: one web container burning ~790% CPU per coach reply). The
  service loads on CUDA in bf16 and **refuses to start without a GPU** — no
  silent CPU fallback.

## Layout

```
server/hhem_service.py   # the GPU service (loads HHEM once, scores pair batches)
client/hhem_client.py    # importable async client: windowing + fail-open + cooldown
Dockerfile               # pinned torch cu130 + transformers 4.x (5.x breaks HHEM)
docker-compose.yml       # standalone GPU-reserved deployment
examples/smoke.py        # faithful-vs-hallucinated sanity check
```

The **windowing logic lives client-side** (cheap CPU string work): HHEM's
effective premise window is ~512 tokens, so a long context must be split into
overlapping windows and the answer into sentences — a sentence is supported if
*any* window entails it, and the answer's score is the mean of its sentences'
best scores. Feeding a raw 15k-char context instead scores faithful answers
~0.03. The service just scores the `(premise, hypothesis)` pairs the client
sends.

## API

```
POST /score   {"pairs": [[premise, hypothesis], ...]}  ->  {"scores": [float, ...]}
GET  /health                                            ->  {"ok": true, "model": ..., "vram_free_mb": N}
```

Requests serialize (single-threaded server) — that doubles as the GPU queue.
Pairs are scored in chunks of 3 to bound activation memory.

## Run

```bash
docker compose up -d --build
HHEM_URL=http://127.0.0.1:8012 python examples/smoke.py
```

Requires the NVIDIA container toolkit. **Gotcha:** a host `systemctl
daemon-reload` silently revokes the GPU device grant from a running `--gpus`
container — `docker compose restart` afterwards.

## Use from an app

```python
from hhem_client import HHEMClient

client = HHEMClient()  # reads HHEM_URL, default http://hhem-gate:8012
score = await client.score_faithfulness(context, answer)  # float in [0,1], or None
if score is not None and score < 0.3:
    ...  # treat the answer as unfaithful to its retrieved context
```

`score_faithfulness` is **fail-open**: if the service is down, times out, or
errors it returns `None` (and enters a short cooldown so it doesn't hammer a
dead service) — the caller keeps whatever verdict it already had.

## Tuning

The model, batch size, and windowing constants are chosen for a 24 GB card
shared with a 30B generation model. `HHEMClient` accepts overrides for timeout,
cooldown, and truncation limits; the windowing constants are module-level in
`client/hhem_client.py`.
