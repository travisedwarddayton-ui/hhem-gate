"""Shared HHEM-2.1-open scoring service — the single GPU resident for the
faithfulness gate (:8012).

Why a service: every app process that loads HHEM in-process pays its own CUDA
context (~400MB) on top of the ~220MB bf16 weights. With vLLM at 0.89 and the
desktop holding ~0.9GB, the card fits exactly ONE copy — so Apostles and the
NYU demo share this one, the same one-resident-per-model pattern as vLLM
itself. Torch inference is GPU-only on this box (hard rule): no CUDA at
startup is a fatal error, never a CPU fallback.

Runs as the `hhem-gate` compose service from the web image (the vLLM venv's
transformers 5.x breaks HHEM's remote code; the image's 4.x stack is the one
the gate was verified on). Apps on the compose network reach it at
http://hhem-gate:8012; the port is also published to the host.

API (mirrors HHEM's pairwise contract; windowing stays in the apps):
  POST /score {"pairs": [[premise, hypothesis], ...]}  -> {"scores": [float]}
  GET  /health                                         -> {"ok": true, ...}

Single-threaded HTTP server: requests serialize, which doubles as the GPU
queue. Pairs are scored in chunks so activation spikes stay small.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoModelForSequenceClassification

PORT = 8012
MODEL_ID = "vectara/hallucination_evaluation_model"
MAX_PAIRS = 64          # request ceiling
CHUNK = 3               # pairs per forward pass — bounds activation memory

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable — HHEM service refuses CPU inference (hard rule)")

MODEL = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, trust_remote_code=True)
MODEL.eval()
# bf16, not fp16: T5 overflows in fp16.
MODEL.to(device="cuda", dtype=torch.bfloat16)
print(f"[hhem-service] loaded {MODEL_ID} bf16 on cuda", flush=True)


def score(pairs):
    out = []
    for i in range(0, len(pairs), CHUNK):
        chunk = [(str(p), str(h)) for p, h in pairs[i:i + CHUNK]]
        with torch.no_grad():
            out.extend(float(s) for s in MODEL.predict(chunk))
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            free, total = torch.cuda.mem_get_info()
            self._send(200, {"ok": True, "model": MODEL_ID,
                             "vram_free_mb": free // 1048576})
        else:
            self._send(404, {"error": "unknown path"})

    def do_POST(self):
        if self.path != "/score":
            return self._send(404, {"error": "unknown path"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pairs = body["pairs"]
            if not isinstance(pairs, list) or not pairs:
                return self._send(400, {"error": "pairs must be a non-empty list"})
            if len(pairs) > MAX_PAIRS:
                return self._send(400, {"error": f"max {MAX_PAIRS} pairs"})
            self._send(200, {"scores": score(pairs)})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self._send(503, {"error": "cuda oom"})
        except Exception as e:
            self._send(500, {"error": str(e)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
