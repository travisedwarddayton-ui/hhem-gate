"""Client for the shared HHEM faithfulness scorer (hhem-gate service).

Import this from any app instead of loading HHEM in-process — the model is a
single GPU resident behind the service, because the card can't fit a per-process
copy beside a large generation model, and CPU torch inference is banned (the
windowed scorer's dozens of forward passes per answer saturate every host core).

The windowing logic lives here (client side, cheap CPU string work); the service
only scores (premise, hypothesis) pairs on the GPU.

Design contract:
- FAIL-OPEN: the service being down or erroring returns None. The caller keeps
  whatever verdict it already had (typically an LLM self-judge). This gate only
  ever makes a decision *stricter*, never blocks on its own failure.
- Failure cooldown: after an error the client stays quiet for a window instead of
  hammering a dead service on every request.

Usage:
    from hhem_client import HHEMClient
    client = HHEMClient()                       # reads HHEM_URL env, default :8012
    score = await client.score_faithfulness(context, answer)   # float in [0,1] or None
    if score is not None and score < 0.3:
        ...  # treat the answer as unfaithful to its context
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import urllib.request

logger = logging.getLogger("hhem")

# HHEM-2.1's effective premise window is 512 tokens (~2000 chars). Feeding a
# 15k-char context truncates to garbage and scores ~0.03 for ANSWERS THAT ARE
# FAITHFUL — long answers get wrongly downgraded. Correct usage is pairwise:
# split the context into windows and the answer into sentences; a sentence is
# supported if ANY window entails it; the answer's score is the mean of its
# sentences' best scores.
_WIN = 1800          # chars per premise window (≈450 tokens, safe margin)
_OVERLAP = 300
_MAX_WINDOWS = 24    # cost ceiling
_MAX_SENTENCES = 12
_TOP_WINDOWS = 6     # per sentence, after lexical prefilter


def _windows(context: str) -> list[str]:
    out, i = [], 0
    while i < len(context):
        out.append(context[i:i + _WIN])
        i += _WIN - _OVERLAP
    return out[:_MAX_WINDOWS]


def _overlap(win: str, sent: str) -> int:
    sw = set(w for w in sent.lower().split() if len(w) > 3)
    lw = win.lower()
    return sum(1 for w in sw if w in lw)


class HHEMClient:
    def __init__(
        self,
        url: str | None = None,
        *,
        timeout_s: float = 20.0,
        fail_cooldown_s: float = 60.0,
        max_context_chars: int = 24000,
        max_answer_chars: int = 4000,
    ):
        self.url = (url or os.environ.get("HHEM_URL", "http://hhem-gate:8012")).rstrip("/")
        self.timeout_s = timeout_s
        self.fail_cooldown_s = fail_cooldown_s
        self.max_context_chars = max_context_chars
        self.max_answer_chars = max_answer_chars
        self._last_failure = 0.0

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """POST pairs to the scorer; raises on any transport/service error."""
        req = urllib.request.Request(
            self.url + "/score",
            data=json.dumps({"pairs": pairs}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return [float(s) for s in json.loads(resp.read())["scores"]]

    def _score_windowed(self, context: str, answer: str) -> float:
        wins = _windows(context)
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", answer) if len(x.strip()) > 25]
        if not wins or not sents:
            return self._score_pairs([(context, answer)])[0]
        per_sent = []
        for sent in sents[:_MAX_SENTENCES]:
            # cheap lexical prefilter: entail only against the most relevant
            # windows (a supporting premise shares vocabulary with its sentence)
            ranked = sorted(wins, key=lambda w: _overlap(w, sent), reverse=True)[:_TOP_WINDOWS]
            scores = self._score_pairs([(w, sent) for w in ranked])
            per_sent.append(max(scores))
        return float(sum(per_sent) / len(per_sent))

    async def score_faithfulness(self, context: str, answer: str) -> float | None:
        """Consistency of ``answer`` given ``context`` in [0,1], or None if the gate
        is not applicable / in cooldown / errored (fail-open)."""
        context = (context or "").strip()
        answer = (answer or "").strip()
        if len(answer) < 20 or not context:        # too little to judge meaningfully
            return None
        if time.monotonic() - self._last_failure < self.fail_cooldown_s:
            logger.info("[hhem] skip: scorer in failure cooldown")
            return None
        try:
            return await asyncio.to_thread(
                self._score_windowed,
                context[:self.max_context_chars],
                answer[:self.max_answer_chars],
            )
        except Exception as e:
            self._last_failure = time.monotonic()
            logger.warning("[hhem] scoring failed (fail-open, %ss cooldown): %s",
                           self.fail_cooldown_s, e)
            return None

    def health(self) -> dict | None:
        """GET /health, or None if the service is unreachable."""
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=self.timeout_s) as resp:
                return json.loads(resp.read())
        except Exception:
            return None
