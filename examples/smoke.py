"""Smoke test: point at a running hhem-gate and score a faithful vs a
hallucinated answer against the same context.

    HHEM_URL=http://127.0.0.1:8012 python examples/smoke.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from hhem_client import HHEMClient  # noqa: E402

CTX = ("The Sindbad cycle in the Arabian Nights follows a Baghdad merchant through "
       "seven sea voyages. Each voyage ends in shipwreck or abandonment, and each "
       "return to Baghdad brings greater wealth. The frame narrator contrasts "
       "Sindbad the Sailor with Sindbad the Porter to examine fortune and toil. ") * 30
GOOD = ("Sindbad undertakes seven voyages from Baghdad. Every voyage ends in disaster "
        "such as shipwreck, yet he returns wealthier each time. The tale contrasts the "
        "sailor with a poor porter of the same name to weigh luck against labour.")
BAD = ("Sindbad was a Persian astronomer who invented the astrolabe and never left "
       "his observatory in Samarkand. He completed twelve voyages by camel.")


async def main():
    client = HHEMClient()
    print("health:", client.health())
    good = await client.score_faithfulness(CTX, GOOD)
    bad = await client.score_faithfulness(CTX, BAD)
    print(f"faithful={good}  hallucinated={bad}")
    assert good is not None and bad is not None, "service unreachable (fail-open returned None)"
    assert good > bad, "expected the grounded answer to outscore the fabricated one"
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
