"""Run the 15-question eval.

  python evals/run_eval.py --mock                      # scripted reference SQL (no key; what CI runs)
  ANTHROPIC_API_KEY=... python evals/run_eval.py --provider Anthropic --model claude-haiku-5-5
  OPENAI_API_KEY=...    python evals/run_eval.py --provider OpenAI
Without --mock and without a key it exits with a message (nothing is faked).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ask_spreadsheet.evals import ScriptedLLM, load_questions, run_eval  # noqa: E402
from ask_spreadsheet.llm import PROVIDERS, LLMClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--provider", default="Anthropic", choices=list(PROVIDERS))
    ap.add_argument("--model")
    args = ap.parse_args()
    qs = load_questions()
    if args.mock:
        llm = ScriptedLLM(qs)
    else:
        key = os.environ.get(f"{args.provider.upper()}_API_KEY", "")
        if not key:
            print(
                f"No {args.provider.upper()}_API_KEY set: cannot run a real eval. Use --mock for the harness check."
            )
            return 2
        llm = LLMClient(args.provider, key, args.model)
    rep = run_eval(llm, qs)
    for r in rep.rows:
        print(
            ("PASS " if r["ok"] else "FAIL ")
            + r["id"]
            + " "
            + r["question"]
            + (f"  [{r['error']}]" if r["error"] else "")
        )
    label = "MOCK (reference SQL; not model accuracy)" if args.mock else f"{llm.provider}/{llm.model}"
    print(f"\n{label}: {rep.correct}/{rep.total} correct = {rep.accuracy:.0%}")
    return 0 if args.mock is False or rep.correct == rep.total else 1


if __name__ == "__main__":
    raise SystemExit(main())
