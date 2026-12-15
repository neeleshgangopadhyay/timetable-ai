r"""
End-to-end: an impossible timetable, explained and the advice checked.

The full chain, which is the demo moment of the whole project:

    solver proves infeasible
      -> QuickXplain extracts the minimal set of colliding requests
        -> language model says which one to renegotiate and why
          -> every proposal is applied and re-solved to confirm it works

Run:
    venv\Scripts\python.exe -m bench.diagnose --only comp01 --break-course
    venv\Scripts\python.exe -m bench.diagnose --only comp01 --break-course --fake

Needs an OpenAI-compatible provider:
    set LLM_BASE_URL=https://api.groq.com/openai/v1
    set LLM_MODEL=openai/gpt-oss-120b
    set LLM_API_KEY=...

WITHOUT A KEY it still runs, and that is deliberate rather than a courtesy.
With no key the chain falls back to Phase 6's deterministic explanation and
labels it — correct, blunt, never an error. That is the delete-the-LLM test
executing for real: the system tells the truth without the model, and the model
only ever makes the truth more useful.

--fake substitutes a scripted reply so the plumbing can be demonstrated with no
provider at all. Output under --fake is clearly marked as scripted; a demo that
quietly passes canned text off as model output would be worse than no demo.
"""

import argparse
import json
import time
from pathlib import Path

from bench.explain import break_one_course
from core.constraints import extract_unavailability
from core.itc import parse_itc, parse_itc_text
from llm.client import FakeChatClient, HttpChatClient, LlmError
from llm.explain import explain_conflict
from solver.mus import FeasibilityOracle, quickxplain


def scripted_reply(result) -> str:
    """
    A plausible reply for --fake, built from the real core so the parsing,
    faithfulness and verification paths all run on genuine ids. The judgement
    text is invented; everything structural is real.
    """
    core = result.core
    proposals = [
        {
            "constraint_id": core[0].id,
            "rationale": "Nearest to the end of the week and the least disruptive "
                         "to ask for; the teacher keeps the rest of their block.",
            "effort": "low",
        }
    ]
    if len(core) > 1:
        proposals.append(
            {
                "constraint_id": core[1].id,
                "rationale": "A fallback if the first is refused, though it costs "
                             "the teacher a second day.",
                "effort": "medium",
            }
        )
    return json.dumps(
        {
            "diagnosis": (
                f"{core[0].course_id} has been marked unavailable across the whole "
                "week while its lectures are still on the timetable, so there is "
                "nowhere left to put them. Only one of these days needs to come back."
            ),
            "proposals": proposals,
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/itc2007")
    parser.add_argument("--only", default=None, help="instance stem, e.g. comp01")
    parser.add_argument("--granularity", default="day", choices=("day", "period"))
    parser.add_argument("--break-course", action="store_true",
                        help="bar one course from the whole week first")
    parser.add_argument("--course", default=None)
    parser.add_argument("--fake", action="store_true",
                        help="use a scripted reply instead of a provider")
    parser.add_argument("--budget", type=float, default=2.0)
    args = parser.parse_args()

    directory = Path(args.dir)
    paths = sorted(directory.glob("*.ctt"))
    if args.only:
        paths = [p for p in paths if p.stem == args.only]
    if not paths:
        print(f"no matching .ctt files in {directory}")
        return 1

    started = time.perf_counter()

    for path in paths:
        print(f"\n=== {path.stem}"
              f"{'  (one course barred all week)' if args.break_course else ''} ===\n")

        instance = (
            parse_itc_text(break_one_course(path, args.course))
            if args.break_course
            else parse_itc(path)
        )
        constraints = extract_unavailability(instance, granularity=args.granularity)

        oracle = FeasibilityOracle(instance, constraints, time_budget=args.budget)
        result = quickxplain(oracle, constraints)
        print(f"  [1] conflict extraction: status={result.status}, "
              f"core={len(result.core)}, {result.oracle_calls} feasibility checks")

        if result.status != "conflict":
            print(f"\n  {result.explain()}")
            continue

        if args.fake:
            print("  [2] model: SCRIPTED REPLY (--fake), not a real provider")
            client = FakeChatClient([scripted_reply(result)])
        else:
            try:
                client = HttpChatClient.from_env()
                print(f"  [2] model: {client.model} at {client.base_url}")
            except LlmError as exc:
                print(f"  [2] model: unavailable — {exc}")
                print(f"\n  --- deterministic explanation (no model) ---")
                for line in result.explain().splitlines():
                    print(f"  {line}")
                continue

        explanation = explain_conflict(
            result, client, instance=instance, constraints=constraints,
            time_budget=args.budget,
        )

        if explanation.fell_back:
            print(f"  [3] fell back: {explanation.fallback_reason}")
        else:
            print(f"  [3] faithful={explanation.faithful} "
                  f"invented={len(explanation.hallucinated_ids)} "
                  f"verified={explanation.verified} "
                  f"restored={explanation.restored}/{explanation.verified}")
            if explanation.reply:
                print(f"      tokens={explanation.reply.total_tokens} "
                      f"latency={explanation.reply.seconds:.2f}s "
                      f"attempts={explanation.reply.attempts}")

        print(f"\n  --- explanation"
              f"{' (SCRIPTED)' if args.fake and not explanation.fell_back else ''} ---")
        for line in explanation.render().splitlines():
            print(f"  {line}")

    print(f"\ntotal wall clock {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())