"""Step 15: run the 42-question evaluation of the analyst assistant.

    python3 scripts/run_assistant_eval.py                      # Opus 5.6 (about $1-2)
    python3 scripts/run_assistant_eval.py --model claude-haiku-5-5   # cheap comparison (a few pence)
    python3 scripts/run_assistant_eval.py --limit 5            # quick smoke test
    python3 scripts/run_assistant_eval.py --rescore            # re-score the saved answers, no API calls

Writes results/assistant_eval_<model>.csv (one row per question, scores only)
and data/eval/<model>.jsonl (full answers and tool calls, not committed).
"""
import argparse
import json
import time

import pandas as pd

from air_picture.assistant import MODEL, ask
from air_picture.assistant_eval import DEGRADED, NORMAL, QUESTIONS, build_tools, score
from air_picture.data import REPO_ROOT

# Rough list prices in $ per million tokens (input, output), for the cost line only.
PRICES = {"claude-opus-5-6": (4.0, 20.0), "claude-opus-5-5": (4.0, 20.0),
          "claude-sonnet-5-6": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=MODEL)
parser.add_argument("--effort", default="medium")
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--rescore", action="store_true",
                    help="score the answers saved by the last run again (after a scorer fix), no API calls")
args = parser.parse_args()

log_path = REPO_ROOT / "data" / "eval" / f"{args.model}.jsonl"
log_path.parent.mkdir(parents=True, exist_ok=True)
rows, tokens_in, tokens_out = [], 0, 0


def record(n, item, result, seconds):
    global tokens_in, tokens_out
    s = score(item, result)
    tokens_in += result["usage"]["input_tokens"]
    tokens_out += result["usage"]["output_tokens"]
    rows.append({"n": n, "kind": item["kind"], "question": item["question"], **s,
                 "ungrounded_numbers": " ".join(f"{v:g}" for v in s["ungrounded_numbers"]),
                 "wrong_directions": "; ".join(s["wrong_directions"]),
                 "tool_calls": len(result["tool_calls"]), "seconds": seconds})
    print(f"{n:2d} {item['kind']:12s} {'PASS' if s['pass'] else 'fail'}  {item['question'][:60]}")
    return s


if args.rescore:
    # The saved item is ignored on purpose: the current QUESTIONS (same order) are used,
    # so a fixed question or checker applies to the old answers.
    saved = [json.loads(line) for line in open(log_path)]
    for n, (item, entry) in enumerate(zip(QUESTIONS, saved), 1):
        assert item["question"] == entry["item"]["question"], f"question {n} changed since the run"
        record(n, item, entry["result"], entry["seconds"] if "seconds" in entry else None)
else:
    tools = {"normal": build_tools(NORMAL), "degraded": build_tools(DEGRADED)}
    items = QUESTIONS[:args.limit] if args.limit else QUESTIONS
    with open(log_path, "w") as log:
        for n, item in enumerate(items, 1):
            start = time.time()
            result = ask(item["question"], tools=tools["degraded" if item["kind"] == "degraded" else "normal"],
                         model=args.model, effort=args.effort)
            seconds = round(time.time() - start, 1)
            s = record(n, item, result, seconds)
            log.write(json.dumps({"item": item, "result": result, "score": s, "seconds": seconds},
                                 default=str) + "\n")

table = pd.DataFrame(rows)
checks = ["pass", "retrieval", "cited", "valid_cites", "grounded", "directions", "content", "declines"]
for c in checks:
    if c in table:
        table[c] = table[c].map({True: 1.0, False: 0.0})   # blank (NaN) where a check doesn't apply
table.to_csv(REPO_ROOT / "results" / f"assistant_eval_{args.model}.csv", index=False)
summary = table.groupby("kind")[[c for c in checks if c in table]].mean()
summary.loc["ALL"] = table[[c for c in checks if c in table]].mean()
summary.insert(0, "questions", table.groupby("kind").size().reindex(summary.index).fillna(len(table)).astype(int))
pd.set_option("display.width", 200)
print("\nShare passing each check (blank = check doesn't apply):")
print(summary.round(2).to_string())
pin, pout = PRICES.get(args.model, (0, 0))
print(f"\ntokens in/out: {tokens_in:,}/{tokens_out:,}, about ${tokens_in / 1e6 * pin + tokens_out / 1e6 * pout:.2f}")
fails = table[table["pass"] == 0]
if len(fails):
    print("\nFailed questions (full answers in data/eval/):")
    for _, r in fails.iterrows():
        bad = [c for c in checks[1:] if c in r and r[c] == 0]
        print(f"  {r['n']:2d} {r['question'][:70]}  -> {', '.join(bad)} {r['ungrounded_numbers']} {r['wrong_directions']}")
        