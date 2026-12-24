"""nullgrade: find eval rows with no real answer that were graded as wrong.

Offline, standard library only. See README.md for the method and its limits.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

__version__ = "0.1.0"

CAUSES = ("error", "truncated", "blocked", "empty", "unparsed", "ungraded", "missing")
EPS = 1e-9
ABSENT = object()

ALIASES = {
    "id": ["id", "doc_id", "item_id", "question_id", "task_id", "example_id", "idx"],
    "model": ["model", "model_name", "model_id", "response.model"],
    "task": ["task", "benchmark", "dataset", "task_name"],
    "correct": ["correct", "is_correct", "score", "acc", "exact_match", "passed"],
    "output": ["output", "completion", "response_text", "prediction", "text",
               "response.choices.0.message.content", "choices.0.message.content",
               "resps.0.0"],
    "answer": ["extracted_answer", "parsed_answer", "extracted", "filtered_resps.0"],
    "finish": ["finish_reason", "stop_reason", "response.choices.0.finish_reason",
               "choices.0.finish_reason", "response.stop_reason",
               "response.incomplete_details.reason", "incomplete_details.reason"],
    "tokens": ["completion_tokens", "output_tokens", "usage.completion_tokens",
               "usage.output_tokens", "response.usage.completion_tokens",
               "response.usage.output_tokens"],
    "cap": ["max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens",
            "request.max_tokens", "params.max_tokens"],
    "error": ["error", "exception", "error_message"],
}
CUT = {"length", "max_tokens", "max_output_tokens", "max_completion_tokens",
       "model_length", "model_context_window_exceeded"}
BLOCK = {"content_filter", "safety", "refusal", "recitation", "blocklist",
         "prohibited_content"}
UNPARSED = {"", "[invalid]", "none", "null", "n/a"}


class InputError(Exception):
    pass


def lookup(row, path):
    """Return the value at a key or dotted path, or ABSENT."""
    if isinstance(row, dict) and path in row:
        return row[path]
    cur = row
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return ABSENT
    return cur


def pick(row, name, fields):
    if name in fields:
        return lookup(row, fields[name])
    fallback = ABSENT
    for path in ALIASES[name]:
        value = lookup(row, path)
        if value is ABSENT:
            continue
        if value is not None:
            return value
        fallback = None
    return fallback


def grade(value, where):
    """Turn a grade into a float in [0, 1], or None when there is no grade."""
    if value is ABSENT or value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "correct", "pass", "passed", "yes", "c"):
            return 1.0
        if text in ("false", "incorrect", "fail", "failed", "no", "i"):
            return 0.0
        if text == "":
            return None
        try:
            value = float(text)
        except ValueError:
            raise InputError("%s: cannot read grade %r" % (where, value))
    if isinstance(value, (bool, int, float)):
        number = float(value)
        if math.isnan(number):
            return None
        if 0 <= number <= 1:
            return number
        raise InputError("%s: grade %r is outside 0 to 1" % (where, value))
    raise InputError("%s: cannot read grade %r" % (where, value))


def as_int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) else None


def classify(row, fields):
    """Return why this row holds no complete answer, or None if it has one."""
    err = pick(row, "error", fields)
    if err is not ABSENT and err not in (None, False, "", {}, []):
        return "error"
    finish = pick(row, "finish", fields)
    reason = finish.strip().lower() if isinstance(finish, str) else ""
    if reason in CUT:
        return "truncated"
    if reason in BLOCK:
        return "blocked"
    if reason == "error":
        return "error"
    tokens = as_int(pick(row, "tokens", fields))
    cap = as_int(pick(row, "cap", fields))
    if not reason and tokens is not None and cap and tokens >= cap:
        return "truncated"
    output = pick(row, "output", fields)
    if output is None or (isinstance(output, str) and not output.strip()):
        return "empty"
    answer = pick(row, "answer", fields)
    if answer is None:
        return "unparsed"
    if isinstance(answer, str) and answer.strip().lower() in UNPARSED:
        return "unparsed"
    return None


def load(specs, fields):
    """Read files into {task: {model: {key: record}}}."""
    data = defaultdict(lambda: defaultdict(dict))
    for spec in specs:
        name, path = None, spec
        if "=" in spec and not os.path.exists(spec):
            name, path = spec.split("=", 1)
        try:
            with open(path, encoding="utf-8-sig") as handle:
                lines = handle.readlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise InputError("cannot read %s: %s" % (path, exc))
        stem = os.path.splitext(os.path.basename(path))[0]
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            where = "%s:%d" % (path, number)
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise InputError("%s: not JSON: %s" % (where, exc))
            if not isinstance(row, dict):
                raise InputError("%s: expected a JSON object" % where)
            ident = pick(row, "id", fields)
            if ident is ABSENT or ident is None:
                raise InputError("%s: no item id (use --field id=NAME)" % where)
            found = pick(row, "correct", fields)
            cause = classify(row, fields)
            if found is ABSENT and cause is None:
                raise InputError("%s: no grade (use --field correct=NAME)" % where)
            score = grade(found, where)
            if score is None and cause is None:
                cause = "ungraded"
            model = pick(row, "model", fields)
            model = name or (str(model) if model not in (ABSENT, None) else stem)
            task = pick(row, "task", fields)
            task = str(task) if task not in (ABSENT, None) else "all"
            # lm-evaluation-harness writes one row per answer filter.
            if isinstance(row.get("filter"), str) and "filtered_resps" in row:
                task += "/" + row["filter"]
            bucket = data[task][model]
            repeat = 0
            while (str(ident), repeat) in bucket:
                repeat += 1
            finish = pick(row, "finish", fields)
            bucket[(str(ident), repeat)] = {
                "score": score, "cause": cause, "where": where,
                "tokens": as_int(pick(row, "tokens", fields)),
                "has_finish": isinstance(finish, str) and bool(finish.strip()),
            }
    if not data:
        raise InputError("no rows found")
    return data


def suspect_cap(records):
    """Infer a token cap when many rows stop at the very same maximum length.

    Only used when no row states a finish reason. Needs at least 3 rows, and at
    least 2 percent of rows, exactly at the maximum. Maximums under 64 tokens are
    ignored because short answers often share a length.
    """
    if any(r["has_finish"] for r in records):
        return None
    lengths = [r["tokens"] for r in records if r["tokens"]]
    if not lengths:
        return None
    top = max(lengths)
    hits = lengths.count(top)
    if top >= 64 and hits >= 3 and hits >= 0.02 * len(lengths) and hits < len(lengths):
        return top
    return None


def summarize(records, keys):
    """Score one model over every item that any model saw."""
    cap = suspect_cap(records.values())
    counts, examples = Counter(), []
    known, gains, answered = 0.0, [], {}
    given = []
    lucky = 0
    for key in keys:
        rec = records.get(key)
        if rec is None:
            counts["missing"] += 1
            gains.append(1.0)
            continue
        cause = rec["cause"]
        if cause is None and cap and rec["tokens"] == cap:
            cause = "truncated"
        score = rec["score"]
        if score is not None:
            given.append(score)
        if cause is None:
            answered[key] = score
            known += score
            continue
        if score is not None and score >= 1 - EPS:
            # Marked right anyway, so nothing was lost on this row.
            # Kept out of the answered-only score: keeping cut-off rows only when
            # they were right would bias it upward.
            lucky += 1
            known += score
            continue
        counts[cause] += 1
        known += score or 0.0
        gains.append(1.0 - (score or 0.0))
        examples.append({"id": key[0], "cause": cause, "where": rec["where"]})
    total = len(keys)
    return {
        "items": total,
        "reported": sum(given) / len(given) if given else None,
        "low": known / total,
        "high": (known + sum(gains)) / total,
        "answered_only": sum(answered.values()) / len(answered) if answered else None,
        "no_answer": len(gains),
        "no_answer_rate": len(gains) / total,
        "causes": {c: counts[c] for c in CAUSES if counts[c]},
        "correct_despite_problem": lucky,
        "suspected_cap": cap,
        "examples": examples,
        "_answered": answered, "_known": known, "_gains": sorted(gains, reverse=True),
    }


def compare(name_a, a, name_b, b):
    """Ask whether the reported leader stays ahead whatever the lost rows hold."""
    if a["reported"] is None or b["reported"] is None:
        return None
    if b["reported"] > a["reported"]:
        name_a, a, name_b, b = name_b, b, name_a, a
    out = {"leader": name_a, "other": name_b, "lead": a["reported"] - b["reported"],
           "worst_lead": a["low"] - b["high"], "best_lead": a["high"] - b["low"]}
    shared = [k for k in a["_answered"] if k in b["_answered"]]
    out["shared_items"] = len(shared)
    diff = None
    if shared:
        diff = sum(a["_answered"][k] - b["_answered"][k] for k in shared) / len(shared)
    out["shared_lead"] = diff
    gap, need = a["_known"] - b["_known"], 0
    for gain in b["_gains"]:
        if gap <= EPS:
            break
        gap -= gain
        need += 1
    out["needed_to_tie"] = need if gap <= EPS else None
    out["other_no_answer"] = b["no_answer"]
    if out["lead"] <= EPS:
        out["verdict"] = "tie"
    elif diff is not None and diff < -EPS:
        out["verdict"] = "reversed"
    elif out["worst_lead"] > EPS:
        out["verdict"] = "holds"
    else:
        out["verdict"] = "open"
    return out


def analyze(data):
    tasks = []
    for task in sorted(data):
        models = data[task]
        keys = sorted(set().union(*models.values()))
        stats = {m: summarize(models[m], keys) for m in models}
        order = sorted(stats, key=lambda m: (-(stats[m]["reported"] or 0), m))
        pairs = []
        for i, first in enumerate(order):
            for second in order[i + 1:]:
                pair = compare(first, stats[first], second, stats[second])
                if pair:
                    pairs.append(pair)
        clean = {m: {k: v for k, v in stats[m].items() if k[0] != "_"} for m in order}
        tasks.append({"task": task, "models": clean, "pairs": pairs})
    return {"version": __version__, "tasks": tasks}


def pct(value):
    return "n/a" if value is None else "%.1f" % (100 * value)


def pair_text(p):
    head = "%s over %s by %s" % (p["leader"], p["other"], pct(p["lead"]))
    if p["verdict"] == "tie":
        return head + ": reported scores are equal"
    if p["verdict"] == "holds":
        return head + ": still ahead by %s in the worst case" % pct(p["worst_lead"])
    if p["verdict"] == "reversed":
        return head + ": %s leads by %s on the %d items both answered" % (
            p["other"], pct(-p["shared_lead"]), p["shared_items"])
    need = p["needed_to_tie"]
    if need == 0:
        return head + ": the lead is gone once missing items count as wrong"
    return head + ": a tie needs %d of %s's %d lost answers to be right" % (
        need, p["other"], p["other_no_answer"])


def render(report, show):
    out = []
    for task in report["tasks"]:
        out.append("task: %s" % task["task"])
        width = max([5] + [len(m) for m in task["models"]])
        out.append("  %-*s  %8s  %13s  %8s  %s" % (
            width, "model", "reported", "possible", "answered", "no answer"))
        for name, s in task["models"].items():
            why = ", ".join("%s %d" % kv for kv in s["causes"].items())
            lost = "%d/%d" % (s["no_answer"], s["items"]) + (" (%s)" % why if why else "")
            out.append("  %-*s  %8s  %13s  %8s  %s" % (
                width, name, pct(s["reported"]),
                pct(s["low"]) + " to " + pct(s["high"]), pct(s["answered_only"]), lost))
            if s["suspected_cap"]:
                out.append("    note: no finish reasons; rows at exactly %d tokens are "
                           "assumed cut off" % s["suspected_cap"])
            for ex in s["examples"][:show]:
                out.append("    %-9s id %s  %s" % (ex["cause"], ex["id"], ex["where"]))
        for p in task["pairs"]:
            out.append("  %-8s  %s" % (p["verdict"].upper(), pair_text(p)))
        out.append("")
    return "\n".join(out).rstrip()


def parse_field(text):
    name, sep, path = text.partition("=")
    if not sep or name not in ALIASES or not path:
        raise argparse.ArgumentTypeError(
            "expected NAME=PATH with NAME in " + ", ".join(sorted(ALIASES)))
    return name, path


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="nullgrade",
        description="Find eval rows with no real answer that were graded as wrong, "
                    "and check whether they decide the ranking.")
    ap.add_argument("files", nargs="+", metavar="[MODEL=]FILE",
                    help="JSONL eval logs, one graded item per line")
    ap.add_argument("--field", action="append", type=parse_field, default=[],
                    metavar="NAME=PATH", help="where a value lives, e.g. correct=eval.ok")
    ap.add_argument("--show", type=int, default=0, metavar="N",
                    help="list up to N lost rows per model")
    ap.add_argument("--format", choices=("text", "json"), default="text")
    ap.add_argument("--fail-on", choices=("none", "reversed", "open"), default="none",
                    help="exit 1 on this verdict; open also covers reversed")
    ap.add_argument("--max-no-answer", type=float, metavar="PCT",
                    help="exit 1 if any model lost more than PCT percent of items")
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args(argv)
    try:
        report = analyze(load(args.files, dict(args.field)))
    except InputError as exc:
        print("nullgrade: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.format == "json"
          else render(report, max(0, args.show)))
    bad = {"none": (), "reversed": ("reversed",), "open": ("open", "reversed")}[args.fail_on]
    failed = any(p["verdict"] in bad for t in report["tasks"] for p in t["pairs"])
    if args.max_no_answer is not None:
        failed = failed or any(100 * s["no_answer_rate"] > args.max_no_answer + EPS
                               for t in report["tasks"] for s in t["models"].values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
