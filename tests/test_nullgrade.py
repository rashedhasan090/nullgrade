import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import nullgrade as ng  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def write(self, name, rows):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write((row if isinstance(row, str) else json.dumps(row)) + "\n")
        return path

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ng.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def report(self, *specs):
        return ng.analyze(ng.load(specs, {}))["tasks"]


def rows(grades, cut=()):
    return [{"id": i, "correct": g, "output": "x",
             "finish_reason": "length" if i in cut else "stop"}
            for i, g in enumerate(grades)]


class Classify(unittest.TestCase):
    def check(self, expected, **row):
        self.assertEqual(ng.classify(row, {}), expected)

    def test_finish_reasons(self):
        self.check("truncated", output="x", finish_reason="length")
        self.check("truncated", output="x", stop_reason="max_tokens")
        self.check("truncated", output="x", finish_reason="MAX_TOKENS")
        self.check("blocked", output="x", finish_reason="content_filter")
        self.check("blocked", output="x", stop_reason="refusal")
        self.check(None, output="x", finish_reason="stop")

    def test_error_wins(self):
        self.check("error", output="", error="timeout", finish_reason="length")
        self.check(None, output="x", error=None)

    def test_tokens_at_cap(self):
        self.check("truncated", output="x", completion_tokens=512, max_tokens=512)
        self.check(None, output="x", completion_tokens=511, max_tokens=512)

    def test_stated_stop_beats_token_count(self):
        self.check(None, output="x", finish_reason="stop",
                   completion_tokens=512, max_tokens=512)

    def test_empty_and_unparsed(self):
        self.check("empty", output="  ")
        self.check("empty", output=None)
        self.check("unparsed", output="x", extracted_answer=None)
        self.check("unparsed", resps=[["x"]], filtered_resps=["[invalid]"])
        self.check(None, output="x", extracted_answer=0)

    def test_no_output_field_is_not_empty(self):
        self.check(None, finish_reason="stop")

    def test_nested_api_response(self):
        self.check("truncated", response={"choices": [
            {"finish_reason": "length", "message": {"content": "x"}}]})


class Grades(unittest.TestCase):
    def test_values(self):
        for value, want in ((True, 1), (False, 0), ("C", 1), ("I", 0), ("0.5", .5),
                            (None, None), (float("nan"), None)):
            self.assertEqual(ng.grade(value, "f:1"), want)

    def test_out_of_range(self):
        with self.assertRaises(ng.InputError):
            ng.grade(85, "f:1")


class Bounds(Base):
    def test_range(self):
        path = self.write("a.jsonl", rows([1, 1, 0, 0], cut=[3]))
        s = self.report(path)[0]["models"]["a"]
        self.assertEqual((s["reported"], s["low"], s["high"]), (.5, .5, .75))
        self.assertAlmostEqual(s["answered_only"], 2 / 3)
        self.assertEqual(s["causes"], {"truncated": 1})

    def test_correct_truncated_row_is_kept(self):
        path = self.write("a.jsonl", rows([1, 0], cut=[0]))
        s = self.report(path)[0]["models"]["a"]
        self.assertEqual((s["no_answer"], s["correct_despite_problem"]), (0, 1))
        self.assertEqual((s["low"], s["answered_only"]), (.5, 0))

    def test_partial_credit(self):
        path = self.write("a.jsonl", rows([1, .25], cut=[1]))
        s = self.report(path)[0]["models"]["a"]
        self.assertEqual((s["low"], s["high"]), (.625, 1.0))

    def test_ungraded(self):
        path = self.write("a.jsonl", [{"id": 1, "correct": 1}, {"id": 2, "correct": None}])
        s = self.report(path)[0]["models"]["a"]
        self.assertEqual((s["reported"], s["low"], s["high"]), (1, .5, 1))
        self.assertEqual(s["causes"], {"ungraded": 1})

    def test_error_row_needs_no_grade(self):
        path = self.write("a.jsonl", [{"id": 1, "correct": 1}, {"id": 2, "error": "429"}])
        self.assertEqual(self.report(path)[0]["models"]["a"]["causes"], {"error": 1})

    def test_inferred_cap(self):
        data = [{"id": i, "correct": 0, "completion_tokens": t}
                for i, t in enumerate([10, 20, 256, 256, 256])]
        s = self.report(self.write("a.jsonl", data))[0]["models"]["a"]
        self.assertEqual((s["suspected_cap"], s["no_answer"]), (256, 3))

    def test_no_inferred_cap_for_two_rows_or_known_finish(self):
        data = [{"id": i, "correct": 0, "completion_tokens": t}
                for i, t in enumerate([10, 256, 256])]
        s = self.report(self.write("a.jsonl", data))[0]["models"]["a"]
        self.assertIsNone(s["suspected_cap"])
        data = [{"id": i, "correct": 0, "completion_tokens": t, "finish_reason": "stop"}
                for i, t in enumerate([10, 256, 256, 256])]
        s = self.report(self.write("b.jsonl", data))[0]["models"]["b"]
        self.assertIsNone(s["suspected_cap"])


    def test_short_answers_are_not_a_cap(self):
        data = [{"id": i, "correct": 0, "completion_tokens": t}
                for i, t in enumerate([1, 1, 2, 2, 2])]
        s = self.report(self.write("a.jsonl", data))[0]["models"]["a"]
        self.assertIsNone(s["suspected_cap"])


class Pairs(Base):
    def pair(self, a, b):
        return self.report(self.write("a.jsonl", a), self.write("b.jsonl", b))[0]["pairs"][0]

    def test_holds(self):
        p = self.pair(rows([1, 1, 1, 1]), rows([1, 0, 0, 0], cut=[3]))
        self.assertEqual((p["verdict"], p["worst_lead"]), ("holds", .5))
        self.assertIsNone(p["needed_to_tie"])

    def test_open(self):
        p = self.pair(rows([1, 1, 1, 0]), rows([1, 1, 0, 0], cut=[2, 3]))
        self.assertEqual((p["verdict"], p["needed_to_tie"]), ("open", 1))

    def test_reversed(self):
        p = self.pair(rows([0, 1, 1, 1]), rows([1, 1, 0, 0], cut=[2, 3]))
        self.assertEqual((p["verdict"], p["leader"]), ("reversed", "a"))
        self.assertEqual(p["shared_lead"], -.5)

    def test_tie(self):
        self.assertEqual(self.pair(rows([1, 0]), rows([0, 1]))["verdict"], "tie")

    def test_dropped_rows_inflate_score(self):
        p = self.pair(rows([1, 1]), rows([1, 1, 1, 0]))
        self.assertEqual((p["leader"], p["verdict"], p["needed_to_tie"]), ("a", "open", 0))

    def test_no_shared_answers(self):
        p = self.pair(rows([1, 1]), rows([0, 0], cut=[0, 1]))
        self.assertEqual((p["shared_items"], p["verdict"]), (0, "open"))


class Loading(Base):
    def test_model_and_task_fields(self):
        path = self.write("log.jsonl", [
            {"id": 1, "model": m, "task": t, "correct": 1} for m in "xy" for t in "pq"])
        got = self.report(path)
        self.assertEqual([t["task"] for t in got], ["p", "q"])
        self.assertEqual(list(got[0]["models"]), ["x", "y"])

    def test_model_prefix_and_repeats(self):
        path = self.write("log.jsonl", [{"id": 1, "correct": 1}, {"id": 1, "correct": 0}])
        s = self.report("mine=" + path)[0]["models"]["mine"]
        self.assertEqual((s["items"], s["reported"]), (2, .5))

    def test_lm_eval_filters_are_split(self):
        path = self.write("m.jsonl", [
            {"doc_id": 0, "resps": [["x"]], "filtered_resps": [r], "filter": f,
             "exact_match": 0.0} for f, r in (("strict", "[invalid]"), ("loose", "7"))])
        got = {t["task"]: t["models"]["m"]["no_answer"] for t in self.report(path)}
        self.assertEqual(got, {"all/strict": 1, "all/loose": 0})


class Cli(Base):
    def test_exit_codes(self):
        a = self.write("a.jsonl", rows([1, 1, 1, 0]))
        b = self.write("b.jsonl", rows([1, 1, 0, 0], cut=[2, 3]))
        self.assertEqual(self.run_cli(a, b)[0], 0)
        self.assertEqual(self.run_cli(a, b, "--fail-on", "open")[0], 1)
        self.assertEqual(self.run_cli(a, b, "--fail-on", "reversed")[0], 0)
        self.assertEqual(self.run_cli(a, b, "--max-no-answer", "50")[0], 0)
        self.assertEqual(self.run_cli(a, b, "--max-no-answer", "49")[0], 1)

    def test_bad_input(self):
        for content in ("{nope", "[1]", '{"correct": 1}', '{"id": 1}'):
            code, _, err = self.run_cli(self.write("x.jsonl", [content]))
            self.assertEqual(code, 2, content)
            self.assertIn("x.jsonl:1", err)
        self.assertEqual(self.run_cli("/no/such/file")[0], 2)
        self.assertEqual(self.run_cli(self.write("e.jsonl", []))[0], 2)

    def test_field_mapping_json_and_show(self):
        path = self.write("a.jsonl", [{"id": 1, "eval": {"ok": False}, "why": "length"}])
        flags = ["--field", "correct=eval.ok", "--field", "finish=why"]
        code, out, _ = self.run_cli(path, *flags, "--format", "json")
        self.assertEqual(json.loads(out)["tasks"][0]["models"]["a"]["no_answer"], 1)
        self.assertIn("a.jsonl:1", self.run_cli(path, *flags, "--show", "1")[1])

    def test_example_files(self):
        ex = os.path.join(ROOT, "examples")
        code, out, _ = self.run_cli(*[os.path.join(ex, f) for f in
                                      ("terse.jsonl", "thinker.jsonl", "baseline.jsonl")])
        self.assertEqual(code, 0)
        self.assertIn("REVERSED  terse over thinker", out)
        self.assertIn("HOLDS     terse over baseline", out)


if __name__ == "__main__":
    unittest.main()
