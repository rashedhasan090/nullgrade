"""Write three small synthetic eval logs. All data here is made up."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
N = 50


def write(name, wrong, cut=(), errors=()):
    with open(os.path.join(HERE, name + ".jsonl"), "w", encoding="utf-8") as out:
        for i in range(N):
            row = {"id": "q%02d" % i, "model": name, "output": "Answer: %d" % i,
                   "finish_reason": "stop", "correct": i not in wrong}
            if i in cut:
                row.update(output="Let me check each case. First,",
                           finish_reason="length", correct=False)
            if i in errors:
                row.update(output="", finish_reason=None, error="429 rate limited",
                           correct=False)
            out.write(json.dumps(row) + "\n")


write("terse", wrong=set(range(0, 12)))
write("thinker", wrong=set(range(0, 5)), cut=set(range(38, 48)), errors={48, 49})
write("baseline", wrong=set(range(0, 30)), cut={49})
