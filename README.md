# nullgrade

Find LLM eval answers that were cut off, errored or never parsed but still graded as wrong, and check whether they decide your ranking.

A model that hits the token limit halfway through its reasoning gives no answer. Most harnesses score that as wrong, the same as a real mistake. In [one published GPQA run](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/blob/main/reports/gpqa-truncation-artifact.md), 153 of 198 answers hit the cap and the model scored 21.7%. With thinking turned off, so that answers fit, it scored 54.5%.

nullgrade reads the logs you already have. It runs offline, calls no model, and needs only Python 3.9 or later.

## Demo

The example logs are synthetic, made by `examples/make_examples.py`.

```console
$ python3 nullgrade.py examples/terse.jsonl examples/thinker.jsonl examples/baseline.jsonl
task: all
  model     reported       possible  answered  no answer
  terse         76.0   76.0 to 76.0      76.0  0/50
  thinker       66.0   66.0 to 90.0      86.8  12/50 (error 2, truncated 10)
  baseline      38.0   38.0 to 40.0      38.8  1/50 (truncated 1)
  REVERSED  terse over thinker by 10.0: thinker leads by 18.4 on the 38 items both answered
  HOLDS     terse over baseline by 38.0: still ahead by 36.0 in the worst case
  HOLDS     thinker over baseline by 28.0: still ahead by 26.0 in the worst case
```

`terse` wins the table by 10 points, but `thinker` lost 12 items to the token cap and API errors. On the 38 items both models answered, `thinker` is ahead.

## Install

```sh
pip install git+https://github.com/rashedhasan090/nullgrade
```

You can also copy `nullgrade.py` and run it directly.

## Use

```sh
nullgrade run_a.jsonl run_b.jsonl            # compare two logs
nullgrade gpt=out/1.jsonl qwen=out/2.jsonl   # name the models yourself
nullgrade runs.jsonl --show 5                # list lost rows with file and line
nullgrade runs.jsonl --format json
nullgrade runs.jsonl --max-no-answer 5 --fail-on reversed   # CI gate
```

Exit codes: 0 is fine, 1 means a gate you set was hit, 2 means the input could not be read.

### Input

JSONL with one graded item per line. Only an item id and a grade from 0 to 1 are required:

```json
{"id": "q7", "model": "m1", "correct": false, "output": "Let me...", "finish_reason": "length"}
```

Common field names are recognised, including nested OpenAI-style and Anthropic-style responses and the sample files written by lm-evaluation-harness. For anything else, point to the field with a dotted path:

```sh
nullgrade log.jsonl --field correct=eval.ok --field finish=meta.why
```

The names are `id`, `model`, `task`, `correct`, `output`, `answer`, `finish`, `tokens`, `cap` and `error`. Rows with a task are reported per task. Repeated ids are matched in file order.

## What counts as no answer

| Cause | Evidence |
| --- | --- |
| error | an error field is set |
| truncated | the finish reason is a length limit, or the token count reached the stated cap |
| blocked | the finish reason is a content filter or a refusal |
| empty | the output is blank |
| unparsed | the extracted answer is null or `[invalid]` |
| ungraded | there is no grade |
| missing | another model has this item and this one does not |

If a log has token counts but no finish reasons, nullgrade looks for a pile-up: at least 3 rows, and 2% of rows, at exactly the longest length seen (64 tokens or more). It treats those as cut off and says so in the output.

## How to read the result

- **reported** is the score as graded, over the rows that have a grade.
- **possible** is the score range if every lost row were wrong, up to if every one were right.
- **answered** is the score on complete answers only.

| Verdict | Meaning |
| --- | --- |
| HOLDS | the leader stays ahead however the lost rows turn out |
| OPEN | the lost rows could erase the lead; the output says how many would need to be right |
| REVERSED | the other model leads on the items both answered |
| TIE | the reported scores are equal |

## What is new here

Some harnesses already count truncated answers. nullgrade takes the next step and asks whether those rows change the conclusion. It combines all seven causes, bounds each score without assuming anything about the lost answers (the idea behind Manski bounds in statistics), and gives each pair of models a verdict. It also catches the opposite error, where dropping failed rows shrinks the denominator and inflates a score.

I did not find another tool that does this, but my search was brief.

## Limits

- Running out of budget can be a fair failure. If your benchmark sets a token limit on purpose, the reported score is the right one.
- The answered score can flatter a model, since cut-off questions are often the hard ones. REVERSED is a reason to rerun with a higher cap, not proof that the order is wrong.
- The ranges cover lost answers only, not sampling noise.
- Refusals written as ordinary text are not detected.
- lm-evaluation-harness samples do not normally carry finish reasons, so only empty and unparsed answers can be found there.

## Tests

```sh
python3 -m unittest discover -s tests
```

## License

MIT
