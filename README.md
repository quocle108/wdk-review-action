# wdk-review-action

A small fine-tuned model (Granite 4.2 3B + LoRA, 4-bit GGUF, run by Ollama on the CPU) reviews the JSDoc and unit
tests a pull request changes, and comments on the lines:

> **[R3](https://github.com/tetherto/wdk-agent-skills/blob/main/skills/reviews/wdk-review-jsdocs/SKILL.md#r3-dash-separator-required-in-property-and-param)** Missing dash between the name and the description.

Rules come from [wdk-agent-skills](https://github.com/tetherto/wdk-agent-skills) (`wdk-review-jsdocs`, `wdk-review-tests`).

## Use

`.github/workflows/wdk-review.yml` in a WDK repo:

```yaml
name: WDK review
on: pull_request
jobs:
  review:
    uses: quocle108/wdk-review-action/.github/workflows/review.yml@v1
    permissions: { contents: read, pull-requests: write }
```

It reviews only the chunks the PR changed. Big PRs are split over several runners in parallel (one per 50 chunks,
at most 16; free on public repos): a 2,000-chunk change takes about 15 minutes instead of hours.
Inputs (`with:`): `max-runners`, `chunks-per-runner`, `fail-on-findings`, `max-chunks`, `model-release`.

Single runner, without splitting: use the action directly as a step after `actions/checkout` (with `fetch-depth: 0`):
`- uses: quocle108/wdk-review-action@v1`.

## What's inside

- `review_pr.py`: finds the changed chunks, asks the model, posts the review (standard Python 3 only).
- `chunks.py`, `engine.py`: cut files into chunks exactly like the training data. `engine.py` is used only to cut
  chunks and to skip the ones the model was never trained on; findings come from the model alone.
- `messages.json`: the official message and skill link of every rule.
- The model is in the release `model-v6` (split into parts because of GitHub's 2 GB file limit); it is cached
  per repo after the first run.
