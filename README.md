# wdk-review-action

A small fine-tuned model (Granite 4.2 3B + LoRA, 4-bit GGUF, run by Ollama on the CPU) reviews what a pull request
changes against the WDK review skills (jsdocs, tests, errors, dts) and comments on the lines:

> **[R3](https://github.com/tetherto/wdk-agent-skills/blob/main/skills/reviews/wdk-review-jsdocs/SKILL.md#r3-dash-separator-required-in-property-and-param)** Missing dash between the name and the description.

Rules come from [wdk-agent-skills](https://github.com/tetherto/wdk-agent-skills) (`wdk-review-jsdocs`, `wdk-review-tests`,
`wdk-review-errors`, `wdk-review-dts`). Each rule has a switch in `rules.json`: **on** (normal comment), **advisory**
(posted as a suggestion, never fails the check) or **off**, plus a confidence threshold; rules are switched on only
after passing their gate (>= 99.9% of clean code left alone). The model sees one JSDoc block / test, or a pack
(a method with its body, a test suite, the PR diff of a public API, or code plus facts a script reads from other files
and `node_modules`; the action runs `npm ci --ignore-scripts` for that, never executing the PR's code).

## Use

Two files in a WDK repo, copied as they are:

`.github/workflows/wdk-review.yml` reviews the PR (read-only, also for PRs from forks):

```yaml
name: WDK review
on:
  pull_request:
    branches: [main, develop]
jobs:
  review:
    uses: quocle108/wdk-review-action/.github/workflows/review.yml@v2
    permissions: { contents: read }
```

`.github/workflows/wdk-review-comments.yml` posts the comments (runs after the review with the repo's own token,
never touches the PR's code; it starts working once it is on the default branch):

```yaml
name: WDK review comments
on:
  workflow_run:
    workflows: [WDK review]
    types: [completed]
jobs:
  comments:
    uses: quocle108/wdk-review-action/.github/workflows/comments.yml@v2
    permissions: { actions: read, pull-requests: write }
```

It reviews only the chunks the PR changed. Big PRs are split over several runners in parallel (one per 50 chunks,
at most 16; free on public repos): a 2,000-chunk change takes about 15–20 minutes instead of hours.
Review inputs (`with:`): `max-runners`, `chunks-per-runner`, `comments` (false: warnings on the lines instead),
`fail-on-findings`, `max-chunks`, `model-release`.

Why two workflows: a PR from a fork gets a read-only token, so the review can't comment. The comments workflow runs
with the repo's token, reads only the review's results file and checks every finding (the PR number must belong to
the reviewed commit, a known rule, a line inside the PR's diff; the text is always the rule's own message).

Single runner, no split, no fork support: `- uses: quocle108/wdk-review-action@v2` as a step after
`actions/checkout` (with `fetch-depth: 0`), with `pull-requests: write`.

## What's inside

- `review_pr.py`: finds the changed chunks, asks the model, posts the review (standard Python 3 only).
- `chunks.py`, `engine.py`: cut files into chunks exactly like the training data. `engine.py` is used only to cut
  chunks and to skip the ones the model was never trained on; findings come from the model alone.
- `messages.json`: the official message and skill link of every rule; `rules.json`: the per-rule switch and threshold.
- `facts.py`, `facts4.py`: read facts from other files and the PR diff (parent `@throws`, exports, imports, .d.ts).
- The model is in the release `model-v12` (split into parts because of GitHub's 2 GB file limit); it is cached
  per repo after the first run.
