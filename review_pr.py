"""WDK JSDoc + unit-test reviewer for CI: the fine-tuned model reviews the chunks a pull request changed.

  python3 review_pr.py --base origin/main                 # review the chunks touched by base...HEAD and report
  python3 review_pr.py --all                              # every chunk in the repo
  python3 review_pr.py --files src/wallet.js              # every chunk of these files

Big PRs are split over several runners (the shared workflow does this):
  python3 review_pr.py --base B --head H --plan           # count chunks, choose N runners -> GITHUB_OUTPUT
  python3 review_pr.py --base B --head H --shard 2 --shards 8 --out f2.json   # review every 8th chunk, from #2
  python3 review_pr.py --base B --head H --post DIR --pr 12                  # merge DIR/*.json and report

Steps:
  1. git diff -> changed files and lines (only src/**/*.js, index.js, test*/**/*.test.js, types/**/*.d.ts); a pure deletion touches the
     lines around the gap
  2. cut each changed file into chunks exactly like the training data (chunks.py), keep chunks that touch a changed line
  3. ask the model (Ollama, raw prompt = the training format, JSON schema forced) about each chunk
  4. report: one short comment per finding on its line, "**[R3](rule link)** message" (with --pr and GITHUB_TOKEN; the
     bot's older comments are deleted first, comments go in batches of 50 with retries). Findings GitHub can't
     comment on become plain warnings. The job summary always has the full table.
Only standard Python 3 is needed (no pip install). Exit code: 0, or 1 with --fail-on-findings when anything is found.
"""
import argparse, glob, json, math, os, re, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chunks as C  # noqa: E402

SYSTEM = {   # must be the same text as in training (dataset/dataset.py SYSTEM)
    "jsdoc": "Review this WDK code chunk for JSDoc rule violations (wdk-review-jsdocs). Answer with JSON findings.",
    "tests": "Review this WDK unit test for test rule violations (wdk-review-tests). Answer with JSON findings.",
    "dts": "Review this WDK .d.ts declaration for type definition rule violations (wdk-review-dts). Answer with JSON findings.",
    "testsuite": "Review this WDK test suite for test rule violations (wdk-review-tests). Answer with JSON findings.",
    "testcov": "Review this WDK class's public methods for missing unit tests (wdk-review-tests). Answer with JSON findings.",
    "method": "Review this WDK method for JSDoc and error rule violations (wdk-review-jsdocs, wdk-review-errors). Answer with JSON findings.",
    "contract": "Review this WDK class member against its super-class contract (wdk-review-jsdocs, wdk-review-errors). Answer with JSON findings.",
    "imports": "Review this WDK file's type imports (wdk-review-jsdocs). Answer with JSON findings.",
    "dtspair": "Review this WDK .d.ts declaration against its JavaScript source (wdk-review-jsdocs). Answer with JSON findings.",
    "exports": "Review whether the types this WDK public member references are exported (wdk-review-dts). Answer with JSON findings.",
    "typesindex": "Review this WDK index.js's type re-exports against types/index.d.ts (wdk-review-dts). Answer with JSON findings.",
    "dtsfile": "Review this WDK .d.ts file for internal types (wdk-review-dts). Answer with JSON findings.",
    "mocks": "Review this WDK unit test file's module mocks (wdk-review-tests). Answer with JSON findings.",
    "dtsdiff": "Review this WDK pull request change of a public member against its .d.ts declaration (wdk-review-dts). Answer with JSON findings.",
    "deprecdiff": "Review this WDK pull request's newly deprecated type (wdk-review-jsdocs). Answer with JSON findings.",
    "throwdiff": "Review this WDK pull request's changed error guards (wdk-review-errors). Answer with JSON findings.",
}
# phase 3 (data-v14): fact packs = code + FACTS that ci/facts.py looks up in other files, node_modules (`npm ci` first)
# and sibling WDK checkouts (WDK_REVIEW_SIBLINGS); contract R8 E1 E2 E4, imports R10 R24, dtspair R23, exports TD3 TD4
# TD5 TD6, typesindex TD2, dtsfile TD6, mocks R9
FACT_KINDS = ("contract", "imports", "dtspair", "exports", "typesindex", "dtsfile", "mocks")
# phase 4 (data-v15): PR-diff packs = the head code + FACTS that ci/facts4.py reads from the PR's base side (git):
# dtsdiff TD1 (TD9 is reported as TD1), deprecdiff R35, throwdiff E5. Only with --base (they need the diff).
DIFF_KINDS = ("dtsdiff", "deprecdiff", "throwdiff")
PACK_KINDS = ("testsuite", "testcov", "method") + FACT_KINDS + DIFF_KINDS   # method: phase 2 (data-v13)
# the official message per rule (from <kind>/<rule>/rule.yaml) and a link to the rule in the skill (wdk-agent-skills);
# regenerate with check_same.py. The model picks the rule and line; the text shown to people is always the rule's
# own message, never the model's wording.
MESSAGES = json.load(open(os.path.join(HERE, "messages.json")))
# the rules each input kind was trained on: messages.json holds exactly the rule.yaml files with status "trained"
# (check_same.py rewrites it), keyed "<kind>/<rule>". A finding whose rule is not in its kind's set is noise (round 10:
# R4, a "tests" rule, reported inside a testsuite pack) and is dropped.
KIND_RULES = {}
for _key in MESSAGES:
    _kind, _rule = _key.split("/")
    KIND_RULES.setdefault(_kind, set()).add(_rule)
# per-rule switch (rules.json, keyed "<skill>/<rule>", all 63 rules of the 4 skills): "on" = a normal finding,
# "advisory" = posted with an "(advisory)" label and never counted for --fail-on-findings, "off" = dropped. "threshold"
# (default 0.0) = the minimum confidence (the model's probability of reporting a finding in that pack, from Ollama's
# logprobs); a finding of a rule with a threshold > 0 and no readable confidence is dropped (silent when unsure).
RULES = {k: v for k, v in json.load(open(os.path.join(HERE, "rules.json"))).items() if not k.startswith("_")}
TEST_KINDS = ("tests", "testsuite", "testcov", "mocks")


def skill_of(kind, rule):
    """jsdocs / tests / errors / dts: the skill a (kind, rule) finding belongs to (rules.json and comment titles)."""
    return "errors" if rule.startswith("E") else "dts" if rule.startswith("TD") else "tests" if kind in TEST_KINDS else "jsdocs"


def switch(kind, rule):
    """(mode, threshold) of a rule; a rule missing from rules.json is advisory."""
    r = RULES.get(f"{skill_of(kind, rule)}/{rule}") or {}
    return r.get("mode", "advisory"), float(r.get("threshold", 0.0))


SCHEMA = {   # forces valid JSON in the trained shape; the model still decides everything inside it
    "type": "object", "required": ["findings"],
    "properties": {"findings": {"type": "array", "items": {
        "type": "object", "required": ["rule", "line", "message", "suggestion"],
        "properties": {"rule": {"type": "string"}, "line": {"type": "integer"},
                       "message": {"type": "string"}, "suggestion": {"type": "string"}}}}},
}
MARK = "<!-- wdk-review -->"   # marks the bot's own comments, so a new run can remove the old ones


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def diff_lines(base, head, context):
    """{path: new-side line numbers} of the diff base...head (context=0: changed lines; 3: what the PR page shows)."""
    out = {}
    for path in sh("git", "diff", "--name-only", "--diff-filter=AMR", f"{base}...{head}").split():
        lines = set()
        for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@",
                             sh("git", "diff", f"-U{context}", f"{base}...{head}", "--", path), re.M):
            start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            lines |= set(range(start, start + n)) if n else {start, start + 1}   # pure deletion: around the gap
        out[path] = lines
    return out


# ------------------------------------------------------------------ which chunks
def select_chunks(args):
    if args.files:
        targets = {f: None for f in args.files}
    elif args.all:
        targets = {p: None for p in sh("git", "ls-files").split()}
    else:
        targets = diff_lines(args.base, args.head, 0)
    todo = []
    res = C.E.Resolver(".", os.environ.get("WDK_REVIEW_SIBLINGS")) if args.packs else None
    fx = C.FA.Facts(".", os.environ.get("WDK_REVIEW_SIBLINGS")) if args.packs and args.facts else None
    if args.packs and args.diffs and args.base and not (args.files or args.all):   # phase 4: PR-diff packs
        base_rev = sh("git", "merge-base", args.base, args.head).strip()
        for c in C.diff_chunks(base_rev, targets):
            path = c["file"]
            touched = targets.get(path) or set()
            if set(c["nums"]) & touched:
                c["touched"] = touched
                todo.append((path, c))
    for path, touched in sorted(targets.items()):
        if C.kind_of(path) is None or not os.path.exists(path):
            continue
        lines = open(path, encoding="utf-8").read().split("\n")
        for c in C.file_chunks(path, lines):
            if touched is None or set(range(c["start"], c["start"] + len(c["lines"]))) & touched:
                todo.append((path, c))
        for c in (C.pack_chunks(path, lines, res) if res else []):   # round 10: test judgement rules (context packs)
            if touched is None or set(c["nums"]) & touched:
                c["touched"] = touched
                todo.append((path, c))
        for c in C.fact_chunks(path, lines, fx):                     # phase 3: fact packs
            if touched is None or set(c["nums"]) & touched:
                c["touched"] = touched
                todo.append((path, c))
    if len(todo) > args.max_chunks:
        print(f"::warning::{len(todo)} chunks, reviewing only the first {args.max_chunks} (max-chunks)")
        todo = todo[:args.max_chunks]
    return todo


# ------------------------------------------------------------------ the model
def prompt_of(kind, user):
    return (f"<|im_start|>system\n{SYSTEM[kind]}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>")


def confidence_of(logprobs):
    """The probability of the token that opens the first finding (the `{` after `"findings": [`; a token may also carry
    the `[`, as in training/confidence.py), or None."""
    text, opened = "", False
    for t in logprobs or []:
        tok = t.get("token", "")
        m = re.search(r'"findings"\s*:\s*\[(.*)$', text + tok, re.S)
        if m and (opened or m.group(1).strip()):
            rest = m.group(1) if not opened else tok
            if rest.strip():
                return math.exp(t["logprob"]) if rest.lstrip().startswith("{") else None
        opened = opened or bool(m)
        text += tok
    return None


def ask(args, prompt, logprobs=False):
    """The model's answer text (and, with logprobs, the confidence of its first finding), or None."""
    body = {"model": args.model, "prompt": prompt, "raw": True, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 400}}   # packs: <= 2,048 tokens
    if logprobs:
        body["logprobs"] = True
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            got = json.load(urllib.request.urlopen(req, timeout=600))
            return (got["response"], confidence_of(got.get("logprobs"))) if logprobs else got["response"]
        except Exception as e:  # server busy / restarting: try again, then give up on this chunk
            if attempt == 2:
                print(f"::warning::model call failed: {e}", file=sys.stderr)
                return (None, None) if logprobs else None
            time.sleep(5)


def review(args, todo):
    findings, failed, off_kind, switched, t0 = [], 0, 0, 0, time.time()
    for n, (path, c) in enumerate(todo, 1):
        t = time.time()
        pack = c["kind"] in PACK_KINDS
        disp = f"{args.repo_name}/{path}"
        user = C.render_fact(c, disp) if c["kind"] in FACT_KINDS + DIFF_KINDS else \
            C.render_pack(c, disp, args.repo_name) if pack else C.render(c, disp)
        gated = any(switch(c["kind"], r)[1] > 0 for r in KIND_RULES.get(c["kind"], ()))
        raw, conf = ask(args, prompt_of(c["kind"], user), logprobs=True) if gated else (ask(args, prompt_of(c["kind"], user)), None)
        try:
            got = json.loads(raw)["findings"]
        except Exception:
            failed += 1
            continue
        shown = dict(zip(c["nums"], c["lines"])) if pack else \
            {c["start"] + i: l for i, l in enumerate(c["lines"])}
        for f in got:
            if f.get("rule") not in KIND_RULES.get(c["kind"], ()):
                off_kind += 1
                continue   # a rule this kind of input was never trained on (e.g. R4 in a testsuite pack)
            line, msg = f.get("line"), MESSAGES.get(f"{c['kind']}/{f.get('rule')}")
            if not isinstance(line, int) or line not in shown or msg is None:
                continue   # a line outside the chunk or an unknown rule is noise
            if c["kind"] == "testcov" and c.get("touched") is not None and line not in c["touched"]:
                continue   # R10 is about NEW methods: only methods whose declaration the PR changed
            mode, threshold = switch(c["kind"], f["rule"])
            if mode == "off" or (threshold > 0 and (conf is None or conf < threshold)):
                switched += 1
                continue   # rules.json: switched off, or the model was less sure than the rule's threshold
            sugg = (f.get("suggestion") or "").rstrip()
            if sugg.strip() == shown[line].strip():
                sugg = ""  # a "suggestion" that repeats the line suggests nothing
            if (RULES.get(f"{skill_of(c['kind'], f['rule'])}/{f['rule']}") or {}).get("suggestion") is False:
                sugg = ""  # rules.json: this rule's fixes need knowledge the model can't see -> message only
            findings.append({"file": path, "line": line, "rule": f["rule"], "kind": c["kind"],
                             "message": msg["message"], "url": msg["url"], "suggestion": sugg,
                             "advisory": mode == "advisory"})
        print(f"  [{n}/{len(todo)}] {path}:{c.get('start', (c.get('nums') or ['?'])[0])} {c['kind']}  {len(got)} finding(s)  {time.time() - t:.1f}s", flush=True)
    if off_kind:
        print(f"  dropped {off_kind} finding(s) with a rule outside the input kind's trained rules", flush=True)
    if switched:
        print(f"  dropped {switched} finding(s): rule switched off or below its confidence threshold (rules.json)", flush=True)
    return {"chunks": len(todo), "failed": failed, "secs": round(time.time() - t0), "findings": findings}


# ------------------------------------------------------------------ GitHub
def gh_api(method, path, body=None):
    url = path if path.startswith("http") else os.environ.get("GITHUB_API_URL", "https://api.github.com") + path
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(6):
        req = urllib.request.Request(url, data, method=method, headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json",
            "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            text = e.read().lower()
            # 403/429 with a rate-limit hint = "slow down" (GitHub's limit on creating content): wait and retry
            limited = e.code == 429 or (e.code == 403 and (e.headers.get("retry-after") or
                                                           e.headers.get("x-ratelimit-remaining") == "0" or
                                                           b"rate limit" in text))
            busy = e.code in (500, 502, 503, 504) and method in ("GET", "DELETE")   # safe to repeat
            if not (limited or busy) or attempt == 5:
                raise
            wait = int(e.headers.get("retry-after") or (60 if limited else 10))
            print(f"  GitHub {'asks to slow down' if limited else 'is busy'} ({e.code}), waiting {wait}s", flush=True)
            time.sleep(wait)


def pages(path):
    out = []
    for page in range(1, 300):
        got = gh_api("GET", f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        out += got
        if len(got) < 100:
            return out
    return out


def pr_lines(repo, pr):
    """{path: new-side lines GitHub accepts comments on}, from the PR's patches (no checkout of the PR's code)."""
    out = {}
    for f in pages(f"/repos/{repo}/pulls/{pr}/files"):
        lines = set()
        for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", f.get("patch") or "", re.M):
            start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            lines |= set(range(start, start + n))
        out[f["filename"]] = lines
    return out


def comment_body(f):
    body = f"**[{f['rule']}]({f['url']})** " + ("(advisory) " if f.get("advisory") else "") + f["message"]
    if f["suggestion"].strip():
        body += f"\n`{f['suggestion'].strip()}`"
    return body + "\n" + MARK


def post_review(repo, pr, head, findings):
    """Delete the bot's old comments on the PR, post the new ones in reviews of 20 comments.
    After a failed request GitHub may still have created the review, so the bot re-reads its comments and only
    posts what is missing (no duplicates). Returns the findings it could not place on a line."""
    for c in pages(f"/repos/{repo}/pulls/{pr}/comments"):
        if MARK in (c.get("body") or ""):
            gh_api("DELETE", f"/repos/{repo}/pulls/comments/{c['id']}")
    shown = pr_lines(repo, pr)
    inline = [f for f in findings if f["line"] in shown.get(f["file"], ())]
    key = lambda path, line, body: (path, line, body.strip())
    todo, tries = list(inline), 0
    while todo and tries < 5:
        batch = todo[:20]
        try:
            gh_api("POST", f"/repos/{repo}/pulls/{pr}/reviews", {
                "commit_id": head, "event": "COMMENT", "body": "",
                "comments": [{"path": f["file"], "line": f["line"], "side": "RIGHT", "body": comment_body(f)}
                             for f in batch]})
            todo = todo[20:]
            if todo:
                time.sleep(2)   # GitHub asks for a pause between requests that create content
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            tries += 1
            print(f"  GitHub error {e.code} while posting, checking what arrived", flush=True)
            time.sleep(15)
            have = {key(c["path"], c.get("line"), c["body"]) for c in pages(f"/repos/{repo}/pulls/{pr}/comments")
                    if MARK in (c.get("body") or "")}
            todo = [f for f in todo if key(f["file"], f["line"], comment_body(f)) not in have]
    print(f"posted {len(inline) - len(todo)} review comment(s)")
    return [f for f in findings if f not in inline or f in todo]


def esc(s):  # GitHub annotation escaping
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def warnings(findings):
    for f in findings:   # plain-text warnings (GitHub shows at most 10 per step; the summary has them all)
        url = (MESSAGES.get(f"{f['kind']}/{f['rule']}") or {}).get("url", "")
        m = re.search(r"/skills/reviews/([\w-]+)/", url)   # E6 is a jsdoc-kind rule of wdk-review-errors
        skill = m.group(1) if m else f"wdk-review-{skill_of(f['kind'], f['rule'])}"
        text = ("(advisory) " if f.get("advisory") else "") + f["message"] + \
            (f"\nSuggestion: {f['suggestion'].strip()}" if f["suggestion"].strip() else "")
        print(f"::warning file={f['file']},line={f['line']},title={skill} {f['rule']}::{esc(text)}")


def report(args, result):
    """--report comments: post PR comments (fallback: warnings); warnings: only warnings; summary: neither
    (the separate comments workflow posts them). Always: summary table + the results file."""
    findings = sorted(result["findings"], key=lambda f: (f["file"], f["line"]))
    head = sh("git", "rev-parse", args.head).strip() if args.base else ""
    json.dump({"pr": args.pr, "head": head, "findings": findings}, open(args.out, "w"), indent=1)
    if args.report == "comments" and args.pr and args.base and os.environ.get("GITHUB_TOKEN"):
        try:
            warnings(post_review(os.environ["GITHUB_REPOSITORY"], args.pr, head, findings))
        except Exception as e:   # e.g. a fork PR (read-only token): fall back to warnings
            print(f"could not post review comments ({e}); showing warnings instead")
            warnings(findings)
    elif args.report != "summary":
        warnings(findings)

    runners = f" on {result['runners']} runners" if result.get("runners", 1) > 1 else ""
    blocking = [f for f in findings if not f.get("advisory")]
    lines = [f"## WDK review ({args.model})", "",
             f"{result['chunks']} chunk(s) reviewed{runners} in {result['secs'] // 60}m{result['secs'] % 60:02d}s, "
             f"**{len(findings)} finding(s)**" + (f" ({len(findings) - len(blocking)} advisory)" if len(blocking) < len(findings) else "")
             + (f", {result['failed']} chunk(s) without a valid answer" if result["failed"] else ""), ""]
    if findings:
        bar = "\\|"   # (no backslash inside f-string braces: older Pythons reject it)
        lines += ["| File | Line | Rule | Message |", "|---|---|---|---|"]
        lines += [f"| `{f['file']}` | {f['line']} | [{f['rule']}]({f['url']}) | "
                  f"{'(advisory) ' if f.get('advisory') else ''}{f['message'].replace('|', bar)} |" for f in findings]
    summary = "\n".join(lines)
    print("\n" + summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(summary[:1_000_000] + "\n")   # GitHub's 1 MB limit
    sys.exit(1 if blocking and args.fail_on_findings else 0)   # advisory findings never fail the check


def post_from_file(path):
    """The comments workflow (trusted, write token, never runs the PR's code): read the review's results file,
    check every field, post. The file comes from the PR's own run, so for a fork PR it may be tampered with:
    the PR number must belong to the run's head commit, and every finding must be a known rule on a line of the
    PR's diff; the text shown is always our own (messages.json), the suggestion is cut to one short code line."""
    repo, run_head = os.environ["GITHUB_REPOSITORY"], os.environ["WDK_REVIEW_HEAD_SHA"]
    data = json.load(open(path))
    pr = int(data["pr"])
    if gh_api("GET", f"/repos/{repo}/pulls/{pr}")["head"]["sha"] != run_head:
        sys.exit(f"PR #{pr} does not belong to this run's commit {run_head[:7]}: nothing posted")
    shown = pr_lines(repo, pr)
    ok = []
    for f in data["findings"]:
        kind, rule, path, line = f.get("kind"), f.get("rule"), f.get("file"), f.get("line")
        msg = MESSAGES.get(f"{kind}/{rule}")
        if msg is None or not isinstance(line, int) or line not in shown.get(path, ()):
            continue
        mode, _ = switch(kind, rule)   # our own rules.json decides, never the (possibly tampered) results file
        if mode == "off":
            continue
        sugg = re.sub(r"[`\r\n]", "", str(f.get("suggestion") or ""))[:200]
        ok.append({"file": path, "line": line, "rule": rule, "kind": kind, "message": msg["message"],
                   "url": msg["url"], "suggestion": sugg, "advisory": mode == "advisory"})
    print(f"{len(ok)} of {len(data['findings'])} finding(s) passed the checks")
    post_review(repo, pr, run_head, ok[:500])


def output(**kv):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{k}={v}\n" for k, v in kv.items())
    print(" ".join(f"{k}={v}" for k, v in kv.items()))


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", help="base commit/branch of the PR (diff base...head)")
    p.add_argument("--head", default="HEAD")
    p.add_argument("--all", action="store_true", help="review every chunk in the repo")
    p.add_argument("--files", nargs="*", help="review every chunk of these files")
    p.add_argument("--repo-name", default=os.environ.get("GITHUB_REPOSITORY", "").split("/")[-1] or
                   os.path.basename(os.getcwd()), help="shown as the first path part, like in training")
    p.add_argument("--model", default=os.environ.get("WDK_REVIEW_MODEL", "wdk-review"))
    p.add_argument("--url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate"))
    p.add_argument("--max-chunks", type=int, default=3000, help="safety limit")
    p.add_argument("--no-packs", dest="packs", action="store_false",
                   help="skip the context packs (testsuite/testcov: tests R3/R6/R8/R10/R11; method: jsdoc R16/R19/R27/"
                        "R31/R33, errors E7/E8); ship testsuite/testcov only with a data-v11+ model, method packs and "
                        "testsuite R6 only with a data-v13 model")
    p.add_argument("--no-facts", dest="facts", action="store_false",
                   help="skip the phase-3 fact packs (contract: jsdoc R8, errors E1/E2/E4; imports: R10/R24; dtspair: R23; "
                        "exports: TD3/TD4/TD5/TD6; typesindex: TD2; dtsfile: TD6; mocks: tests R9). Ship them only with a "
                        "data-v14 model; run `npm ci` first (the facts read node_modules), set WDK_REVIEW_SIBLINGS for "
                        "WDK packages missing there")
    p.add_argument("--no-diffs", dest="diffs", action="store_false",
                   help="skip the phase-4 PR-diff packs (dtsdiff: dts TD1; deprecdiff: jsdoc R35; throwdiff: errors E5); "
                        "only with --base; ship them only with a data-v15 model")
    p.add_argument("--out", default="wdk-review-findings.json")
    p.add_argument("--fail-on-findings", action="store_true", help="exit 1 on findings of rules that are \"on\" in rules.json "
                   "(advisory findings never fail)")
    p.add_argument("--pr", type=int, help="pull request number: post findings as review comments (needs GITHUB_TOKEN)")
    p.add_argument("--plan", action="store_true", help="only count the chunks and choose the number of runners")
    p.add_argument("--chunks-per-runner", type=int, default=50)
    p.add_argument("--max-runners", type=int, default=16)
    p.add_argument("--shard", type=int, default=0, help="review only chunks shard, shard+shards, ... (0-based)")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--post", metavar="DIR", help="merge the shard results in DIR/*.json and report them")
    p.add_argument("--save-only", action="store_true", help="(a share of a split review) save results for --post")
    p.add_argument("--report", choices=["comments", "warnings", "summary"], default="comments",
                   help="comments: PR comments (fallback warnings); warnings: only warnings; summary: table only")
    p.add_argument("--comments-from", metavar="FILE", help="post the comments of a results file (comments workflow)")
    args = p.parse_args()
    if args.comments_from:
        return post_from_file(args.comments_from)
    if not (args.files or args.all or args.base):
        p.error("give --base, --all or --files")

    if args.post:   # merge the runners' results and report once
        parts = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.post, "**", "*.json"), recursive=True))]
        result = {"chunks": sum(x["chunks"] for x in parts), "failed": sum(x["failed"] for x in parts),
                  "secs": max([x["secs"] for x in parts] or [0]), "runners": len(parts),
                  "findings": [f for x in parts for f in x["findings"]]}
        return report(args, result)

    todo = select_chunks(args)
    if args.plan:
        n = max(1, min(args.max_runners, math.ceil(len(todo) / args.chunks_per_runner)))
        return output(chunks=len(todo), runners=n, shards=json.dumps(list(range(n))))

    todo = todo[args.shard::args.shards]   # every N-th chunk: each runner gets a similar mix of files
    print(f"{len(todo)} chunk(s) to review with {args.model}" +
          (f" (runner {args.shard + 1} of {args.shards})" if args.shards > 1 else ""), flush=True)
    result = review(args, todo)
    if args.shards > 1 or args.save_only:   # a share of a split review: save it for the post step
        json.dump(result, open(args.out, "w"))
        return
    report(args, result)


if __name__ == "__main__":
    main()
