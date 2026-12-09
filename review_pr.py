"""WDK JSDoc + unit-test reviewer for CI: the fine-tuned model reviews the chunks a pull request changed.

  python3 review_pr.py --base origin/main            # chunks touched by the diff base...HEAD
  python3 review_pr.py --all                         # every chunk in the repo (first run, or a full audit)
  python3 review_pr.py --files src/wallet.js         # every chunk of these files

Steps:
  1. git diff -> changed files and changed line numbers (only src/**/*.js, index.js, test*/**/*.test.js)
  2. cut each changed file into chunks exactly like the training data (chunks.py), keep chunks that touch a changed line
  3. ask the model (Ollama, raw prompt = the training format, JSON schema forced) about each chunk
  4. post one PR review: a short comment per finding on its line, "**[R3](rule link)** message" (with --pr and
     GITHUB_TOKEN; the bot's older comments are deleted first). Findings GitHub can't comment on (line outside the
     diff, or no write permission, e.g. a fork PR) become plain warnings. Also a summary table and findings.json.
Only standard Python 3 is needed (no pip install). Exit code: 0, or 1 with --fail-on-findings when anything is found.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chunks as C  # noqa: E402

SYSTEM = {   # must be the same text as in training (dataset/dataset.py SYSTEM)
    "jsdoc": "Review this WDK code chunk for JSDoc rule violations (wdk-review-jsdocs). Answer with JSON findings.",
    "tests": "Review this WDK unit test for test rule violations (wdk-review-tests). Answer with JSON findings.",
}
# the official message per rule (from <kind>/<rule>/rule.yaml) and a link to the rule in the skill (wdk-agent-skills);
# regenerate with check_same.py. The model picks the rule and line; the text shown to people is always the rule's
# own message, never the model's wording.
MESSAGES = json.load(open(os.path.join(HERE, "messages.json")))
SCHEMA = {   # forces valid JSON in the trained shape; the model still decides everything inside it
    "type": "object", "required": ["findings"],
    "properties": {"findings": {"type": "array", "items": {
        "type": "object", "required": ["rule", "line", "message", "suggestion"],
        "properties": {"rule": {"type": "string"}, "line": {"type": "integer"},
                       "message": {"type": "string"}, "suggestion": {"type": "string"}}}}},
}


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def changed_lines(base, head):
    """{path: set of new-side line numbers added or changed} for files added/modified in base...head."""
    out = {}
    for path in sh("git", "diff", "--name-only", "--diff-filter=AMR", f"{base}...{head}").split():
        if C.kind_of(path) is None:
            continue
        lines = set()
        for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", sh("git", "diff", "-U0", f"{base}...{head}", "--", path), re.M):
            start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            # a pure deletion ("+start,0": lines removed after line `start`) touches the lines around the gap,
            # so a chunk that only lost a line (e.g. a removed @returns) is still reviewed
            lines |= set(range(start, start + n)) if n else {start, start + 1}
        if lines:
            out[path] = lines
    return out


def commentable_lines(base, head):
    """{path: new-side line numbers GitHub accepts review comments on} = the lines shown in the PR diff (3 lines context)."""
    out = {}
    for path in sh("git", "diff", "--name-only", "--diff-filter=AMR", f"{base}...{head}").split():
        lines = set()
        for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", sh("git", "diff", f"{base}...{head}", "--", path), re.M):
            start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            lines |= set(range(start, start + n))
        out[path] = lines
    return out


MARK = "<!-- wdk-review -->"   # marks the bot's own comments, so a new run can remove the old ones


def gh_api(method, path, body=None):
    url = os.environ.get("GITHUB_API_URL", "https://api.github.com") + path
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, method=method, headers={
        "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json",
        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        return json.loads(data) if data else None


def comment_body(f):
    body = f"**[{f['rule']}]({f['url']})** {f['message']}"
    if f["suggestion"].strip():
        body += f"\n`{f['suggestion'].strip()}`"
    return body + "\n" + MARK


def post_review(args, findings):
    """Delete the bot's old comments, post the new ones as one review. Returns the findings it could NOT post."""
    repo, pr = os.environ["GITHUB_REPOSITORY"], args.pr
    page = 1
    while True:   # old comments of this bot
        old = gh_api("GET", f"/repos/{repo}/pulls/{pr}/comments?per_page=100&page={page}")
        for c in old:
            if MARK in (c.get("body") or ""):
                gh_api("DELETE", f"/repos/{repo}/pulls/comments/{c['id']}")
        if len(old) < 100:
            break
        page += 1
    ok = commentable_lines(args.base, args.head)
    inline = [f for f in findings if f["line"] in ok.get(f["file"], ())]
    rest = [f for f in findings if f not in inline]
    head = sh("git", "rev-parse", args.head).strip()
    for i in range(0, len(inline), 50):   # big PRs: several reviews of 50 comments (GitHub limits one request)
        gh_api("POST", f"/repos/{repo}/pulls/{pr}/reviews", {
            "commit_id": head, "event": "COMMENT", "body": "",
            "comments": [{"path": f["file"], "line": f["line"], "side": "RIGHT", "body": comment_body(f)}
                         for f in inline[i:i + 50]]})
    return rest


def all_files():
    return {p: None for p in sh("git", "ls-files").split() if C.kind_of(p)}


def prompt_of(kind, user):
    return (f"<|im_start|>system\n{SYSTEM[kind]}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>")


def ask(args, prompt):
    body = {"model": args.model, "prompt": prompt, "raw": True, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 400}}
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=600))["response"]
        except Exception as e:  # server busy / restarting: try again, then give up on this chunk
            if attempt == 2:
                print(f"::warning::model call failed: {e}", file=sys.stderr)
                return None
            time.sleep(5)


def esc(s):  # GitHub annotation escaping
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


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
    p.add_argument("--max-chunks", type=int, default=300, help="safety limit for huge PRs")
    p.add_argument("--out", default="wdk-review-findings.json")
    p.add_argument("--fail-on-findings", action="store_true")
    p.add_argument("--pr", type=int, help="pull request number: post findings as review comments (needs GITHUB_TOKEN)")
    args = p.parse_args()

    if args.files:
        targets = {f: None for f in args.files if C.kind_of(f)}
    elif args.all:
        targets = all_files()
    elif args.base:
        targets = changed_lines(args.base, args.head)
    else:
        p.error("give --base, --all or --files")

    todo = []
    for path, touched in sorted(targets.items()):
        if not os.path.exists(path):
            continue
        for c in C.file_chunks(path, open(path, encoding="utf-8").read().split("\n")):
            span = set(range(c["start"], c["start"] + len(c["lines"])))
            if touched is None or span & touched:
                todo.append((path, c))
    print(f"{len(targets)} file(s), {len(todo)} chunk(s) to review with {args.model}", flush=True)
    if len(todo) > args.max_chunks:
        print(f"::warning::{len(todo)} chunks, reviewing only the first {args.max_chunks} (--max-chunks)")
        todo = todo[:args.max_chunks]

    findings, failed, t0 = [], 0, time.time()
    for n, (path, c) in enumerate(todo, 1):
        t = time.time()
        raw = ask(args, prompt_of(c["kind"], C.render(c, f"{args.repo_name}/{path}")))
        try:
            got = json.loads(raw)["findings"]
        except Exception:
            failed += 1
            continue
        last = c["start"] + len(c["lines"]) - 1
        for f in got:
            line, msg = f.get("line"), MESSAGES.get(f"{c['kind']}/{f.get('rule')}")
            if not isinstance(line, int) or not c["start"] <= line <= last or msg is None:
                continue   # a line outside the chunk or an unknown rule is noise
            sugg = (f.get("suggestion") or "").rstrip()
            if sugg.strip() == c["lines"][line - c["start"]].strip():
                sugg = ""  # a "suggestion" that repeats the line suggests nothing
            findings.append({"file": path, "line": line, "rule": f["rule"], "kind": c["kind"],
                             "message": msg["message"], "url": msg["url"], "suggestion": sugg})
        print(f"  [{n}/{len(todo)}] {path}:{c['start']} {c['kind']}  {len(got)} finding(s)  {time.time() - t:.1f}s", flush=True)

    findings.sort(key=lambda f: (f["file"], f["line"]))
    plain = findings
    if args.pr and args.base and os.environ.get("GITHUB_TOKEN"):
        try:
            plain = post_review(args, findings)
            print(f"posted {len(findings) - len(plain)} review comment(s)")
        except Exception as e:   # e.g. a fork PR (read-only token): fall back to warnings
            print(f"could not post review comments ({e}); showing warnings instead")
    for f in plain:   # plain-text warnings: annotations can't hold links
        skill = "wdk-review-jsdocs" if f["kind"] == "jsdoc" else "wdk-review-tests"
        text = f["message"] + (f"\nSuggestion: {f['suggestion'].strip()}" if f["suggestion"].strip() else "")
        print(f"::warning file={f['file']},line={f['line']},title={skill} {f['rule']}::{esc(text)}")
    json.dump(findings, open(args.out, "w"), indent=1)

    secs = time.time() - t0
    lines = [f"## WDK review ({args.model})", "",
             f"{len(todo)} chunk(s) reviewed in {secs:.0f}s, **{len(findings)} finding(s)**"
             + (f", {failed} chunk(s) without a valid answer" if failed else ""), ""]
    if findings:
        lines += ["| File | Line | Rule | Message |", "|---|---|---|---|"]
        bar = "\\|"   # (no backslash inside f-string braces: older Pythons reject it)
        lines += [f"| `{f['file']}` | {f['line']} | [{f['rule']}]({f['url']}) | {f['message'].replace('|', bar)} |"
                  for f in findings]
    summary = "\n".join(lines)
    print("\n" + summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(summary + "\n")
    sys.exit(1 if findings and args.fail_on_findings else 0)


if __name__ == "__main__":
    main()
