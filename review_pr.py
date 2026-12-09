"""WDK JSDoc + unit-test reviewer for CI: the fine-tuned model reviews the chunks a pull request changed.

  python3 review_pr.py --base origin/main                 # review the chunks touched by base...HEAD and report
  python3 review_pr.py --all                              # every chunk in the repo
  python3 review_pr.py --files src/wallet.js              # every chunk of these files

Big PRs are split over several runners (the shared workflow does this):
  python3 review_pr.py --base B --head H --plan           # count chunks, choose N runners -> GITHUB_OUTPUT
  python3 review_pr.py --base B --head H --shard 2 --shards 8 --out f2.json   # review every 8th chunk, from #2
  python3 review_pr.py --base B --head H --post DIR --pr 12                  # merge DIR/*.json and report

Steps:
  1. git diff -> changed files and lines (only src/**/*.js, index.js, test*/**/*.test.js); a pure deletion touches the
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
    for path, touched in sorted(targets.items()):
        if C.kind_of(path) is None or not os.path.exists(path):
            continue
        for c in C.file_chunks(path, open(path, encoding="utf-8").read().split("\n")):
            if touched is None or set(range(c["start"], c["start"] + len(c["lines"]))) & touched:
                todo.append((path, c))
    if len(todo) > args.max_chunks:
        print(f"::warning::{len(todo)} chunks, reviewing only the first {args.max_chunks} (max-chunks)")
        todo = todo[:args.max_chunks]
    return todo


# ------------------------------------------------------------------ the model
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


def review(args, todo):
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
    return {"chunks": len(todo), "failed": failed, "secs": round(time.time() - t0), "findings": findings}


# ------------------------------------------------------------------ GitHub
def gh_api(method, path, body=None):
    url = os.environ.get("GITHUB_API_URL", "https://api.github.com") + path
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
            # 403/429 with a rate-limit hint = "slow down" (GitHub's limit on creating content): wait and retry
            limited = e.code == 429 or (e.code == 403 and (e.headers.get("retry-after") or
                                                           e.headers.get("x-ratelimit-remaining") == "0" or
                                                           b"rate limit" in e.read().lower()))
            if not limited or attempt == 5:
                raise
            wait = int(e.headers.get("retry-after") or 60)
            print(f"  GitHub asks to slow down, waiting {wait}s", flush=True)
            time.sleep(wait)


def comment_body(f):
    body = f"**[{f['rule']}]({f['url']})** {f['message']}"
    if f["suggestion"].strip():
        body += f"\n`{f['suggestion'].strip()}`"
    return body + "\n" + MARK


def post_review(args, findings):
    """Delete the bot's old comments, post the new ones in reviews of 50. Returns the findings it could NOT post."""
    repo, pr = os.environ["GITHUB_REPOSITORY"], args.pr
    old = []
    for page in range(1, 100):
        got = gh_api("GET", f"/repos/{repo}/pulls/{pr}/comments?per_page=100&page={page}")
        old += [c["id"] for c in got if MARK in (c.get("body") or "")]
        if len(got) < 100:
            break
    for cid in old:
        gh_api("DELETE", f"/repos/{repo}/pulls/comments/{cid}")
    shown = diff_lines(args.base, args.head, 3)   # GitHub accepts comments only on lines the PR page shows
    inline = [f for f in findings if f["line"] in shown.get(f["file"], ())]
    head = sh("git", "rev-parse", args.head).strip()
    for i in range(0, len(inline), 50):
        gh_api("POST", f"/repos/{repo}/pulls/{pr}/reviews", {
            "commit_id": head, "event": "COMMENT", "body": "",
            "comments": [{"path": f["file"], "line": f["line"], "side": "RIGHT", "body": comment_body(f)}
                         for f in inline[i:i + 50]]})
        if i + 50 < len(inline):
            time.sleep(2)   # GitHub asks for a pause between requests that create content
    return [f for f in findings if f not in inline]


def esc(s):  # GitHub annotation escaping
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def report(args, result):
    findings = sorted(result["findings"], key=lambda f: (f["file"], f["line"]))
    json.dump(findings, open(args.out, "w"), indent=1)
    plain = findings
    if args.pr and args.base and os.environ.get("GITHUB_TOKEN") and not args.no_comments:
        try:
            plain = post_review(args, findings)
            print(f"posted {len(findings) - len(plain)} review comment(s)")
        except Exception as e:   # e.g. a fork PR (read-only token): fall back to warnings
            print(f"could not post review comments ({e}); showing warnings instead")
    for f in plain:   # plain-text warnings (GitHub shows at most 10 per step; the summary has them all)
        skill = "wdk-review-jsdocs" if f["kind"] == "jsdoc" else "wdk-review-tests"
        text = f["message"] + (f"\nSuggestion: {f['suggestion'].strip()}" if f["suggestion"].strip() else "")
        print(f"::warning file={f['file']},line={f['line']},title={skill} {f['rule']}::{esc(text)}")

    runners = f" on {result['runners']} runners" if result.get("runners", 1) > 1 else ""
    lines = [f"## WDK review ({args.model})", "",
             f"{result['chunks']} chunk(s) reviewed{runners} in {result['secs'] // 60}m{result['secs'] % 60:02d}s, "
             f"**{len(findings)} finding(s)**" + (f", {result['failed']} chunk(s) without a valid answer"
                                                  if result["failed"] else ""), ""]
    if findings:
        bar = "\\|"   # (no backslash inside f-string braces: older Pythons reject it)
        lines += ["| File | Line | Rule | Message |", "|---|---|---|---|"]
        lines += [f"| `{f['file']}` | {f['line']} | [{f['rule']}]({f['url']}) | {f['message'].replace('|', bar)} |"
                  for f in findings]
    summary = "\n".join(lines)
    print("\n" + summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(summary[:1_000_000] + "\n")   # GitHub's 1 MB limit
    sys.exit(1 if findings and args.fail_on_findings else 0)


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
    p.add_argument("--out", default="wdk-review-findings.json")
    p.add_argument("--fail-on-findings", action="store_true")
    p.add_argument("--pr", type=int, help="pull request number: post findings as review comments (needs GITHUB_TOKEN)")
    p.add_argument("--plan", action="store_true", help="only count the chunks and choose the number of runners")
    p.add_argument("--chunks-per-runner", type=int, default=50)
    p.add_argument("--max-runners", type=int, default=16)
    p.add_argument("--shard", type=int, default=0, help="review only chunks shard, shard+shards, ... (0-based)")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--post", metavar="DIR", help="merge the shard results in DIR/*.json and report them")
    p.add_argument("--save-only", action="store_true", help="(a share of a split review) save results for --post")
    p.add_argument("--no-comments", action="store_true", help="report as warnings only, never as PR comments")
    args = p.parse_args()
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
