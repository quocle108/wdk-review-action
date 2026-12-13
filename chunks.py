"""Cut WDK files into review chunks, exactly like the training data (so the model sees what it was trained on).

Copied from experiment/build_dataset.py (jsdoc_chunks, private_chunks, test_chunks) and dataset/dataset.py
(oneliner_chunks, bare_member_chunks, source_chunks, dts_chunks). `check_same.py` proves the copy gives the same chunks.
engine.py is a copy of dataset/engine.py; here it is used ONLY to cut chunks and to skip chunks the model was never
trained on (`undecidable`), never to report a finding: findings come from the model alone.
"""
import re

import engine as E
import facts as FA   # phase 3 (data-v14): fact packs; a copy of dataset/facts.py (check_same.py proves it)
import facts4 as F4  # phase 4 (data-v15): PR-diff packs; a copy of dataset/facts4.py (check_same.py proves it)

MAX_LINES = 40


def jsdoc_chunks(path, lines):
    """Multi-line /** ... */ blocks plus the next code line. Skips licence headers."""
    i = 0
    while i < len(lines):
        if lines[i].strip() == "/**":
            j = i
            while j < len(lines) and not lines[j].strip().endswith("*/"):
                j += 1
            k = j + 1
            while k < len(lines) and lines[k].strip() == "":
                k += 1
            end = min(k, len(lines) - 1)
            block = lines[i:end + 1]
            if 3 <= len(block) <= MAX_LINES and "Copyright" not in "".join(block):
                yield {"kind": "jsdoc", "file": path, "start": i + 1, "lines": block}
            i = j + 1
        else:
            i += 1


def private_chunks(path, lines):
    """Single-line `/** @private */` + the member it documents."""
    for i, l in enumerate(lines[:-1]):
        if l.strip() == "/** @private */":
            yield {"kind": "jsdoc", "file": path, "start": i + 1, "lines": lines[i:i + 2]}


def test_chunks(path, lines):
    """One `test(...)` / `it(...)` block, closed by `})` at the same indentation."""
    for i, l in enumerate(lines):
        m = re.match(r"^(\s*)(test|it)\(", l)
        if not m:
            continue
        indent = m.group(1)
        for j in range(i + 1, min(i + MAX_LINES, len(lines))):
            if lines[j].startswith(indent + "})"):
                yield {"kind": "tests", "file": path, "start": i + 1, "lines": lines[i:j + 1]}
                break


def oneliner_chunks(path, lines):
    """Single-line tag-only blocks plus the code line they document."""
    for i, l in enumerate(lines):
        s = l.strip()
        if not re.match(r"^/\*\*\s*@[a-z].*\*/$", s) or s == "/** @private */" or "import(" in s:
            continue
        if re.search(r"@typedef\b", s):
            yield {"kind": "jsdoc", "file": path, "start": i + 1, "lines": [l]}
            continue
        k = i + 1
        while k < len(lines) and not lines[k].strip():
            k += 1
        if k >= len(lines) or lines[k].strip().startswith(("/**", "*", "//")):
            continue
        if re.match(r"^\s+(?:const|let|var)\s", lines[k]):
            continue
        yield {"kind": "jsdoc", "file": path, "start": i + 1, "lines": lines[i:k + 1]}


def bare_member_chunks(path, lines):
    """An undocumented class-level `_method (...) {` (R6)."""
    for i, l in enumerate(lines):
        if not re.match(E.METHOD_ONLY, l) or E.indent(l) != "  ":
            continue
        k = i - 1
        while k >= 0 and not lines[k].strip():
            k -= 1
        prev = lines[k].strip() if k >= 0 else ""
        if prev == "}" or re.match(r"^(?:export\s+)?(?:default\s+)?class\s.*\{$", prev):
            yield {"kind": "jsdoc", "file": path, "start": i + 1, "lines": [l]}


def source_chunks(path, lines):
    """Every jsdoc chunk of one source file."""
    out = []
    for c in list(jsdoc_chunks(path, lines)) + list(oneliner_chunks(path, lines)):
        end = E.block_end(c["lines"])
        if re.search(r"@(typedef|callback)\b", "\n".join(c["lines"][:end + 1])) or c["lines"][-1].strip().startswith("/**"):
            c["lines"] = c["lines"][:end + 1]   # a typedef documents no declaration
        out.append(c)
    return out + list(private_chunks(path, lines)) + list(bare_member_chunks(path, lines))


def dts_chunks(path, lines):
    """One top-level `class` / `interface` declaration of a .d.ts file plus the JSDoc block right above it."""
    for i, l in enumerate(lines):
        if not re.match(E.DTS_DECL, l) or i == 0 or not lines[i - 1].strip().endswith("*/"):
            continue
        k = i - 1
        while k >= 0 and not lines[k].strip().startswith("/**"):
            k -= 1
        if k >= 0 and i - k + 1 <= MAX_LINES:
            yield {"kind": "dts", "file": path, "start": k + 1, "lines": lines[k:i + 1]}


def kind_of(path):
    """'jsdoc' for source files, 'tests' for unit tests, 'dts' for types/**/*.d.ts, None for files the model doesn't review."""
    if re.match(r"^types/.*\.d\.ts$", path):                  # training: <repo>/types/**/*.d.ts
        return "dts"
    if not path.endswith(".js"):
        return None
    if re.match(r"^test[^/]*/", path) and path.endswith(".test.js"):   # training: <repo>/test*/**/*.test.js
        if "/integration/" in path or "/testnet/" in path or path.endswith(".integration.test.js"):
            return None
        return "tests"
    if path == "index.js" or path.startswith("src/"):
        return "jsdoc"
    return None


def file_chunks(path, lines):
    """All chunks of one file that the model can review (undecidable ones are left out, as in training)."""
    kind = kind_of(path)
    if kind is None:
        return []
    cs = list(test_chunks(path, lines)) if kind == "tests" else list(dts_chunks(path, lines)) if kind == "dts" \
        else source_chunks(path, lines)
    return [c for c in cs if not E.undecidable(c["kind"], c["lines"])]


def pack_chunks(path, lines, res):
    """Round 10 context packs of one file (engine.py "context packs"): a unit-test file gives one "testsuite" pack per
    method-level describe, a src/ file one "testcov" pack per class that has a paired unit-test file. `res` is an
    engine.Resolver for the repo checkout. Undecidable packs and packs over engine.PACK_MAX_CHARS are left out, as in
    training (dataset/build_v11.py). Phase 2 (data-v13): a src/ file also gives one "method" pack per documented class
    member (class JSDoc + class line + the member's JSDoc and body; dataset/build_v13.py)."""
    kind = kind_of(path)
    if kind == "tests":
        packs = E.suite_packs(path, lines, res)
    elif kind == "jsdoc" and path.startswith("src/"):
        packs = E.cov_packs(path, lines, res) + E.method_packs(path, lines)   # phase 2: one "method" pack per member
    else:
        return []
    return [p for p in packs if not E.pack_undecidable(p, res)]


def render_pack(c, display_path, repo_name):
    """The user message of a pack, exactly as in training (source/test context shown as <repo>/<path>)."""
    ctx = c.get("ctx")
    src = None
    if c["kind"] == "testsuite" and ctx:
        src = f"{repo_name}/{ctx['src']}"
    elif c["kind"] == "testcov":
        src = f"{repo_name}/{ctx['test']}"
    return E.render_pack(c, display_path, src)


def render(c, display_path):
    """The user message, exactly as in training: path, line range, numbered lines."""
    body = "\n".join(f"{c['start'] + n:>4} | {l}" for n, l in enumerate(c["lines"]))
    return f"FILE: {display_path}\nLINES: {c['start']}-{c['start'] + len(c['lines']) - 1}\n{body}"


def fact_chunks(path, lines, fx):
    """Phase 3 (data-v14) fact packs of one repo file (facts.py, kinds contract / imports / exports for src/, typesindex
    for index.js, dtspair / dtsfile for types/src/**.d.ts, mocks for unit tests). `fx` = facts.Facts of the checkout
    (node_modules after `npm ci`, sibling WDK checkouts from WDK_REVIEW_SIBLINGS). Packs with an unknown fact are left
    out, exactly as in training (dataset/build_v14.py): the rule stays silent. `lines` is unused (facts read the disk)."""
    if fx is None:
        return []
    return [p for p in FA.file_packs(fx, path) if not FA.undecidable(p)]


def render_fact(c, display_path):
    """The user message of a fact pack, exactly as in training."""
    return FA.render(c, display_path)


def diff_chunks(base_rev, targets):
    """Phase 4 (data-v15) PR-diff packs of the changed files `targets` (facts4.py: dtsdiff, deprecdiff, throwdiff): the
    head side is the checkout, the base side is `git show <base_rev>:<path>`. Undecidable packs are left out, exactly as in
    training (dataset/build_v15.py): the rule stays silent."""
    return [p for p in F4.pr_packs(".", base_rev, None, rels=list(targets)) if not F4.undecidable(p)]
