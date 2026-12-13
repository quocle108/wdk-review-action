"""Phase 4 packs (data-v15). The same file is ci/facts4.py (check_same.py proves it).

Shape D, PR-DIFF packs: the review of a pull request knows the code BEFORE the PR (base) and AFTER it (head). A script
compares the two sides and writes the change as FACTS; the model judges the numbered head code + those facts.
  dtsdiff     dts TD1 (= TD9)  a public member whose JSDoc types / parameters changed + its .d.ts declaration before/now
  deprecdiff  jsdoc R35        a @typedef that gets `@deprecated` in the PR + its definition before + who accepts it
  throwdiff   errors E5        a member whose guard used to throw a declared error + what the guard does now
Shape E, advisory (one more fact pack, no diff needed):
  sdktypedef  jsdoc R14        a local `@typedef {Object}` + the types with the same name its imported SDKs export

Same contract as phase 3 (facts.py): deterministic, offline, regex-based; anything the script can't decide makes the
pack undecidable -> left out of training, not reviewed in CI (the rule stays silent). Pack format = facts.render.

A side of the diff is a `Tree`: the working tree (rev None), a git revision (`git show rev:path`), or either of them
with some files replaced (`overlay`, used by the plants).
"""
import collections, glob, os, re, subprocess

import engine as E
import facts as F

KINDS = ("dtsdiff", "deprecdiff", "throwdiff", "sdktypedef")
DIFF_KINDS = ("dtsdiff", "deprecdiff", "throwdiff")
UNKNOWN = F.UNKNOWN
render = F.render


# ==================================================================== the two sides of a pull request
class Tree:
    def __init__(self, root, rev=None, overlay=None, cache=None):
        self.root, self.rev, self.overlay = os.path.abspath(root), rev, dict(overlay or {})
        self._c = cache if cache is not None else {}
        self._files = None

    def lines(self, rel):
        if rel in self.overlay:
            return self.overlay[rel]
        if rel not in self._c:
            text = None
            if self.rev is None:
                try:
                    text = open(os.path.join(self.root, rel), encoding="utf-8").read()
                except (OSError, UnicodeDecodeError):
                    text = None
            else:
                r = subprocess.run(["git", "-C", self.root, "show", f"{self.rev}:{rel}"], capture_output=True)
                if r.returncode == 0:
                    text = r.stdout.decode("utf-8", "replace")
            self._c[rel] = text.split("\n") if text is not None else None
        return self._c[rel]

    def src_files(self):
        """Repo-relative src/**/*.js of this side (sorted)."""
        if self._files is None:
            if self.rev is None:
                fs = [os.path.relpath(f, self.root) for f in glob.glob(os.path.join(self.root, "src", "**", "*.js"), recursive=True)]
            else:
                r = subprocess.run(["git", "-C", self.root, "ls-tree", "-r", "--name-only", self.rev, "--", "src"],
                                   capture_output=True, text=True)
                fs = r.stdout.split() if r.returncode == 0 else []
            self._files = sorted(f for f in fs if f.endswith(".js") and "node_modules" not in f)
        return sorted(set(self._files) | {k for k in self.overlay if k.startswith("src/") and k.endswith(".js")})

    def with_overlay(self, overlay):
        t = Tree(self.root, self.rev, {**self.overlay, **overlay}, self._c)
        t._files = self._files
        return t


def _pack(kind, rel, ls, idx, facts, **extra):
    return F._pack(kind, rel, ls, idx, facts, **extra)


def _dedent(lines):
    return [re.sub(r"^\s*\*?\s?", "", l).rstrip() if l.strip().startswith("*") else l.strip() for l in lines]


# ==================================================================== class members of a JS file
def members(ls):
    """[(class, ci, j, name, static, getter, doc (b0, b1) or None)] of the one-line-signature class members."""
    out = []
    for ci, l in enumerate(ls or []):
        m = re.match(E.CLASS_DECL, l)
        if not m:
            continue
        for j in range(ci + 1, E.class_end(ls, ci)):
            mm = E.MEMBER_DECL.match(ls[j])
            if mm and mm.group(2) != "constructor":
                out.append((m.group(1), ci, j, mm.group(2), bool(re.match(r"^  static\s", ls[j])), bool(mm.group(1)),
                            F.jsdoc_block_above(ls, j)))
    return out


def _unique(ms):
    c = collections.Counter((m[0], m[3], m[4], m[5]) for m in ms)
    return {(m[0], m[3], m[4], m[5]): m for m in ms if c[(m[0], m[3], m[4], m[5])] == 1}


def _doc(ls, b):
    return ls[b[0]:b[1] + 1] if b else []


def public(name, doc):
    text = "\n".join(doc)
    if re.search(r"@(?:private|internal)\b", text) or name.startswith("#"):
        return False
    return not name.startswith("_") or bool(re.search(r"@protected\b", text))


def _overloaded(ls, b):
    return any("@overload" in x for x in ls[max(0, b[0] - 40):b[1] + 1])


# ==================================================================== kind "dtsdiff": dts TD1 (TD9 is the same check)
# One public member of a src/ class whose JSDoc types or parameters the PR changed (or that the PR adds), with its
# .d.ts declaration (types/src/<same path>.d.ts) before the PR and now. Slots compared: every parameter (type,
# optional), the parameter count, the return type (@returns / getter @type); JSDoc and TypeScript spellings are made
# equal by facts.ts_norm. TD1 = the d.ts declaration did not change in the PR and still says what the JSDoc said BEFORE
# the PR for a slot the PR changed (or a new member has no declaration at all). Anything else that doesn't match
# (the d.ts changed but differs: jsdoc R23's job; other spellings) is undecidable.
def _js_slots(ls, j, b, getter):
    doc = _doc(ls, b)
    ps, ret = F._js_sig(doc, getter)
    n = len(E._params(ls[j]) or [])
    if getter:
        ps, n = [], 0
    if len(ps) != n:
        return None
    slots = {("count",): n, ("return",): F.ts_norm(ret) if ret else "void"}
    for i, (_, opt, t) in enumerate(ps):
        slots[("param", i)] = (F.ts_norm(t), opt)
    return slots


def _dts_slots(line, getter):
    sig = F._dts_sig(line)
    if not sig:
        return None
    ps, ret = sig
    if getter:
        ps = []
    slots = {("count",): len(ps), ("return",): F.ts_norm(ret) if ret else "void"}
    for i, (_, opt, t) in enumerate(ps):
        slots[("param", i)] = (F.ts_norm(t), opt)
    return slots


def _slot_lines(ls, j, b, getter):
    """{slot: 0-based line} of the head member: @param lines in order, @returns/@type line, the declaration."""
    out, k = {("count",): j}, 0
    for i in range(b[0], b[1] + 1):
        if re.search(r"@param\s*" + F.TYPE_EXPR + r"\s*\[?[\w$]+(?![.\w$])", ls[i]):
            out[("param", k)] = i
            k += 1
        elif re.search(r"@(?:returns|type)\s*\{", ls[i]):
            out[("return",)] = i
    out.setdefault(("return",), j)
    return out


def dts_member(ls, cls, name, static, getter):
    """Line of the unique d.ts declaration of cls.name; None = the class declares no such member; 'prop' = declared as
    a property; 'many' = overloads / several; 'noclass' = the class isn't declared in this file."""
    hits, prop, seen, inside = [], False, False, False
    for i, l in enumerate(ls or []):
        m = F.DTS_CLASS.match(l)
        if m:
            inside = m.group(1) == cls
            seen |= inside
            continue
        if not inside:
            continue
        if l.startswith("}"):
            inside = False
            continue
        mm = F.DTS_MEMBER.match(l)
        if mm and mm.group(4) == name:
            if bool(mm.group(2)) == static and bool(mm.group(3)) == getter:
                hits.append(i)
            else:
                prop = True
        elif re.match(r"^\s+(?:(?:public|protected|private)\s+)?(?:static\s+)?(?:readonly\s+)?" + re.escape(name) + r"\??\s*:", l):
            prop = True
    if not seen:
        return "noclass"
    if len(hits) > 1:
        return "many"
    if hits:
        return hits[0]
    return "prop" if prop else None


def dts_rel_of(rel):
    return "types/" + rel[:-3] + ".d.ts"


def dtsdiff_packs(base, head, rel):
    if not (rel.startswith("src/") and rel.endswith(".js")):
        return []
    ja, jb = head.lines(rel), base.lines(rel)
    drel = dts_rel_of(rel)
    da, db = head.lines(drel), base.lines(drel)
    if ja is None or jb is None or da is None or db is None:
        return []
    before = _unique(members(jb))
    base_classes = {m[0] for m in members(jb)} | {re.match(E.CLASS_DECL, l).group(1) for l in jb if re.match(E.CLASS_DECL, l)}
    out = []
    for key, (cls, ci, j, name, static, getter, b) in sorted(_unique(members(ja)).items(), key=lambda x: x[1][2]):
        if not b or not public(name, _doc(ja, b)) or _overloaded(ja, b) or cls not in base_classes:
            continue
        hs = _js_slots(ja, j, b, getter)
        if hs is None:
            continue
        old = before.get(key)
        if old is not None:
            ob = old[6]
            if not ob or _overloaded(jb, ob):
                continue
            bs = _js_slots(jb, old[2], ob, getter)
            if bs is None:
                continue
            changed = sorted(k for k in set(hs) | set(bs) if hs.get(k) != bs.get(k))
            if not changed:
                continue
        else:
            bs, changed = None, sorted(hs)
        ia, ib = dts_member(da, cls, name, static, getter), dts_member(db, cls, name, static, getter)
        if ia in ("noclass", "many"):
            continue
        facts = [f"CHANGED IN THIS PR: {cls}.{name} ({'a new member' if old is None else 'its JSDoc types / parameters'})"]
        if old is None:
            facts.append(f"BEFORE THIS PR ({rel}): not defined (the PR adds this member)")
        else:
            facts.append(f"BEFORE THIS PR ({rel}):")
            tags = [t for t in _dedent(_doc(jb, ob)) if re.search(r"@(?:param|returns|type)\s*\{", t)]
            facts += [f"  {t[:220]}" for t in tags] + [f"  {jb[old[2]].strip()}"]
        dline = lambda ls_, i: ls_[i].strip() if isinstance(i, int) else "none" if i is None else "declared as a property"
        facts.append(f".D.TS DECLARATION ({drel}):")
        facts.append(f"  before this PR: {dline(db, ib) if ib != 'noclass' else 'none (the class is not declared)'}")
        same = isinstance(ia, int) and isinstance(ib, int) and da[ia].strip() == db[ib].strip()
        facts.append(f"  now: {'unchanged' if same else 'none (unchanged)' if ia is None and ib is None else dline(da, ia)}")
        idx = [ci] + list(range(b[0], b[1] + 1)) + [j]
        p = _pack("dtsdiff", rel, ja, idx, facts, cls=cls, name=name, getter=getter, new=old is None, hs=hs, bs=bs,
                  changed=changed, ia=ia, ib=ib, dts_now=da[ia] if isinstance(ia, int) else None,
                  dts_before=db[ib] if isinstance(ib, int) else None, slot_lines=_slot_lines(ja, j, b, getter), decl=j)
        if p:
            out.append(p)
    return out


def dtsdiff_detect(p):
    if p["ia"] == "prop" or p["ib"] in ("prop", "many"):
        return [], ["TD1: the .d.ts declares the member as a property / several times"]
    if p["new"]:
        if p["ia"] is None:
            return [("TD1", p["decl"] + 1, "")], []
        if p["ib"] is not None and p["ib"] != "noclass":
            return [], ["TD1: the .d.ts declared the member before the PR added it"]
        ds = _dts_slots(p["dts_now"], p["getter"])
        if ds is not None and all(ds.get(k) == v for k, v in p["hs"].items()):
            return [], []
        return [], ["TD1: the new declaration differs from the JSDoc (R23's job)"]
    if p["ia"] is None:
        return [], ["TD1: the .d.ts never declared this member"]
    ds = _dts_slots(p["dts_now"], p["getter"])
    if ds is None:
        return [], ["TD1: the declaration can't be read"]
    dts_changed = p["dts_before"] is None or p["dts_before"].strip() != p["dts_now"].strip()
    stale, why = [], []
    for k in p["changed"]:
        a, bb, d = p["hs"].get(k), p["bs"].get(k), ds.get(k)
        if d == a:
            continue
        if not dts_changed and d == bb:
            stale.append(k)
        else:
            why.append(f"TD1: slot {k} differs in a way the diff can't decide")
    if why:
        return [], why
    if stale:
        return [("TD1", min(p["slot_lines"].get(k, p["decl"]) for k in stale) + 1, "")], []
    return [], []


# ==================================================================== kind "deprecdiff": jsdoc R35
# One @typedef that the PR marks `@deprecated` (it existed before without the tag). FACTS: its definition before the
# PR, and how many public `@param` types named it before the PR and now. R35 = the definition changed (the old type
# is no longer what it was) or no public @param accepts it any more (the methods already reject it). A deprecation
# that keeps the type and keeps it accepted is clean.
TYPEDEF = re.compile(r"@typedef\s*(" + F.TYPE_EXPR + r")\s*([\w$]+)")


def typedef_blocks(ls):
    """{name: (b0, b1, type, [(prop, optional, type)], deprecated line or None)} of the file's typedef blocks."""
    out, dup = {}, set()
    for i, l in enumerate(ls or []):
        m = TYPEDEF.search(l)
        if not m:
            continue
        b0 = i
        while b0 > 0 and not ls[b0].strip().startswith("/**"):
            b0 -= 1
        b1 = i
        while b1 < len(ls) - 1 and not ls[b1].strip().endswith("*/"):
            b1 += 1
        if not ls[b0].strip().startswith("/**") or sum(1 for x in ls[b0:b1 + 1] if TYPEDEF.search(x)) != 1:
            continue
        props = []
        for n in ls[i + 1:b1 + 1]:
            p = re.match(r"^\s*\* @property\s*(" + F.TYPE_EXPR + r")\s*(\[)?([\w$]+)", n)
            if p:
                props.append((p.group(3), bool(p.group(2)), F.ts_norm(p.group(1)[1:-1])))
        dep = next((k for k in range(b0, b1 + 1) if "@deprecated" in ls[k]), None)
        name = m.group(2)
        if name in out:
            dup.add(name)
        out[name] = (b0, b1, F.ts_norm(m.group(1)[1:-1]), props, dep)
    return {k: v for k, v in out.items() if k not in dup}


def param_refs(tree, name):
    """[(rel, line, text)] of the `@param` tags of public members (src/**) whose type names `name`."""
    out = []
    for rel in tree.src_files():
        ls = tree.lines(rel) or []
        for i, l in enumerate(ls):
            m = re.search(r"@param\s*(" + F.TYPE_EXPR + r")", l)
            if not m or name not in F.type_names(m.group(1)[1:-1]):
                continue
            k = i
            while k < len(ls) - 1 and not ls[k].strip().endswith("*/"):
                k += 1
            decl = ls[k + 1] if k + 1 < len(ls) else ""
            b = F.jsdoc_block_above(ls, k + 1) if k + 1 < len(ls) else None
            nm = re.match(r"^\s*(?:static\s+)?(?:async\s+)?\*?(#?[\w$]+)\s*\(", decl)
            if nm and b and not public(nm.group(1), ls[b[0]:b[1] + 1]):
                continue
            out.append((rel, i + 1, l.strip().lstrip("*").strip()))
    return out


def deprecdiff_packs(base, head, rel):
    if not (rel == "index.js" or (rel.startswith("src/") and rel.endswith(".js"))):
        return []
    la, lb = head.lines(rel), base.lines(rel)
    if la is None or lb is None:
        return []
    now, before = typedef_blocks(la), typedef_blocks(lb)
    out = []
    for name, (b0, b1, t, props, dep) in sorted(now.items(), key=lambda x: x[1][0]):
        if dep is None or name not in before or before[name][4] is not None:
            continue
        ob0, ob1 = before[name][0], before[name][1]
        rb, ra = param_refs(base, name), param_refs(head, name)
        facts = [f"NEWLY DEPRECATED IN THIS PR: {name} (@typedef)", f"DEFINITION BEFORE THIS PR ({rel}):"]
        facts += [f"  {x[:200]}" for x in _dedent(lb[ob0:ob1 + 1])
                  if re.search(r"@(?:typedef|property)\b", x)]
        facts.append(f"PUBLIC @param TYPES THAT NAME {name}:")
        for label, refs in (("before this PR", rb), ("now", ra)):
            shown = "; ".join(f"{r}:{n} `{x[:90]}`" for r, n, x in refs[:3]) + (f"; … {len(refs) - 3} more" if len(refs) > 3 else "")
            facts.append(f"  {label}: {len(refs)}" + (f" ({shown})" if refs else ""))
        p = _pack("deprecdiff", rel, la, range(b0, b1 + 1), facts, name=name, dep=dep, new_def=(t, props),
                  old_def=(before[name][2], before[name][3]), refs_before=len(rb), refs_now=len(ra))
        if p:
            out.append(p)
    return out


def deprecdiff_detect(p):
    if p["new_def"] != p["old_def"] or (p["refs_before"] > 0 and p["refs_now"] == 0):
        return [("R35", p["dep"] + 1, "")], []
    return [], []


# ==================================================================== kind "throwdiff": errors E5
# One class member that, before the PR, had a guard `if (cond) { throw new X(...) }` with X in the member's own
# @throws (its declared contract), and whose guard the PR changed. FACTS: the declared @throws before the PR and each
# such guard as it was. E5 = the same guard (same condition) now returns a literal (0, 0n, null, false, [] ...) or
# does nothing instead of throwing X. Still throws X (other message) = clean. Another error class, another return, or
# the guard gone = undecidable (E1/E4's job, or the condition may no longer arise).
GUARD = re.compile(r"^(\s*)if \((.*)\) \{\s*$")
LITERAL_RETURN = re.compile(r"^\s*return(?:\s+(?:null|undefined|false|true|0|0n|-1|''|\"\"|\[\]|\{\}))?\s*;?\s*$")


def _member_end(ls, j, ce):
    return F._member_end(ls, j, ce)


def guards(ls, j, end):
    """[(if line, end line, condition, body lines)] of the `if (...) {` blocks in a member body."""
    out = []
    for i in range(j + 1, end):
        m = GUARD.match(ls[i])
        if not m:
            continue
        ind = m.group(1)
        k = next((k for k in range(i + 1, end) if re.match("^" + ind + r"\}", ls[k])), None)
        if k is None:
            continue
        out.append((i, k, re.sub(r"\s+", " ", m.group(2)).strip(), ls[i + 1:k]))
    return out


def _throw_of(body):
    """X when the body is exactly one `throw new X(...)` statement."""
    body = [l for l in body if l.strip() and not l.strip().startswith("//")]
    if not body:
        return None
    m = re.match(r"^(\s*)throw new ([A-Z][\w$]*)\(", body[0])
    if not m:
        return None
    ind = len(m.group(1))
    if any(len(l) - len(l.lstrip()) <= ind and not re.match(r"^\s*[)`'\"]", l) for l in body[1:]):
        return None
    return m.group(2)


def throwdiff_packs(base, head, rel):
    if not (rel.startswith("src/") and rel.endswith(".js")):
        return []
    la, lb = head.lines(rel), base.lines(rel)
    if la is None or lb is None:
        return []
    before = _unique(members(lb))
    out = []
    for key, (cls, ci, j, name, static, getter, b) in sorted(_unique(members(la)).items(), key=lambda x: x[1][2]):
        old = before.get(key)
        if old is None or not old[6] or not b:
            continue
        odoc = _doc(lb, old[6])
        declared = F._doc_names(odoc, "throws")
        if not declared:
            continue
        oend = _member_end(lb, old[2], E.class_end(lb, old[1]))
        end = _member_end(la, j, E.class_end(la, ci))
        if oend is None or end is None:
            continue
        now = {}
        for g in guards(la, j, end):
            now.setdefault(g[2], []).append(g)
        items = []
        for (gi, gk, cond, body) in guards(lb, old[2], oend):
            x = _throw_of(body)
            if x is None or x not in declared:
                continue
            hits = now.get(cond, [])
            nb = [l.strip() for l in hits[0][3]] if len(hits) == 1 else None
            if nb is not None and nb == [l.strip() for l in body]:
                continue                                       # the guard didn't change
            items.append((cond, x, [l.strip() for l in lb[gi:gk + 1]], hits))
        if not items:
            continue
        facts = [f"DECLARED @throws OF {cls}.{name} BEFORE THIS PR:"]
        facts += [f"  {t[:200]}" for t in _dedent(odoc) if "@throws" in t]
        facts.append("GUARDS THAT THREW A DECLARED ERROR BEFORE THIS PR:")
        idx = [ci] + list(range(b[0], b[1] + 1)) + [j]
        res = []
        for cond, x, text, hits in items:
            facts.append("  " + " ".join(text)[:300])
            if len(hits) != 1:
                res.append((cond, x, "gone" if not hits else "several", None))
                continue
            gi, gk, _, body = hits[0]
            idx += list(range(max(j + 1, gi - 2), min(end, gk + 2) + 1))
            res.append((cond, x, body, gi))
        idx.append(end)
        p = _pack("throwdiff", rel, la, idx, facts, cls=cls, name=name, guards=res)
        if p:
            out.append(p)
    return out


def throwdiff_detect(p):
    fs, why = [], []
    for cond, x, body, gi in p["guards"]:
        if gi is None:
            why.append(f"E5: the guard `{cond[:60]}` is {body} now")
            continue
        code = [(gi + 1 + n, l) for n, l in enumerate(body) if l.strip() and not l.strip().startswith("//")]
        if _throw_of(body) == x:
            continue
        if not code:
            fs.append(("E5", gi + 1, ""))
        elif len(code) == 1 and LITERAL_RETURN.match(code[0][1]):
            fs.append(("E5", code[0][0] + 1, ""))
        else:
            why.append(f"E5: the guard `{cond[:60]}` does something else now")
    return (fs, []) if fs and not why else ([], why)


# ==================================================================== kind "sdktypedef": jsdoc R14 (advisory)
# One local `@typedef {Object} N` (>= 2 @property) of a src file, with, as FACTS, what every package the file imports
# (runtime or typedef import; not WDK's own @tetherto packages, not relative paths) exports under the same name N.
# R14 = an imported SDK exports an interface / object type N whose fields include every documented property (the
# typedef redefines the SDK type). Same name with other fields / a non-object type, or an SDK whose .d.ts can't be
# read = undecidable. No imported SDK exports N = clean (renamed copies are not caught: narrow by design).
def sdk_specs(fx, path):
    specs = {s for s, _, _ in fx.imports(path).values()} | {s for s, _, _ in fx.typedef_imports(path).values()}
    return sorted(s for s in specs if not s.startswith((".", "#", "@tetherto/", "node:"))
                  and s.split("/")[0] not in NODE_BUILTINS)


NODE_BUILTINS = {"crypto", "buffer", "events", "util", "fs", "path", "os", "stream", "url", "http", "https", "net", "tls",
                 "assert", "process", "child_process", "zlib", "querystring", "string_decoder", "timers", "dns"}


def sdktypedef_packs(fx, rel):
    if not (rel.startswith("src/") and rel.endswith(".js")):
        return []
    path = os.path.join(fx.root, rel)
    ls = fx.lines(path)
    if not ls:
        return []
    specs = sdk_specs(fx, path)
    if not specs:
        return []
    blocks = typedef_blocks(ls)
    out = []
    for name, (i, t, props) in sorted(fx.local_typedefs(path).items(), key=lambda x: x[1][0]):
        if t != "Object" or len(props) < 2 or name not in blocks:
            continue
        b0, b1 = blocks[name][0], blocks[name][1]
        facts = [f"IMPORTED PACKAGES: {', '.join(specs)}", f"SDK TYPES NAMED {name}:"]
        got = []
        for s in specs:
            r = fx.sdk_type(path, s, name)
            got.append((s, r))
            if r == UNKNOWN:
                facts.append(f"  {s}: unknown (its .d.ts can't be read)")
            elif r is None:
                facts.append(f"  {s}: none")
            elif r[2] is None:
                facts.append(f"  {s}: {r[1]} {name} (not an object type)")
            else:
                facts.append(f"  {s}: {r[1]} {name} {{{', '.join(r[2][:16])}{', …' if len(r[2]) > 16 else ''}}}")
        p = _pack("sdktypedef", rel, ls, range(b0, b1 + 1), facts, name=name, typedef_line=i, props=[x[0] for x in props],
                  sdk=got)
        if p:
            out.append(p)
    return out


def sdktypedef_detect(p):
    for s, r in p["sdk"]:
        if r not in (None, UNKNOWN) and r[2] and set(p["props"]) <= set(r[2]):
            return [("R14", p["typedef_line"] + 1, f"/** @typedef {{import('{s}').{p['name']}}} {p['name']} */")], []
    why = [f"R14: {s} can't be read" for s, r in p["sdk"] if r == UNKNOWN]
    why += [f"R14: {s} exports another {p['name']}" for s, r in p["sdk"] if r not in (None, UNKNOWN)]
    return [], why


# ==================================================================== all kinds
DETECT = {"dtsdiff": dtsdiff_detect, "deprecdiff": deprecdiff_detect, "throwdiff": throwdiff_detect,
          "sdktypedef": sdktypedef_detect}


def detect(p):
    return DETECT[p["kind"]](p)


def undecidable(p):
    return detect(p)[1]


def diff_packs(base, head, rels):
    """Every PR-diff pack of the changed files `rels` (repo-relative) between two Trees."""
    out = []
    for rel in sorted(set(rels)):
        out += dtsdiff_packs(base, head, rel) + deprecdiff_packs(base, head, rel) + throwdiff_packs(base, head, rel)
    return out


def changed_files(root, base, head):
    """Repo-relative files a diff base...head adds or modifies (src/**/*.js, index.js, types/**/*.d.ts)."""
    r = subprocess.run(["git", "-C", root, "diff", "--name-only", "--diff-filter=AM", f"{base}...{head}" if head else base],
                       capture_output=True, text=True)
    return [f for f in r.stdout.split() if f == "index.js" or (f.startswith("src/") and f.endswith(".js"))
            or (f.startswith("types/") and f.endswith(".d.ts"))]


def pr_packs(root, base_rev, head_rev=None, rels=None):
    """The diff packs of a pull request: base = merge-base side (git), head = the working tree (head_rev None) or a
    revision. A changed .d.ts brings in its JS file (the JS side decides what is reviewed)."""
    base, head = Tree(root, base_rev), Tree(root, head_rev)
    rels = rels if rels is not None else changed_files(root, base_rev, head_rev)
    js = set()
    for f in rels:
        if f.startswith("types/src/") and f.endswith(".d.ts"):
            js.add(f[len("types/"):-5] + ".js")
        else:
            js.add(f)
    return diff_packs(base, head, js)
