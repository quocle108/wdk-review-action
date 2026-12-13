"""Rule engine: for every trained rule, how to DETECT it in a chunk and how to PLANT it (make a broken copy).

Source of truth: skills/wdk-review-jsdocs.SKILL.md and skills/wdk-review-tests.SKILL.md (the NEW skills) plus
verify/DECISIONS.md; since round 9 also skills/wdk-review-errors.SKILL.md (E6, kind "jsdoc") and
skills/wdk-review-dts.SKILL.md (TD7, TD8, kind "dts"). One section per rule, in rule order, so each rule can be reviewed on its own.
  detect(lines)        -> [(index, suggestion)]          violations already present in the chunk
  plant(lines, ctx)    -> (new_lines, index, suggestion) a realistic broken copy, or None if it doesn't apply
  index      = 0-based line in the chunk (the dataset shows 1-based file line numbers)
  suggestion = the corrected line ONLY when the fix can be seen in the chunk, else "" (never invent values)
  ctx        = facts from the same file the chunk can't show (typedef aliases, typedef properties)
Plants pick ONE realistic form per chunk, deterministically (a hash of the chunk), so the same chunk always gives the
same plant but different chunks give different forms and positions.
Invariant (checked by `dataset.py check`): everything a rule plants, its detector also finds.
Messages and decisions live in <kind>/<rule>/rule.yaml, not here.
"""
import re
import zlib

TAG = r"^\s*\* @[a-z]+(?=\s|$)"                                  # a tag line ('* @tetherto/...' prose is not a tag)
TAGP = r"^\s*\* @"                                               # prefix of 'a tag line named ...'
TYPE_EXPR = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"         # a {type}, nested braces allowed
PRIMITIVE = r"(?:-?\d[\d_]*(?:\.\d+)?n?|'[^']*'|\"[^\"]*\"|`[^`]*`|true|false|null|undefined)"
ONELINE = r"^(\s*)/\*\*\s*(@[a-z].*?)\s*\*/\s*$"                # /** @interface */, /** @protected @type {X} */


# ------------------------------------------------------------------ helpers
def indent(l):
    return l[:len(l) - len(l.lstrip())]


def words(name):
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)).replace("_", " ").lower().strip()


def replace(ls, i, new):
    return ls[:i] + [new] + ls[i + 1:]


def block_end(ls):
    return next((i for i, l in enumerate(ls) if l.strip().endswith("*/")), None)


def declaration(ls):
    end = block_end(ls)
    rest = [x for x in ls[end + 1:] if x.strip()] if end is not None else []
    return rest[0] if rest else ""


def text(ls):
    return "\n".join(ls)


def first(ls, pattern):
    return next((i for i, l in enumerate(ls) if re.search(pattern, l)), None)


VARIANT = 0   # set by dataset.py: variant k of a plant makes different choices for the same chunk (k=0 is the original choice)


def pick(ls, n, salt=""):
    """A deterministic choice in range(n) for this chunk (same chunk + same VARIANT -> same choice)."""
    if not n:
        return 0
    return (zlib.crc32((salt + text(ls)).encode()) + VARIANT) % n   # VARIANT k walks through the options in turn


def choose(ls, options, salt=""):
    return options[pick(ls, len(options), salt)] if options else None


def type_of(l):
    m = re.search(TYPE_EXPR, l)
    return m.group(0)[1:-1] if m else ""


def cont(ls, i):
    """The wrapped continuation lines of the tag on line i, joined."""
    j, extra = i + 1, []
    while j < len(ls) and re.match(r"^\s*\*\s+[^@\s/]", ls[j]):
        extra.append(ls[j].strip()[1:].strip())
        j += 1
    return " ".join(extra)


def cont_end(ls, i):
    j = i + 1
    while j < len(ls) and re.match(r"^\s*\*\s+[^@\s/]", ls[j]):
        j += 1
    return j


def code_only(l):
    """The line without string literals and // comments (test titles and comments are not code)."""
    l = re.sub(r"//.*$", "", l)
    return re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`(?:[^`\\]|\\.)*`", "''", l)


def expand(ls):
    """A one-line block (/** @a @b {X} */) written as a multi-line block, so every detector sees normal tag lines.
    Returns (lines, n): the first n expanded lines all map back to chunk line 0."""
    m = re.match(ONELINE, ls[0]) if ls else None
    if not m:
        return ls, 0
    ind, body = m.groups()
    tags = [t for t in re.split(r"\s+(?=@[a-z]+\b)", body) if t]
    new = [f"{ind}/**"] + [f"{ind} * {t}" for t in tags] + [f"{ind} */"]
    return new + ls[1:], len(new)


# ================================================================== JSDoc
# ---- R1 description before tags
def _r1_exempt(ls):
    """NEW R1: only the minimal @private / @internal markers and @typedef {import(...)} aliases have no description."""
    end = block_end(ls)
    body = [l for l in ls[1:end] if l.strip() not in ("*", "")]
    tags = [re.match(r"^\s*\* @(\w+)", l).group(1) for l in body if re.match(TAG, l)]
    if body and len(tags) == len(body) and set(tags) <= {"private", "internal"}:
        return True                                          # minimal marker, maybe written on several lines
    if re.search(r"@typedef \{import\(", text(ls[:end + 1])) and set(tags) <= {"typedef", "template"} and len(tags) == len(body):
        return True                                          # import alias (+ @template for a generic alias)
    return False


def j_r1_detect(ls):
    if len(ls) > 1 and ls[0].strip() == "/**" and re.match(TAG, ls[1]) and "@protected" not in text(ls) \
            and not _r1_exempt(ls):
        return [(0, "")]
    return []  # (@protected without description is R7, the more specific rule)


ONELINER_TAGS = ("implements", "extends", "interface", "abstract", "type")


def j_r1_plant(ls, ctx):
    if ls[0].strip() != "/**" or "@protected" in text(ls):
        return None
    end = block_end(ls)
    t = next((i for i, l in enumerate(ls) if re.match(TAG, l)), None)
    if t is None or t < 2 or end is None:
        return None
    forms = []
    tags = [l for l in ls[t:end] if l.strip() not in ("*", "")]
    names = [re.match(r"^\s*\* @(\w+)", l).group(1) if re.match(TAG, l) else None for l in tags]
    one = indent(ls[0]) + "/** " + " ".join(l.strip()[2:] for l in tags) + " */"
    if tags and all(n in ONELINER_TAGS for n in names) and len(one) <= 100 \
            and (names != ["type"] or not re.match(r"^\s*this\.", declaration(ls))):
        forms.append(([one] + ls[end + 1:], 0, ""))         # WDK's own form: /** @implements {IWalletAccount<string>} */
    new = [ls[0]] + ls[t:]
    first_tag = re.match(r"^\s*\* @(\w+)", ls[t]).group(1)
    if first_tag != "param" or pick(ls, 2, "r1") == 0:      # @param-first dominates WDK: keep only half of them
        forms.append((new, 0, ""))                          # description removed
    forms = [f for f in forms if any(i == 0 for i, _ in j_detect("R1", f[0]))]
    return choose(ls, forms, "r1form")


# ---- R2 {Object} in @typedef kind-markers and @template constraints
def j_r2_detect(ls):
    return [(i, l.replace("{object}", "{Object}")) for i, l in enumerate(ls) if re.search(r"@(?:typedef|template) \{object\}", l)]


def j_r2_plant(ls, ctx):
    i = first(ls, r"@(?:typedef|template) \{Object\}")
    return (replace(ls, i, ls[i].replace("{Object}", "{object}")), i, ls[i]) if i is not None else None


# ---- R3 dash between name and description
R3_NAME = r"^(\s*\* @(?:param|property)\s*" + TYPE_EXPR + r"\s*\[?[\w.$]+(?:=[^\]]*)?\]?)"
R3_BAD = R3_NAME + r"(?:\s+(?!-\s)\S|:\s)"


def j_r3_detect(ls):
    return [(i, "") for i, l in enumerate(ls) if re.match(R3_BAD, l)]


def j_r3_plant(ls, ctx):
    hosts = [(i, m) for i, l in enumerate(ls) if (m := re.match(R3_NAME + r" - (.*)$", l))]
    if not hosts:
        return None
    i, m = choose(ls, hosts, "r3")                          # any position, not always the first tag
    form = choose(ls, ["{a} {b}"] * 5 + ["{a} — {b}", "{a}: {b}"], "r3form")
    return replace(ls, i, form.format(a=m.group(1), b=m.group(2))), i, ls[i]


# ---- R4 no [name=value] default syntax (@param, @property, @template)
def j_r4_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.match(r"^\s*\* @(?:param|property)\s*" + TYPE_EXPR + r"\s*\[[\w.$]+\s*=", l)
            or re.match(r"^\s*\* @template(?:\s*" + TYPE_EXPR + r")?\s*\[\w+\s*=", l)]


def j_r4_plant(ls, ctx):
    forms = []
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @(?:param|property) " + TYPE_EXPR + r" )\[([\w.$]+)\] - (.*?)\s*\(default: ([^()]+)\)\.?\s*$", l)
        if m and re.match(r"^(?:-?[\d_,.]+n?|'[^']*'|\"[^\"]*\"|true|false|null|\{\}|\[\])$", m.group(4).strip()):
            v = m.group(4).strip()
            v = v.replace(",", "") if re.match(r"^-?[\d_,.]+n?$", v) else v
            forms.append((replace(ls, i, f"{m.group(1)}[{m.group(2)}={v}] - {m.group(3).rstrip(',;')}."), i, ""))
        m = re.match(r"^(\s*\* @template )\{([^{}]+)\} (\w+)\s*$", l)
        if m and "@typedef" not in text(ls):                # @template {X} T -> @template [T=X]
            forms.append((replace(ls, i, f"{m.group(1)}[{m.group(3)}={m.group(2)}]"), i, ""))
    return choose(ls, forms, "r4")


# ---- R5 @private only on class/namespace members (any module-level declaration)
MODULE_DECL = r"^(?:export\s+)?(?:default\s+)?(?:const|let|var|(?:async\s+)?function\*?|class)\s"


def j_r5_detect(ls):
    if ls[0].strip() == "/**" and re.search(r"^\s*\* @private\b", text(ls), re.M) and re.match(MODULE_DECL, declaration(ls)):
        return [(first(ls, r"^\s*\* @private\b"), "")]
    return []


def j_r5_plant(ls, ctx):
    end = block_end(ls)
    if end is None or ls[0].strip() != "/**" or "@private" in text(ls) or not re.match(MODULE_DECL, declaration(ls)) \
            or declaration(ls).startswith("export") or "@typedef" in text(ls) or re.match(TAG, ls[1]):
        return None                                         # only module-private helpers that have a description
    t = next((i for i, l in enumerate(ls) if re.match(TAG, l)), end)
    if t < end and pick(ls, 3, "r5") == 0:
        t = end                                             # sometimes the last tag
    return ls[:t] + [indent(ls[0]) + " * @private"] + ls[t:], t, ""


# ---- R6 a _member must carry @private (reversed in the NEW skill: documentation under @private is fine)
MEMBER = r"^\s*(?:static\s+)?(?:async\s+)?(?:get\s+|set\s+)?\*?(?:this\.)?_\w+\s*(?:\(|=|;|$)"
METHOD_ONLY = r"^\s+(?:static\s+)?(?:async\s+)?(?:get\s+|set\s+)?\*?_\w+\s*\(.*\)\s*\{"


def j_r6_detect(ls):
    if ls[0].strip().startswith("/**"):
        if re.match(MEMBER, declaration(ls)) and not re.search(r"@(?:private|protected|internal|typedef|callback)\b", text(ls)):
            return [(0, "")]                                # documented _member without a visibility tag
        return []
    if len(ls) == 1 and re.match(METHOD_ONLY, ls[0]):      # bare, undocumented _method (bare-declaration chunk)
        return [(0, "")]
    return []


def j_r6_plant(ls, ctx):
    if len(ls) == 2 and ls[0].strip() == "/** @private */" and re.match(METHOD_ONLY, ls[1]):
        return [ls[1]], 0, ""                               # the marker was never written
    i = first(ls, r"^\s*\* @private\s*$")
    if i is not None and ls[0].strip() == "/**" and re.match(MEMBER, declaration(ls)) and not re.match(TAG, ls[1]):
        return ls[:i] + ls[i + 1:], 0, ""                   # documented private member without @private
    return None


# ---- R7 @protected members need full documentation
METHOD_DECL = r"^\s*(?:static\s+)?(?:async\s+)?\*?#?_?\w+\s*\("
PROP_DECL = r"^\s*(?:this\.\w+\s*=|(?:static\s+)?(?:get\s+)?#?\w+\s*(?:=|\(\s*\)\s*\{|$))"
PARAM_TOP = TAGP + r"param\s*" + TYPE_EXPR + r"\s*\[?[\w$]+(?![.\w$])"


def _params(decl):
    """Top-level parameters of a one-line signature (a destructured param counts as one); None if it spans lines."""
    i = decl.find("(")
    if i < 0:
        return None
    depth, cur, out = 0, "", []
    for ch in decl[i:]:
        if ch in "([{":
            depth += 1
            if depth == 1:
                continue
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                break
        if ch == "," and depth == 1:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    else:
        return None                                         # signature continues on the next line
    out.append(cur)
    return [p.strip() for p in out if p.strip()]


def _is_method(decl):
    return bool(re.match(METHOD_DECL, decl)) and not decl.strip().startswith(("constructor", "if", "for", "while", "return"))


def j_r7_detect(ls):
    t = text(ls)
    if "@protected" not in t or "@private" in t or ls[0].strip() != "/**":
        return []
    if len(ls) > 1 and re.match(TAG, ls[1]):
        return [(0, "")]                                    # no description
    decl = declaration(ls)
    if _is_method(decl):
        params = _params(decl)
        documented = len(re.findall(r"@param\s*" + TYPE_EXPR + r"\s*\[?[\w$]+(?![.\w$])", t))
        if "@returns" not in t or (params is not None and documented < len(params)):
            return [(0, "")]
    elif re.match(PROP_DECL, decl) and not decl.strip().startswith(("constructor", "if")) and "@type" not in t:
        return [(0, "")]                                    # property without @type
    return []


def j_r7_plant(ls, ctx):
    t = text(ls)
    if "@protected" not in t or "@private" in t or ls[0].strip() != "/**" or j_r7_detect(ls):
        return None
    decl, end = declaration(ls), block_end(ls)
    is_method = _is_method(decl)
    tags = [k for k, l in enumerate(ls) if re.match(TAG, l)]
    options = []
    if tags and tags[0] >= 2:                               # 1. no description (the skill's main example)
        options.append([ls[0]] + ls[tags[0]:])
        tag_lines = [l.strip()[2:] for l in ls[tags[0]:end] if l.strip() not in ("*", "")]
        one = indent(ls[0]) + "/** " + " ".join(tag_lines) + " */"
        if not is_method and len(tag_lines) <= 2 and len(one) <= 100:
            options.append([one] + ls[end + 1:])            #    the skill's one-liner: /** @protected @type {number} */
    i = first(ls, TAGP + r"type\b")
    if i is not None and not is_method:                     # 2. property without @type
        options.append(ls[:i] + ls[i + 1:])
    i = first(ls, TAGP + r"returns\b")
    if i is not None and is_method:                         # 3. method without @returns (void ones included)
        options.append(ls[:i] + ls[cont_end(ls, i):])
    ps = [k for k, l in enumerate(ls) if re.match(PARAM_TOP, l)
          and not (k + 1 < len(ls) and re.match(r"^\s*\* @param\s*" + TYPE_EXPR + r"\s*\[?\w+\.", ls[k + 1]))]
    if ps and is_method and isinstance(_params(decl), list):
        k = choose(ls, ps, "r7param")                       # 4. one parameter left undocumented, any position
        options.append(ls[:k] + ls[cont_end(ls, k):])
    options = [o for o in options if any(i == 0 for i, _ in j_detect("R7", o))]
    o = choose(ls, options, "r7")
    return (o, 0, "") if o else None


# ---- R9 @implements vs @extends (redundant @extends; bare generic interface)
GENERIC = {"IWalletAccount", "IMultisigCoordinator", "WalletManager"}   # from @template on their WDK declarations (decision 12)


def j_r9_detect(ls):
    out = []
    m = re.match(r"^export (?:default )?class \w+ extends (\w+)", declaration(ls))
    if m:
        out += [(i, "") for i, l in enumerate(ls) if re.match(r"^\s*\* @(?:extends|augments) \{?" + m.group(1) + r"\}?\s*$", l)]
    out += [(i, "") for i, l in enumerate(ls)
            if (g := re.match(r"^\s*\* @implements \{(\w+)\}\s*$", l)) and g.group(1) in GENERIC]
    return out


def j_r9_plant(ls, ctx):
    for i, l in enumerate(ls):                              # @implements {IWalletAccount<X>} -> bare generic name
        m = re.match(r"^(\s*(?:/\*\*|\*) @implements \{)(\w+)<.*>(\}(?:\s*\*/)?\s*)$", l)
        if m and m.group(2) in GENERIC:
            return replace(ls, i, f"{m.group(1)}{m.group(2)}{m.group(3)}"), i, l
    end = block_end(ls)
    m = re.match(r"^export (?:default )?class \w+ extends (\w+)", declaration(ls))
    if end is None or not m or re.search(r"@(?:extends|augments)\b", text(ls)) or ls[0].strip() != "/**":
        return None
    tag = choose(ls, [f"@extends {{{m.group(1)}}}", f"@extends {{{m.group(1)}}}", f"@extends {m.group(1)}"], "r9form")
    line = indent(ls[0]) + " * " + tag
    t = next((i for i, l in enumerate(ls) if re.match(TAG, l)), end)
    at = choose(ls, [end, t], "r9pos")                      # last tag, or before the other tags
    return ls[:at] + [line] + ls[at:], at, ""


# ---- R11 short alias, no inline import()
def j_r11_detect(ls):
    return [(i, "") for i, l in enumerate(ls) if re.match(r"^\s*\* @(?:param|returns|property|type) \{[^}]*import\(", l)]


def j_r11_plant(ls, ctx):
    aliases = ctx.get("aliases", {})
    hosts = []
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @(?:param|returns|property|type) )(" + TYPE_EXPR + ")(.*)$", l)
        if not m:
            continue
        for n in re.finditer(r"(?<![\w.'\"])([A-Z]\w+)(?![\w'\"])", m.group(2)):
            if n.group(1) in aliases:
                hosts.append((i, m, n))
    if not hosts:
        return None
    i, m, n = choose(ls, hosts, "r11")
    q = choose(ls, ["'", "'", '"'], "r11q")                 # WDK uses both quote styles
    typ = m.group(2)
    new_typ = typ[:n.start()] + f"import({q}{aliases[n.group(1)]}{q}).{n.group(1)}" + typ[n.end():]
    return replace(ls, i, m.group(1) + new_typ + m.group(3)), i, ls[i]


# ---- R12 x[] not Array<x>; Record<string, T> not index signatures
INDEX_SIG = r"\{\s*\[\s*\w+\s*:\s*string\s*\]\s*:"


def j_r12_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.match(r"^\s*\* @(?:param|returns|property|type|typedef)\s*\{", l)
            and (re.search(r"\bArray<", type_of(l)) or re.search(INDEX_SIG, type_of(l)))]


def j_r12_plant(ls, ctx):
    forms, unions = [], []
    for i, l in enumerate(ls):
        if not re.match(r"^\s*\* @(?:param|returns|property|type)\b", l):
            continue
        for m in re.finditer(r"(?<![.\w])(\w+|\([^()]+\))\[\](?!\[)", l):     # Word[] or (A | B)[]
            inside = l.rfind("{", 0, m.start()) > l.rfind("}", 0, m.start())
            if inside and not re.search(r"readonly\s+$", l[:m.start()]):
                union = m.group(1).startswith("(")
                inner = m.group(1)[1:-1] if union else m.group(1)
                (unions if union else forms).append((replace(ls, i, l[:m.start()] + f"Array<{inner}>" + l[m.end():]), i, l))
        m = re.search(r"\bRecord<string,\s*([^<>{}]+?)>", l)
        if m and m.group(1).strip() != "unknown":           # Record<string, T> -> index signature
            forms.append((replace(ls, i, l[:m.start()] + "{ [key: string]: " + m.group(1).strip() + " }" + l[m.end():]), i, l))
    return choose(ls, unions or forms, "r12")               # Array<A | B> is the most common real form: prefer it


# ---- R13 never bare Object / object as a value type (except the {Object} options bag)
R13_BAD = r"^\s*\* @(?:param|returns|property|type) \{(?:[^}]*[<|(, ])?(?:Object|object)(?:[>|)\[, ][^}]*)?\}"
R13_NOT_OBJECT = r"^(?:Object|Promise|Error|Uint8Array|Buffer|Blockchain|Commitment|Finality|Address|\w*Reason|\w*Status|\w*Error)$"


def _bag(ls, i):
    m = re.match(r"^\s*\* @(param|property) \{Object\} \[?(\w+)\]?", ls[i])
    return bool(m) and any(re.match(r"^\s*\* @%s\s*%s\s*\[?%s\." % (m.group(1), TYPE_EXPR, m.group(2)), x) for x in ls[i + 1:])


def j_r13_detect(ls):
    return [(i, "") for i, l in enumerate(ls) if re.match(R13_BAD, l) and not _bag(ls, i)]


def j_r13_plant(ls, ctx):
    forms = []
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @(?:param|returns|property|type) \{)(Promise<)?([A-Z]\w+)(\[\])?(>?\})(.*)$", l)
        if m and not re.match(R13_NOT_OBJECT, m.group(3)) and m.group(3) not in ctx.get("enums", ()):
            forms.append((replace(ls, i, f"{m.group(1)}{m.group(2) or ''}Object{m.group(4) or ''}{m.group(5)}{m.group(6)}"), i, ""))
        if re.match(r"^\s*\* @param \{Object\} \[?\w+\]?", l) and _bag(ls, i):
            forms.append((replace(ls, i, l.replace("{Object}", "{object}", 1)), i, l))   # lowercase options bag (decision 5)
    forms = [f for f in forms if any(k == f[1] for k, _ in j_r13_detect(f[0]))]
    return choose(ls, forms, "r13")


# ---- R17 one @throws per distinct condition (NEW meaning; generic Error is wdk-review-errors' business)
REASON_ERRORS = r"(?:Transaction|Transfer|Swap|Bridge|Supply|Borrow|Repay|Withdraw|Buy|Sell|Sda|Lending|Swidge)Error"
R17_MERGED = r"^\s*\* @throws \{(?!" + REASON_ERRORS + r"\})\w+\} If [^,():]+, or (?:if )?[^,():]+\.?\s*$"
R17_ALLOW = {   # merged conditions the regex can't see (hand list, verify/sync-jsdocs.md R17)
    "@throws If the secret is too short or the checksum does not match.",
    "@throws {Error} If the address is not a valid hex string or exceeds 32 bytes.",
    "@throws {Error} If the amount is negative, fractional, or exceeds the u64 maximum.",
    "@throws {Error} If the relay estimate changes the requested transfer or returns an invalid commission message.",
    "@throws {Error} If the value is negative or exceeds the u64 maximum (2^64 - 1).",
    "@throws {HorizonRequestError} If the server answers with a non-retryable error or retries run out.",
    "@throws {NoSuchElementError} The account must exist and must be a program config.",
    "@throws {NoSuchElementError} The multisig and a proposal at that id must exist.",
    "@throws {PolicyConfigurationError} If `options` is not a plain object or any field fails schema validation.",
    "@throws {UnsupportedRouteError} If either chain is unknown or both are the same.",
    "@throws {ValueError} If the address or options are not valid.",
    "@throws {ValueError} If the path is absolute or not a valid BIP-32 path.",
    "@throws {ValueError} If the seed or the path is not valid.",
    "@throws {ValueError} If the seed phrase is invalid, if the seed is not 16 to 64 bytes, or if the path is not valid.",
    "@throws {ValueError} If the transaction mixes fee fields that its type doesn't support, or if it is an EIP-4844 (type 3) blob transaction.",
    "@throws {ValueError} The secret must be given, and must be 32 or 64 bytes.",
    "@throws {ValueError} The permission mask must be valid, and the address must not already be a member.",
    "@throws {ValueError} The index must be in range, and the address must be valid base58 and belong to this multisig.",
    "@throws {ValueError} The two addresses must differ, the old one must be a member, and the new one must not be.",
}
R17_ALLOW_PREFIX = (   # long squads texts, matched on their start
    "@throws {PolicyConfigurationError} If the policy does not match the schema or violates a cross-field rule",
    "@throws {ValueError} The configured multisig must derive from `createKeySecret`, the owners must",
    "@throws {ValueError} The proposal must be approved rather than in another status, its time lock",
    "@throws {ValueError} The signer must not have approved the proposal already,",
    "@throws {ValueError} The transaction must be one arm of `SolanaTransaction`, must carry",
)
R17_BORDERLINE = (   # decision 8: left out of the data (not labelled either way)
    "is invalid or has missing required fields.",
    "If the wallet manager or the given signer has been disposed.",
    "If the wallet manager or the signer has been disposed.",
    "If the password is wrong or the payload was tampered with.",
    "negative or past the hardened boundary",
    "id, script, or value doesn't match",
    "the nonce, or the chainId",
)


def _throws_text(ls, i):
    return (ls[i].strip()[2:] + " " + cont(ls, i)).strip()


# Lists of conditions the two-item R17_MERGED pattern misses (round 8). Kept narrow on purpose:
#   chained "if" clauses:    'If A, if B, or if C.'  /  'If A and is not, if B, ...'
#   a list of 3+ predicates: 'If the path is absolute, not a valid BIP-32 path or not fully hardened.'
#     only when the first item is a whole clause (has its own verb), so a list of SUBJECTS sharing one predicate
#     ('If the target chain, token, amount or recipient is not valid.', decision 8's 'id, script, or value') and
#     a list of quoted values ('"FAST", "MEDIUM" or "SLOW"') are not flagged.
R17_ITEM = r"[^,():;\"'`]+"
R17_AUX = r"\b(?:is|are|was|were|has|have|had|isn't|aren't|hasn't|haven't|does|do|did|doesn't|don't|can|cannot|can't|must)\b"
R17_HEAD = r"^\s*\* @throws \{(?!" + REASON_ERRORS + r"\})\w+\} If "
R17_IF_CHAIN = R17_HEAD + R17_ITEM + r"(?:, " + R17_ITEM + r")*, (?:or )?if " + R17_ITEM + r"(?:, (?:or )?(?:if )?" + R17_ITEM + r")*\.?\s*$"
R17_LIST = R17_HEAD + r"(" + R17_ITEM + r"), (?!(?:or|and|which|whose|e\.g|such|as|because|when|unless)\b)" + R17_ITEM \
    + r"(?:, (?!(?:or|and)\b)" + R17_ITEM + r")*,? or " + R17_ITEM + r"\.?\s*$"


def _r17_list(t):
    m = re.match(R17_LIST, "  * " + t)
    return bool(m) and bool(re.search(R17_AUX, m.group(1)))


def j_r17_detect(ls):
    out = []
    for i, l in enumerate(ls):
        if not re.match(r"^\s*\* @throws\b", l):
            continue
        t = _throws_text(ls, i)
        if re.match(R17_MERGED, l) and not cont(ls, i) or t in R17_ALLOW or t.startswith(R17_ALLOW_PREFIX) \
                or re.match(R17_IF_CHAIN, "  * " + t) or _r17_list(t):
            out.append((i, ""))
    return out


def j_r17_plant(ls, ctx):          # two adjacent one-line "If …" tags merged into one
    hosts = []
    for i in range(len(ls) - 1):
        a = re.match(r"^(\s*\* @throws \{(?!" + REASON_ERRORS + r"\})(\w+)\} If )([^,():]+?)\.?\s*$", ls[i])
        b = re.match(r"^\s*\* @throws \{(\w+)\} If ([^,():]+?)\.?\s*$", ls[i + 1])
        if a and b and not re.match(r"^\s*\*\s+[^@\s/]", ls[i + 2] if i + 2 < len(ls) else ""):
            hosts.append((a.group(2) == b.group(1), (ls[:i] + [f"{a.group(1)}{a.group(3)}, or {b.group(2)}."] + ls[i + 2:], i, "")))
    same = [h for s_, h in hosts if s_]                     # WDK's real merges keep one class: prefer a same-class pair
    return choose(ls, same or [h for _, h in hosts], "r17")


def r17_borderline(ls):
    return any(re.match(r"^\s*\* @throws\b", l) and any(b in _throws_text(ls, i) for b in R17_BORDERLINE) for i, l in enumerate(ls))


# ---- R18 external documentation URLs via @see (inline markdown links included; example/default values are not docs)
R18_VALUE_URL = r"(?:(?:e\.g\.,?|default:?|defaults to)\s*[\"'`]?|[\"'`])https?://\S*"


def j_r18_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.match(r"^\s*\*(?!\s*@see\b)", l) and re.search(r"https?://", re.sub(R18_VALUE_URL, "", l))]


def _link_label(url):
    m = re.search(r"bip-0*(\d+)", url, re.I) or re.search(r"/BIPs?/.*?(\d+)", url)
    if m:
        return f"BIP-{m.group(1)}"
    m = re.search(r"eip-(\d+)", url, re.I)
    if m:
        return f"EIP-{m.group(1)}"
    m = re.search(r"/(?:slip|SLIP)-?0*(\d+)", url)
    if m:
        return f"SLIP-{m.group(1)}"
    return None


R18_DOCS = [
    ("BIP-32", "https://github.com/bitcoin/bips/blob/master/bip-0032.mediawiki"),
    ("BIP-39", "https://github.com/bitcoin/bips/blob/master/bip-0039.mediawiki"),
    ("BIP-44", "https://github.com/bitcoin/bips/blob/master/bip-0044.mediawiki"),
    ("BIP-84", "https://github.com/bitcoin/bips/blob/master/bip-0084.mediawiki"),
    ("EIP-1559", "https://eips.ethereum.org/EIPS/eip-1559"),
    ("EIP-712", "https://eips.ethereum.org/EIPS/eip-712"),
    ("ERC-4337", "https://eips.ethereum.org/EIPS/eip-4337"),
    ("SLIP-10", "https://github.com/satoshilabs/slips/blob/master/slip-0010.md"),
    ("the TON docs", "https://docs.ton.org/develop/smart-contracts/fees"),
    ("the Tron docs", "https://developers.tron.network/docs/resource-model"),
    ("the Solana docs", "https://solana.com/docs/core/fees"),
    ("the Spark docs", "https://docs.spark.money/wallet/overview"),
    ("the WDK docs", "https://docs.wallet.tether.io/sdk/get-started"),
    ("the API reference", "https://api.example-explorer.io/docs#tag/transactions"),
    ("the RPC spec", "https://ethereum.org/en/developers/docs/apis/json-rpc/"),
    ("the Safe docs", "https://docs.safe.global/sdk/protocol-kit"),
]
R18_FORMS = ["see_tag", "markdown", "see", "docs_line", "paren", "ref_line", "param"]


def _r18_desc(ls):
    """Plain description lines (between '/**' and the first tag) without a URL."""
    t = first(ls, TAG)
    end = t if t is not None else len(ls)
    return [i for i in range(end) if re.match(r"^\s*\* \S", ls[i]) and not re.match(TAGP, ls[i]) and "http" not in ls[i]]


def _r18_form(ls, form, label, url):
    """One way people put a documentation link into JSDoc text; returns (new lines, line index) or None."""
    if form == "see_tag":   # an existing '@see <url>' moved into the description text
        for i, l in enumerate(ls):
            m = re.match(r"^(\s*\* )@see (https?://\S+)\s*$", l)
            if m and first(ls[:i], TAG) is None:
                return replace(ls, i, m.group(1) + choose(ls, ["Docs: {}", "See {} for details.", "Reference: {}"], "r18").format(m.group(2))), i
        return None
    if form == "param":
        ps = [i for i, l in enumerate(ls) if re.match(r"^\s*\* @(param|property) .* - .*\.$", l) and "http" not in l]
        if not ps:
            return None
        i = choose(ls, ps, "r18p")
        return replace(ls, i, ls[i].rstrip()[:-1] + f", see {url}."), i
    desc = _r18_desc(ls)
    if not desc:
        return None
    i, last = desc[0], desc[-1]
    ends = lambda j: ls[j].rstrip().endswith(".")
    pre = re.match(r"^(\s*\* )", ls[last]).group(1)
    if form == "markdown":
        if not label.startswith("the ") and label in ls[i]:
            return replace(ls, i, ls[i].replace(label, f"[{label}]({url})", 1)), i
        if not ends(i):
            return None
        if label.startswith("the "):
            return replace(ls, i, ls[i].rstrip() + f" See [{label[4:]}]({url})."), i
        return replace(ls, i, ls[i].rstrip()[:-1] + f" (see [{label}]({url}))."), i
    if form == "see":
        return (replace(ls, last, ls[last].rstrip() + f" See {url} for details."), last) if ends(last) else None
    if form == "paren":
        return (replace(ls, i, ls[i].rstrip()[:-1] + f" ({url})."), i) if ends(i) else None
    if form in ("docs_line", "ref_line"):
        text_ = f"Docs: {url}" if form == "docs_line" else f"Reference: [{label}]({url})"
        return ls[:last + 1] + [pre + text_] + ls[last + 1:], last + 1
    return None


def j_r18_plant(ls, ctx):
    if j_r18_detect(ls):
        return None
    start = pick(ls, len(R18_FORMS), "r18f")        # variant k starts at the k-th form; unusable forms fall through
    for n in range(len(R18_FORMS)):
        label, url = choose(ls, R18_DOCS, f"r18u{n}")
        r = _r18_form(ls, R18_FORMS[(start + n) % len(R18_FORMS)], label, url)
        if r and r[0] is not None and r[1] in {i for i, _ in j_r18_detect(r[0])}:
            new, idx = r
            return new, idx, ls[idx] if len(new) == len(ls) else ""
    return None


# ---- R21 no blank line between */ and the declaration
NOT_A_DECLARATION = r"^\s*(?:import\b|export \{|export \* from|//|'use strict')"


def j_r21_detect(ls):
    end = block_end(ls)
    if end is not None and end + 2 < len(ls) and not ls[end + 1].strip() and ls[end + 2].strip() \
            and not re.search(r"@(typedef|callback|overload)\b", text(ls)) and not re.match(NOT_A_DECLARATION, declaration(ls)):
        return [(end + 1, "")]
    return []


def j_r21_plant(ls, ctx):
    end = block_end(ls)
    if end is None or end + 1 >= len(ls) or not ls[end + 1].strip() or re.search(r"@(typedef|callback|overload)\b", text(ls)) \
            or re.match(NOT_A_DECLARATION, ls[end + 1]):
        return None
    return ls[:end + 1] + [""] + ls[end + 1:], end + 1, ""


# ---- R22 / R25 named typedef instead of inline object types
def _inline(props):
    return "{ " + ", ".join(f"{n}: {t}" for t, n in props) + " }"


def j_r22_detect(ls):
    return [(i, "") for i, l in enumerate(ls)       # an index signature is R12's business, not R22's
            if re.match(r"^\s*\* @returns \{(?:Promise<)?\{", l) and not re.match(r"^(?:Promise<)?" + INDEX_SIG, type_of(l))]


def j_r22_plant(ls, ctx):
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @returns \{(?:Promise<)?)([A-Z]\w+)(>?\}.*)$", l)
        if m and 2 <= len(ctx.get("typedefs", {}).get(m.group(2), [])) <= 4:   # the real shape, every property
            return replace(ls, i, f"{m.group(1)}{_inline(ctx['typedefs'][m.group(2)])}{m.group(3)}"), i, ""
    return None


INLINE = r"\{\s*\[?[\w$]+\??\s*[:\]]"


def j_r25_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.match(r"^\s*\* @(?:param|property|type|template|implements|extends)\s*\{", l)
            and re.search(INLINE, type_of(l)) and not re.search(INDEX_SIG, type_of(l))]


def j_r25_plant(ls, ctx):
    forms = []
    tds = ctx.get("typedefs", {})
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @type \{)([A-Z]\w+)((?: \| undefined)?\}.*)$", l)
        if m and 2 <= len(tds.get(m.group(2), [])) <= 4:
            forms.append((replace(ls, i, f"{m.group(1)}{_inline(tds[m.group(2)])}{m.group(3)}"), i, ""))
        m = re.match(r"^(\s*\* @(?:param|property) \{)([A-Z]\w+)(\} \[?\w+\]? - .*)$", l)
        if m and 2 <= len(tds.get(m.group(2), [])) <= 4:
            forms.append((replace(ls, i, f"{m.group(1)}{_inline(tds[m.group(2)])}{m.group(3)}"), i, ""))
    return choose(ls, forms, "r25")


# ---- R26 undefined, not null, for uninitialised / cached properties (cache form only)
KEY_MATERIAL = r"(?i)key|seed|secret|mnemonic|entropy"


def j_r26_detect(ls):
    m = next((m for x in ls if (m := re.search(r"this\.(_\w+) = null\s*$", x))), None)
    if m and not re.search(KEY_MATERIAL, m.group(1)):
        return [(i, "") for i, l in enumerate(ls) if re.search(r"@type \{[^}]*\| null\}", l)]
    return []


def j_r26_plant(ls, ctx):
    t, d = first(ls, r"@type \{[^}]*\| undefined\}"), first(ls, r"this\._\w+ = undefined\s*$")
    if t is None or d is None or re.search(KEY_MATERIAL, ls[d]):
        return None
    new = replace(ls, t, ls[t].replace("| undefined}", "| null}"))
    return replace(new, d, new[d].replace("= undefined", "= null")), t, ls[t]


# ---- R28 meaningful descriptions (every @returns too, documented private/internal blocks, no type restating)
FILLER = {"the", "a", "an", "of", "given", "object", "instance", "this", "its", "value"}
ABBR = {"config": "configuration", "configs": "configurations", "tx": "transaction", "txs": "transactions",
        "opts": "options", "addr": "address", "msg": "message", "sig": "signature", "id": "identifier",
        "params": "parameters", "args": "arguments", "info": "information", "num": "number", "idx": "index"}


def _toks(s):
    s = re.sub(r"['’]s\b", "", s.lower())
    out = []
    for w in re.findall(r"[a-z0-9]+", s):
        out.append(w)
        if w in ABBR:
            out.append(ABBR[w])
        if w.endswith("s") and len(w) > 3:
            out.append(w[:-1])
    return out


def _name_words(name):
    return _toks(words(re.sub(r"[^A-Za-z0-9_.]+", " ", name)).replace(".", " "))


SUFFIXES = ("ations", "ation", "ments", "ment", "als", "al", "ions", "ion", "ates", "ate", "ies", "es", "s")


def _stem(w):
    """A crude word stem, applied to BOTH the description and the name/type words, so word forms match:
    withdraw/withdrawal, pay/payment, estimate/estimation, option/options, address/addresses, query/queries."""
    w = ABBR.get(w, w)
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not (suf == "s" and w.endswith("ss")):
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w


def tautology(desc, *names):
    """True if the description adds nothing beyond the name/type words (or is empty); word forms count as the same word."""
    d = {_stem(w) for w in _toks(desc) if w not in FILLER}
    allowed = set()
    for n in names:
        allowed |= {_stem(w) for w in _name_words(n)}
        # adjacent name words written as one word: MoonPayProtocolConfig -> 'moonpay', 'moonpayprotocol' (round 8)
        raw = re.findall(r"[a-z0-9]+", words(re.sub(r"[^A-Za-z0-9_.]+", " ", n)).replace(".", " "))
        for k in (2, 3):
            allowed |= {_stem("".join(raw[j:j + k])) for j in range(len(raw) - k + 1)}
    return not d or d <= allowed


def j_r28_detect(ls):
    out = []
    for i, l in enumerate(ls):
        m = re.match(r"^\s*\* @(param|property)\s*(" + TYPE_EXPR + r")\s*\[?([\w.$]+)(?:=[^\]]*)?\]?\s*(.*)$", l)
        if m:
            desc = re.sub(r"^[-—:]\s*", "", m.group(4)).strip() + " " + cont(ls, i)
            if not desc.strip() or tautology(desc, m.group(3).split(".")[-1], m.group(2)[1:-1]):
                out.append((i, ""))
            continue
        m = re.match(r"^\s*\* @returns?\s*(" + TYPE_EXPR + r")?\s*(.*)$", l)
        if m:
            desc = re.sub(r"^-\s*", "", m.group(2)).strip() + " " + cont(ls, i)
            typ = (m.group(1) or "{}")[1:-1]
            mname = re.match(r"^\s*(?:static\s+)?(?:async\s+)?(?:get\s+)?#?_?([A-Za-z]\w*)\s*\(", declaration(ls))
            short = len({w for w in _toks(desc) if w not in FILLER}) <= 3
            if not desc.strip() or ("{" not in typ and (tautology(desc, typ) or
                                                        (short and mname and tautology(desc, typ, mname.group(1))))):
                out.append((i, ""))      # repeats the type, or (short text) the method name: 'The code hash.' on getCodeHash
            continue
        m = re.match(r"^\s*\* @throws\s*(" + TYPE_EXPR + r")?\s*(.*)$", l)
        if m and not (m.group(2).strip() or cont(ls, i)):
            out.append((i, ""))
    decl = declaration(ls)   # member description that only restates the member name/type ('The chain id.' on this._chainId)
    dm = re.match(r"^\s*(?:this\.|static\s+|get\s+)?#?_?(\w+)\s*(?:=|\(\s*\)\s*\{|;|$)", decl)
    if dm and len(ls) > 2 and ls[0].strip() == "/**" and not re.match(TAG, ls[1]) and "@typedef" not in text(ls):
        j, desc = 1, []
        while j < len(ls) and not re.match(TAG, ls[j]) and not ls[j].strip().endswith("*/") and ls[j].strip() != "*":
            desc.append(ls[j].strip()[1:].strip())
            j += 1
        tm = re.search(r"@type\s*(" + TYPE_EXPR + ")", text(ls))
        if desc and tautology(" ".join(desc), dm.group(1), (tm.group(1)[1:-1] if tm else "")):
            out.append((1, ""))
    return out


HEADS = ("account", "transaction", "result", "info", "proposal", "quote", "receipt", "message", "request", "client",
         "signer", "balance", "fee", "options", "config", "address", "signature", "transfer", "status", "provider")
POSS_HEADS = ("id", "name", "address", "symbol", "index", "hash", "type", "amount", "fee", "url", "key", "status",
              "balance", "decimals", "threshold", "nonce", "result", "receipt", "info", "quote", "options", "config")


def _plain_type(t):
    """A single named type (maybe Promise<T> / T[]) that reads well as words, or None."""
    m = re.match(r"^(?:Promise<)?([A-Z][A-Za-z]+)(?:\[\])?>?$", t)
    if not m or re.match(r"^I[A-Z]", m.group(1)) or m.group(1) in ("Object", "Promise", "Array", "Record", "Map", "Set"):
        return None
    return m.group(1)


def _r28_texts(name, typ, salt_ls):
    """Realistic tautologies people write for a name/type: 'The <name>.', "The proposal's id.", 'The account.'."""
    out = []
    if name:
        w = words(name).split()
        if len(name) >= 3 or name in ABBR:
            out.append("The " + " ".join(w) + ".")
            if name in ABBR:
                out.append(f"The {ABBR[name]}.")
            if len(w) == 2 and w[1] in POSS_HEADS:
                out.append(f"The {w[0]}'s {w[1]}.")
    if typ:
        tw = words(typ).split()
        head = next((x for x in reversed(tw) if x in HEADS), None)
        if head and len(tw) >= 2 and tw[-1] == head and head in POSS_HEADS:
            out.append(f"The {' '.join(tw[-2:-1])}'s {head}.")   # TransactionResult -> "The transaction's result."
        if head:
            out.append(f"The {ABBR.get(head, head)}.")
        if 1 <= len(tw) <= 3:
            out.append("The " + " ".join(ABBR.get(x, x) for x in tw) + ".")
    return list(dict.fromkeys(out))


def j_r28_plant(ls, ctx):
    forms = []
    for i, l in enumerate(ls):
        j = cont_end(ls, i)
        m = re.match(r"^(\s*\* @(?:param|property) (" + TYPE_EXPR + r") \[?([\w$]+)\]?) - (.+)$", l)
        if m and not tautology(m.group(4) + " " + cont(ls, i), m.group(3), m.group(2)[1:-1]):
            forms.append((ls[:i] + [m.group(1)] + ls[j:], i, ""))                     # no description
            typ = _plain_type(m.group(2)[1:-1])
            for t in _r28_texts(m.group(3), typ if typ and re.search(r"(Config|Options)$", typ) else None, ls):
                forms.append((ls[:i] + [f"{m.group(1)} - {t}"] + ls[j:], i, ""))     # name / possessive / type restated
        m = re.match(r"^(\s*\* @returns \{([^{}]+)\})\s+(.+)$", l)
        if m and not tautology(m.group(3) + " " + cont(ls, i), m.group(2)):
            if re.match(r"^(?:Promise<)?void>?$", m.group(2)):
                forms.append((ls[:i] + [m.group(1)] + ls[j:], i, ""))                 # void @returns without text
            else:
                typ = _plain_type(m.group(2))
                if typ:
                    for t in _r28_texts(None, typ, ls):
                        forms.append((ls[:i] + [f"{m.group(1)} {t}"] + ls[j:], i, ""))
                if pick(ls, 3, "r28empty") == 0:
                    forms.append((ls[:i] + [m.group(1)] + ls[j:], i, ""))             # @returns type only
    dm = re.match(r"^\s*this\.#?_?(\w+)\s*=", declaration(ls))
    if dm and ls[0].strip() == "/**" and len(ls) > 3 and not re.match(TAG, ls[1]) and ls[2].strip() in ("*", "") \
            and len(dm.group(1)) >= 4 and not tautology(ls[1].strip()[1:], dm.group(1)):
        forms.append((replace(ls, 1, indent(ls[1]) + "* The " + words(dm.group(1)) + "."), 1, ""))   # member description
    forms = [f for f in forms if f[0] != ls and any(k == f[1] for k, _ in j_r28_detect(f[0]))]
    return choose(ls, forms, "r28")


# ---- R29 no implementation-detail prefixes in type names
PREFIXES = ("Cached", "Internal", "Resolved", "Pending", "Tmp")


def j_r29_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.match(r"^\s*\* @typedef \{Object\} (?:" + "|".join(PREFIXES) + r")[A-Z]", l)]


def _r29_prefix(name, ls):
    if re.search(r"(Config|Options|Params|Settings)$", name):
        return "Resolved"                                   # merged configuration (wdk-cli's ResolvedPricing)
    if re.search(r"(Result|Info|Quote|Rates|Receipt|Balance|Fee|Fees|Price)$", name):
        return choose(ls, ["Cached", "Cached", "Pending"], "r29")
    return choose(ls, ["Internal", "Internal", "Tmp"], "r29")


def j_r29_plant(ls, ctx):
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*\* @typedef \{Object\} )([A-Z]\w+)\s*$", l)
        if m and not m.group(2).startswith(PREFIXES):
            return replace(ls, i, f"{m.group(1)}{_r29_prefix(m.group(2), ls)}{m.group(2)}"), i, ""
    return None


# ---- R30 SDK word-break casing in type, parameter and property names
CASING = {"UserOperation": "Useroperation", "OnChain": "Onchain", "TypedData": "Typeddata",
          "BundlerUrl": "Bundlerurl", "MultiChain": "Multichain"}
PLANT_CASING = CASING   # every SDK term can be mistyped (data-v5 planted only OnChain, MultiChain, UserOperation)
NAME_BAD = (r"@(?:param|property)\s*" + TYPE_EXPR + r"\s*\[?(?:\w+\.)?(?:(?:onchain|multichain|useroperation|typeddata|bundlerurl)"
            r"|\w*[a-z0-9](?:Onchain|Multichain|Useroperation|Typeddata|Bundlerurl))")


def _type_names(l):
    """Capitalised identifiers inside {...} or a @typedef name."""
    names = [m for b in re.finditer(r"\{([^}]*)\}", l) for m in re.finditer(r"\b[A-Z]\w*", b.group(1))]
    t = re.match(r"^\s*\* @typedef \{[^}]*\} ([A-Z]\w*)", l)
    return [x.group(0) for x in names] + ([t.group(1)] if t else [])


def j_r30_detect(ls):
    out = [(i, "") for i, l in enumerate(ls) if re.match(TAG, l) and any(bad in n for n in _type_names(l) for bad in CASING.values())]
    seen = {i for i, _ in out}
    return out + [(i, "") for i, l in enumerate(ls) if i not in seen and re.search(NAME_BAD, l)]


def j_r30_plant(ls, ctx):
    hosts = []
    for l in ls:
        if not re.match(TAG, l):
            continue
        for n in _type_names(l):
            hosts += [(n, n.replace(g, b, 1)) for g, b in PLANT_CASING.items() if g in n]
        m = re.match(r"^\s*\* @(?:param|property)\s*" + TYPE_EXPR + r"\s*\[?(?:\w+\.)?(\w+)", l)
        if m:
            for g, b in PLANT_CASING.items():
                low = g[0].lower() + g[1:]
                if m.group(1).startswith(low):
                    hosts.append((m.group(1), b.lower() + m.group(1)[len(low):]))
                elif g in m.group(1):
                    hosts.append((m.group(1), m.group(1).replace(g, b, 1)))
    hosts = list(dict.fromkeys(hosts))
    if not hosts:
        return None
    name, wrong = choose(ls, hosts, "r30")                  # which term varies per chunk
    new = [re.sub(rf"\b{name}\b", wrong, l) for l in ls]    # misspelled consistently, like WDK's own OnchainIdentifier
    found = sorted(i for i, _ in j_r30_detect(new))
    if not found:
        return None
    return new, found[0], ls[found[0]]


# ---- R32 descriptions state what the component is (trained sub-form: error classes described by when they're thrown)
ERROR_CLASS = r"^(?:export\s+)?(?:default\s+)?class \w*Error\b"


def j_r32_detect(ls):
    if len(ls) > 1 and re.match(ERROR_CLASS, declaration(ls)) and re.match(r"^\s*\* (?:Thrown|Raised) (?:when|if)\b", ls[1]):
        return [(1, "")]
    return []


def j_r32_plant(ls, ctx):
    """'An X that Y.' (what it is) -> 'Thrown when an X Y.' (when it is thrown), the most common WDK habit."""
    if len(ls) < 3 or not re.match(ERROR_CLASS, declaration(ls)) or ls[0].strip() != "/**":
        return None
    m = re.match(r"^(\s*\* )(A|An|The) ([^,;:]{3,60}?) (?:that|which) (.+)$", ls[1])
    if not m or re.match(r"^(base|root|common|super)", m.group(3)) \
            or re.match(r"^(?:the|a|an|its|it|this|these|those|no|every|some|his|her|their|our|your|we|you|they|one|"
                        r"another|any|each|all|both|either|neither|[A-Z]\w*)\b", m.group(4)):
        return None                                         # an object relative ('… that the paymaster refused') doesn't turn
    if ls[2].strip() not in ("*", "*/"):
        return None                                         # one-sentence descriptions only
    verb = choose(ls, ["Thrown when", "Thrown when", "Thrown if", "Raised when"], "r32")
    return replace(ls, 1, f"{m.group(1)}{verb} {m.group(2).lower()} {m.group(3)} {m.group(4)}"), 1, ""


# ---- R34 brackets for omittable params; {T | undefined} when a required param follows
def top_params(ls):
    """[(line, name, optional_bracket, type)] for top-level @param tags (no dotted names)."""
    out = []
    for i, l in enumerate(ls):
        m = re.match(r"^\s*\* @param\s*(" + TYPE_EXPR + r")\s*(\[)?([\w$]+)(?![.\w])", l)
        if m:
            out.append((i, m.group(3), bool(m.group(2)), m.group(1)[1:-1]))
    return out


def j_r34_detect(ls):
    ps, out = top_params(ls), []
    for k, (i, name, opt, typ) in enumerate(ps):
        later_required = any(not o and not re.search(r"\|\s*undefined\b", t) for _, _, o, t in ps[k + 1:])
        trailing = all(o or re.search(r"\|\s*undefined\b", t) for _, _, o, t in ps[k + 1:])
        if not opt and re.search(r"(?:^|\|)\s*undefined\s*$", typ) and trailing:
            out.append((i, ""))      # trailing possibly-undefined param written as T | undefined -> use [param]
        elif opt and later_required:
            out.append((i, ""))      # [param] followed by a required param -> can't be omitted, use T | undefined
    sig = _params(declaration(ls)) if _is_method(declaration(ls)) else None
    if sig:                          # a parameter with a default value (`index = 0`) is omittable -> [index]
        defaults = {re.split(r"\s*=", p)[0].strip() for p in sig if "=" in p and not p.startswith(("{", "["))}
        names = [re.split(r"\s*=", p)[0].strip() for p in sig]
        for k, (i, name, opt, typ) in enumerate(ps):
            later = names[names.index(name) + 1:] if name in names else None
            if not opt and name in defaults and later is not None and all(n in defaults for n in later) \
                    and (i, "") not in out:
                out.append((i, ""))
    return sorted(out)


def j_r34_plant(ls, ctx):
    ps = top_params(ls)
    if not ps or "@overload" in text(ls):
        return None
    forms = []
    i, name, opt, typ = ps[-1]
    dotted = any(re.match(r"^\s*\* @param\s*" + TYPE_EXPR + r"\s*\[?" + re.escape(name) + r"\.", l) for l in ls)
    if opt and "{" not in typ and "=" not in ls[i] and "undefined" not in typ and not dotted:
        m = re.match(r"^(\s*\* @param \{)([^{}]*)(\} )\[(\w+)\](.*)$", ls[i])
        if m:                                               # trailing [param] -> {T | undefined} param
            forms.append((replace(ls, i, f"{m.group(1)}{m.group(2)} | undefined{m.group(3)}{m.group(4)}{m.group(5)}"), i, ""))
    for k, (i, name, opt, typ) in enumerate(ps[:-1]):
        if not opt and re.search(r"\|\s*undefined\s*$", typ) and any(not o for _, _, o, _ in ps[k + 1:]):
            m = re.match(r"^(\s*\* @param \{)([^{}]*?)\s*\|\s*undefined(\} )(\w+)(.*)$", ls[i])
            if m:                                           # {T | undefined} x before a required param -> [x]
                forms.append((replace(ls, i, f"{m.group(1)}{m.group(2)}{m.group(3)}[{m.group(4)}]{m.group(5)}"), i, ""))
    forms = [f for f in forms if any(k == f[1] for k, _ in j_r34_detect(f[0]))]
    return choose(ls, forms, "r34")


# ================================================================== errors (skills/wdk-review-errors.SKILL.md), kind "jsdoc"
# Only E6 is decidable from one chunk: a chunk is a JSDoc block plus its declaration line, so the `throw` sites E7/E8
# judge (method bodies) and the enclosing class's @interface/@abstract tag (E7) are never in it (status later).
# ---- E6 never declare NotImplementedError or AssertionError in @throws
SPECIAL_ERRORS = r"(?:NotImplementedError|AssertionError)"
E6_TAG = r"^\s*\* @throws\s*(?:\{[^{}]*\b" + SPECIAL_ERRORS + r"\b[^{}]*\}|" + SPECIAL_ERRORS + r"\b)"
E6_NIE_TEXTS = ("If the method is not implemented.", "If the sub-class does not override this method.",
                "If the method is not implemented by the sub-class.", "If a sub-class doesn't implement it.",
                "Always, since sub-classes must override this method.", "If the wallet does not implement this method.",
                "If the implementation doesn't provide this method.", "If called on the base class.")
E6_AE_TEXTS = ("If the account's address is not set.", "If an internal invariant is violated.",
               "If the internal state is inconsistent.", "If the provider reports an unexpected chain id.",
               "If the cached nonce is out of sync with the node.", "If the derived address doesn't match the expected one.",
               "If the signer's key pair is missing.", "If the computed fee is negative.",
               "If the decoded payload has an unexpected length.", "If the account was built without an address.")
GETTER_DECL = r"^\s+(?:static\s+)?get\s+#?\w+\s*\("


def j_e6_detect(ls):
    return [(i, "") for i, l in enumerate(ls) if re.match(E6_TAG, l)]


def _e6_insert_at(ls):
    """Where a new @throws line goes: after the last @throws, else after @returns, else after the last @param."""
    end = block_end(ls)
    for name in ("throws", "returns", "param"):
        idx = [i for i, l in enumerate(ls[:end]) if re.match(TAGP + name + r"\b", l)]
        if idx:
            return cont_end(ls, idx[-1])
    return None


def j_e6_plant(ls, ctx):
    if not ls or ls[0].strip() != "/**" or re.search(r"@(?:typedef|callback|inheritdoc|private)\b", text(ls)):
        return None
    end = block_end(ls)
    if end is None:
        return None
    decl = declaration(ls)
    member = _is_method(decl) and not decl.strip().startswith("constructor") or bool(re.match(GETTER_DECL, decl))
    func = bool(re.match(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\b", decl))
    if not (member or func):
        return None
    pre = indent(ls[0]) + " * "
    forms = []
    at = _e6_insert_at(ls)
    if at is not None:
        if member:                                          # the placeholder error declared on an interface/abstract method
            forms.append((ls[:at] + [pre + "@throws {NotImplementedError} " + choose(ls, E6_NIE_TEXTS, "e6n")] + ls[at:], at, ""))
        if not re.match(GETTER_DECL, decl):                 # an internal check declared as if it were part of the contract
            forms.append((ls[:at] + [pre + "@throws {AssertionError} " + choose(ls, E6_AE_TEXTS, "e6a")] + ls[at:], at, ""))
    hosts = [i for i, l in enumerate(ls) if re.match(r"^\s*\* @throws \{(?!" + REASON_ERRORS + r"\})\w+\} \S", l)
             and not re.search(SPECIAL_ERRORS, l)]
    if hosts:                                               # an existing condition declared with AssertionError instead
        i = choose(ls, hosts, "e6r")
        forms.append((replace(ls, i, re.sub(r"@throws \{\w+\}", "@throws {AssertionError}", ls[i], count=1)), i, ""))
    forms = [f for f in forms if any(k == f[1] for k, _ in j_e6_detect(f[0]))]
    return choose(ls, forms, "e6form")


JSDOC = {"R1": (j_r1_detect, j_r1_plant), "R2": (j_r2_detect, j_r2_plant), "R3": (j_r3_detect, j_r3_plant),
         "R4": (j_r4_detect, j_r4_plant), "R5": (j_r5_detect, j_r5_plant), "R6": (j_r6_detect, j_r6_plant),
         "R7": (j_r7_detect, j_r7_plant), "R9": (j_r9_detect, j_r9_plant), "R11": (j_r11_detect, j_r11_plant),
         "R12": (j_r12_detect, j_r12_plant), "R13": (j_r13_detect, j_r13_plant), "R17": (j_r17_detect, j_r17_plant),
         "R18": (j_r18_detect, j_r18_plant), "R21": (j_r21_detect, j_r21_plant), "R22": (j_r22_detect, j_r22_plant),
         "R25": (j_r25_detect, j_r25_plant), "R26": (j_r26_detect, j_r26_plant), "R28": (j_r28_detect, j_r28_plant),
         "R29": (j_r29_detect, j_r29_plant), "R30": (j_r30_detect, j_r30_plant), "R32": (j_r32_detect, j_r32_plant),
         "R34": (j_r34_detect, j_r34_plant), "E6": (j_e6_detect, j_e6_plant)}


def j_detect(rule, ls):
    """One jsdoc rule's findings on a chunk, one-line blocks included (findings on them map to line 0)."""
    ex, n = expand(ls)
    return sorted({(0 if i < n else i - n + 1 if n else i, s if not n or i >= n else "") for i, s in JSDOC[rule][0](ex)})


def jsdoc_undecidable(ls):
    """The right label needs information outside the chunk, or the owner left the case out (verify/DECISIONS.md)."""
    t = text(ls)
    if re.search(r"@inheritdoc\b", t):
        return "R1/R8: @inheritdoc"
    if re.search(r"@typedef \{\{", t):
        return "R25: inline literal is the @typedef body"
    if r17_borderline(ls):
        return "R17: borderline merged @throws"
    if re.search(r"\bthrow new " + SPECIAL_ERRORS + r"\b", t):
        return "E7/E8: a throw site needs the enclosing class (E7) or the invariant (E8)"
    return None


# ================================================================== unit tests
# ---- R1 concrete values only
R1_WEAK = (r"\.toBeDefined\(\)|expect\(typeof |\.toBeGreaterThan|\.toBeLessThan|\.not\.toBe\(null\)|"
           r"\.not\.toBeNull\(\)|\.toBeTruthy\(\)|\.toBeFalsy\(\)|(?<!\.not)\.toHaveProperty\([^,()]+\)\s*$|"
           r"expect\.stringMatching|\.toMatch\(|expect\([^()]*[<>]=?[^()]*\)\.toBe\((?:true|false)\)")


def _thrown_error_instanceof(l):
    m = re.search(r"\.toBeInstanceOf\(([\w.]+)\)", l)
    if not m:
        return True
    return bool(".rejects." in l or re.search(r"Error$", m.group(1)) or re.search(r"expect\((?:err|error|e|thrown|caught)\)", l))


def t_r1_detect(ls):
    out = [(i, "") for i, l in enumerate(ls) if re.search(R1_WEAK, l)]
    seen = {i for i, _ in out}
    out += [(i, "") for i, l in enumerate(ls)        # toBeInstanceOf is only exempt on a thrown error (NEW R1 exception)
            if i not in seen and re.search(r"(?<!\.not)\.toBeInstanceOf\(", l) and not _thrown_error_instanceof(l)]
    return sorted(out)


def t_r1_plant(ls, ctx):
    hosts = []
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*(?:await )?)expect\(([^()]+(?:\([^()]*\))?)\)(\.resolves)?\.toBe\((.+)\)\s*$", l)
        if not m:
            continue
        ind, subj, res, val = m.groups()
        if subj.startswith("typeof ") or re.match(r"^-?0n?$", val) or val in ("true", "false", "null", "undefined"):
            continue
        e = f"{ind}expect({subj}){res or ''}"
        if res:
            forms = [f"{e}.toBeDefined()", f"{e}.not.toBeNull()"]
        elif re.match(r"^-?\d[\d_]*n?$", val):
            big = val.endswith("n")
            forms = [f"{e}.toBeGreaterThan(0{'n' if big else ''})", f"{ind}expect(typeof {subj}).toBe('{'bigint' if big else 'number'}')"]
        elif val.startswith(("'", '"', "`")):
            forms = [f"{ind}expect(typeof {subj}).toBe('string')", f"{e}.toBeDefined()"]
            if re.match(r"^['\"]0x[0-9a-fA-F]+['\"]$", val) and "message" not in subj:
                forms.append(f"{e}.toMatch(/^0x[0-9a-f]+$/)")
            elif re.match(r"^['\"][0-9a-f]{16,}['\"]$", val) and "message" not in subj:
                forms.append(f"{e}.toMatch(/^[0-9a-f]+$/)")
        else:
            forms = [f"{e}.toBeDefined()", f"{e}.not.toBeNull()", f"{e}.toBeTruthy()"]
        p = re.match(r"^(\w+)\.(hash|fee|id|address|signature|txid)$", subj)
        if p:                                               # expect(result).toHaveProperty('hash'), a common human form
            forms.append(f"{ind}expect({p.group(1)}).toHaveProperty('{p.group(2)}')")
        hosts += [(i, f) for f in forms]
    if not hosts:
        return None
    i, f = choose(ls, hosts, "t1")                          # any assertion, any form
    return replace(ls, i, f), i, ""


# ---- R2 mock calls with exact arguments
def _bare_called(ls):
    return [(i, m) for i, l in enumerate(ls)
            if (m := re.search(r"expect\(([\w.]+)\)\.toHaveBeenCalled\(\)", l)) and ".not." not in l]


def _with_args(t, mock):
    return re.search(rf"expect\({re.escape(mock)}\)\.toHaveBeen(?:Nth|Last)?CalledWith\((?!\))", t)


def t_r2_detect(ls):
    t = text(ls)   # a bare call next to an exact-argument check of the same mock is redundant (R3), not R2
    return [(i, "") for i, m in _bare_called(ls) if not _with_args(t, m.group(1))]


def t_r2_plant(ls, ctx):
    t = text(ls)
    hosts = []
    for i, l in enumerate(ls):
        m = re.match(r"^(\s*expect\(([\w.]+)\))\.toHaveBeenCalledWith\(.+\)\s*$", l)   # the original shows the args
        if m and not re.search(rf"expect\({re.escape(m.group(2))}\)\.toHaveBeen(?:CalledTimes|NthCalledWith|LastCalledWith)\(", t) \
                and len(re.findall(rf"expect\({re.escape(m.group(2))}\)\.toHaveBeenCalledWith\(", t)) == 1:
            hosts.append((replace(ls, i, f"{m.group(1)}.toHaveBeenCalled()"), i, ""))
    return choose(ls, hosts, "t2")


# ---- R4 only the public API (no _members, private or protected)
def t_r4_detect(ls):
    return [(i, "") for i, l in enumerate(ls)
            if re.search(r"\b(?!this\b)[a-z]\w*\._[a-z]\w*", code_only(l)) or re.search(r"jest\.spyOn\([\w.]+,\s*['\"]_\w+", l)]


def t_r4_plant(ls, ctx):
    return None  # only real violations (renaming a public call into a private one was unrealistic)


# ---- R5 the error's class, its reason (when the class takes one) and its message
# Classes from @tetherto/wdk-wallet (src/errors.js, src/protocols/errors.js) and wdk-core that set `this.reason`.
REASON_CLASSES = {"ProviderError", "TransactionError", "TransferError", "SwapError", "BridgeError", "SupplyError",
                  "WithdrawError", "BorrowError", "RepayError", "BuyError", "SellError", "SwidgeError", "SdaError",
                  "PolicyViolationError"}
# WDK base classes without a reason, plus JS built-ins.
NO_REASON_CLASSES = {"WdkError", "NotImplementedError", "AssertionError", "UnsupportedOperationError", "ValueError",
                     "NoSuchElementError", "InvalidSignerError", "InvalidTokenError", "ProviderRequiredError",
                     "MaximumFeeExceededError", "TimeoutError", "DisposalError", "AccountNotOwnerError",
                     "ThresholdNotMetError", "AccountRequiredError", "ReadOnlyAccountRequiredError",
                     "PolicyConfigurationError", "Error", "TypeError", "RangeError", "SyntaxError"}


def _nocomment(l):
    """The line without a trailing // comment (strings kept)."""
    q, i = None, 0
    while i < len(l):
        c = l[i]
        if q:
            if c == "\\":
                i += 1
            elif c == q:
                q = None
        elif c in "'\"`":
            q = c
        elif l.startswith("//", i):
            return l[:i].rstrip()
        i += 1
    return l


def _statements(ls):
    """[(line_indexes, joined_text)]: each statement that starts with an `expect(` line, joined over its continuation
    lines (open brackets, or a next line starting with `.`)."""
    out, i = [], 0
    while i < len(ls):
        if "expect(" not in code_only(ls[i]):
            i += 1
            continue
        idx, buf, depth = [], [], 0
        while i < len(ls):
            s = code_only(ls[i])
            idx.append(i)
            buf.append(_nocomment(ls[i]).strip())
            depth += s.count("(") + s.count("{") + s.count("[") - s.count(")") - s.count("}") - s.count("]")
            nxt = ls[i + 1].strip() if i + 1 < len(ls) else ""
            i += 1
            if depth <= 0 and not nxt.startswith("."):
                break
        out.append((idx, " ".join(buf)))
    return out


def _close(t, k):
    d, i = 0, k
    while i < len(t):
        c = t[i]
        if c in "'\"`":
            q, i = c, i + 1
            while i < len(t) and t[i] != q:
                i += 2 if t[i] == "\\" else 1
        elif c in "([{":
            d += 1
        elif c in ")]}":
            d -= 1
            if d == 0:
                return i
        i += 1
    return len(t) - 1


def _parse(stmt):
    m = re.search(r"\bexpect\(", stmt)
    if not m:
        return None
    k = m.end() - 1
    e = _close(stmt, k)
    mm = re.match(r"\s*((?:\.\s*(?:not|rejects|resolves)\s*)*)\.\s*(\w+)\(", stmt[e + 1:])
    if not mm:
        return None
    a0 = e + 1 + mm.end() - 1
    return re.sub(r"\s", "", stmt[k + 1:e]), re.sub(r"\s", "", mm.group(1)), mm.group(2), stmt[a0 + 1:_close(stmt, a0)].strip()


def _local_string(ls, name):
    """`const name = '...'` inside the chunk -> True (a message), None if not defined in the chunk."""
    for l in ls:
        m = re.search(rf"\b(?:const|let)\s+{name}\s*=\s*(.)", l)
        if m:
            return m.group(1) in "'\"`"
    return None


def _assertions(ls):
    """{subject: [(line, facts)]}, facts ⊆ {class:X, written:X (toThrow(new X(..))), message, reason, name, unknown,
    identity, bare, reason_unchecked}. A regex message (toThrow(/re/)) is not a message (decision Q3)."""
    cases = {}
    caught = bool(re.search(r"catch\s*\(", text(ls)))
    for idx, st in _statements(ls):
        p = _parse(st)
        if not p:
            continue
        subj, chain, matcher, arg = p
        if ".not" in chain:
            continue
        line = next((i for i in idx if re.search(rf"\.{matcher}\(", ls[i])), idx[0])
        f, key = set(), subj
        if matcher in ("toThrow", "toThrowError"):
            if arg == "":
                f.add("bare")
            elif re.match(r"^['\"`]", arg):
                f.add("message")
            elif arg.startswith("/"):
                f.add("regex")
            elif m := re.match(r"^new ([A-Z]\w*)\((.*)\)$", arg, re.S):
                f |= {"written:" + m.group(1), "message"}      # Q1: the class is checked by Jest 30 only -> left out
                if re.search(r"\breason\s*:", m.group(2)):
                    f.add("reason_unchecked")                   # Jest never compares `reason` in error equality (Q2)
            elif arg.startswith("expect.objectContaining("):
                if m := re.search(r"\bconstructor\s*:\s*([A-Z]\w*)", arg):
                    f.add("class:" + m.group(1))
                if re.search(r"\bmessage\s*:\s*['\"`]", arg):
                    f.add("message")
                if re.search(r"\breason\s*:", arg):
                    f.add("reason")
                if re.search(r"\bname\s*:", arg):
                    f.add("name")
            elif re.match(r"^[A-Z]\w*$", arg) and not re.match(r"^[A-Z][A-Z0-9_]+$", arg):
                f.add("class:" + arg)
            elif re.match(r"^[a-z]\w*$", arg):
                f.add("message" if _local_string(ls, arg) else "unknown")
            else:
                f.add("unknown")                               # SCREAMING_CONSTANT: message or a whole matcher
        elif "rejects" in chain and matcher == "toBeInstanceOf":
            f.add("class:" + arg)
        elif "rejects" in chain and matcher == "toBe":
            f.add("identity")                                  # the very error object: class, reason and message (Q6)
        elif "rejects" in chain and matcher in ("toMatchObject", "toHaveProperty"):
            if re.search(r"\bmessage\s*:\s*['\"`]", arg) or re.match(r"^['\"]message['\"]\s*,\s*['\"`]", arg):
                f.add("message")
            for k in ("reason", "name"):
                if re.search(rf"\b{k}\s*:", arg) or re.match(rf"^['\"]{k}['\"]\s*,", arg):
                    f.add(k)
        elif "rejects" in chain and matcher == "toStrictEqual" and (m := re.match(r"^new ([A-Z]\w*)\((.*)\)$", arg, re.S)):
            f |= {"class:" + m.group(1), "message"}
            if re.search(r"\breason\s*:", m.group(2)):
                f.add("reason_unchecked")
        elif "rejects" in chain and matcher == "toEqual":
            f.add("message")                                   # Error equality compares the message only
        elif caught and re.match(r"^(?:err|error|e|thrown|caught)(?:\.\w+)?$", subj):
            key = "<caught>"
            prop = subj.partition(".")[2]
            if matcher == "toBeInstanceOf":
                f.add("class:" + arg)
            elif prop in ("reason", "name"):
                f.add(prop)
            elif prop == "message":
                f.add("message" if matcher in ("toBe", "toEqual", "toStrictEqual") and not arg.startswith("/") else "regex")
            elif matcher == "toMatchObject":
                f |= {k for k in ("reason", "name") if re.search(rf"\b{k}\s*:", arg)}
                if re.search(r"\bmessage\s*:\s*['\"`]", arg):
                    f.add("message")
            elif matcher == "toBe" and not prop:
                f.add("identity")
        else:
            continue
        cases.setdefault(key, []).append((line, f))
    return cases


def _takes_reason(ls, c):
    """True / False, or None when the class is module-local (whether it takes a reason lives in another file)."""
    if c in REASON_CLASSES or re.search(rf"\b{c}Reason\.", text(ls)):
        return True
    return False if c in NO_REASON_CLASSES else None


def _verdict(ls, items):
    """'ok' | 'violation' | 'undecidable'"""
    f = set().union(*(x for _, x in items))
    if "identity" in f:
        return "ok"
    if "unknown" in f:
        return "undecidable"
    if "message" not in f:
        return "violation"                                     # bare, regex only, class only, reason only
    classes = {x[6:] for x in f if x.startswith("class:")}
    written = {x[8:] for x in f if x.startswith("written:")}
    takes = {_takes_reason(ls, c) for c in classes | written}
    if "reason" not in f and True in takes:
        return "violation"                                     # a reason class without its reason (Q2 included)
    if not classes:
        return "undecidable" if written or "name" in f else "violation"   # Q1 / Q4 left out; message only is a violation
    if "reason" in f:
        return "ok"
    return "undecidable" if None in takes else "ok"            # module-local class: can't tell whether it takes a reason


def t_r5_detect(ls):
    out = []
    for subj, items in _assertions(ls).items():
        if _verdict(ls, items) == "violation":
            out.append((items[0][0], ""))
    return sorted(set(out))


def r5_undecidable(ls):
    return any(_verdict(ls, items) == "undecidable" for items in _assertions(ls).values())


def t_r5_plant(ls, ctx):
    """From a compliant case, make one of the forms people write: message only (drop the class), class only (drop the
    message), the reason left out, bare toThrow(), or toStrictEqual(new X('m')) turned into toThrow('m')."""
    stmts = _statements(ls)
    forms = []   # (new_lines, the case's lines, dropped line indexes)

    def without(drop):
        return [l for k, l in enumerate(ls) if k not in drop]
    for subj, items in _assertions(ls).items():
        if _verdict(ls, items) != "ok":
            continue
        lines = [i for i, _ in items]
        facts = dict(items)
        spans = [idx for idx, _ in stmts if any(i in idx for i in lines)]
        is_cls = lambda f: any(x.startswith("class:") for x in f)
        cls = [s for s in spans if any(is_cls(facts.get(i, ())) for i in s) and not any("message" in facts.get(i, ()) for i in s)]
        msg = [s for s in spans if any("message" in facts.get(i, ()) for i in s) and not any(is_cls(facts.get(i, ())) for i in s)]
        if len(spans) >= 2:
            forms += [(without(s), lines, s) for s in cls] * 2          # message only: the commonest human form
            forms += [(without(s), lines, s) for s in msg]              # class only
            rsn = [s for s in spans if all(facts.get(i, {"reason"}) <= {"reason"} for i in s) and any(i in facts for i in s)]
            forms += [(without(s), lines, s) for s in rsn]              # a reason class whose reason check was dropped
            for c_ in cls[:1]:                                          # both reduced to one bare toThrow()
                for m_ in msg[:1]:
                    k = m_[-1]
                    m = re.search(r"\.toThrow\((?:['\"`][^'\"`]*['\"`])\)\s*$", ls[k])
                    if m:
                        forms.append(([x if q != k else x[:m.start()] + ".toThrow()" for q, x in enumerate(ls) if q not in c_],
                                      lines, c_))
        for s in spans:
            r = [k for k in s if re.match(r"^\s*reason:\s*[\w.]+,?\s*$", ls[k])]
            if r and len(s) > 3:                                        # reason key left out of toMatchObject({ reason, message })
                forms.append((without(r[:1]), lines, r[:1]))
            k = s[-1]                                                   # the matcher sits on the statement's last line
            m = re.search(r"\.rejects\.toStrictEqual\(new [A-Z]\w*\((['\"`][^'\"`]*['\"`])\)\)\s*$", ls[k])
            if m:                                                       # toStrictEqual(new X('m')) -> toThrow('m')
                forms.append((replace(ls, k, ls[k][:m.start()] + f".rejects.toThrow({m.group(1)})"), lines, []))
            m = re.search(r"\.toThrow\((?:['\"`][^'\"`]*['\"`]|[A-Z]\w*)\)\s*$", ls[k])
            if m and len(spans) == 1 and pick(ls, 3, "t5bare") == 0:   # the whole case reduced to a bare toThrow()
                forms.append((replace(ls, k, ls[k][:m.start()] + ".toThrow()"), lines, []))
    ok = []
    for new, lines, drop in forms:
        kept = {k - sum(d < k for d in drop) for k in lines if k not in drop}
        found = [i for i, _ in t_r5_detect(new) if i in kept]
        if found and not r5_undecidable(new) and new != ls:
            ok.append((new, found[0], ""))
    return choose(ls, ok, "t5")


# ---- R7 toBe for primitives
def t_r7_detect(ls):
    return [(i, l.replace(".toEqual(", ".toBe(")) for i, l in enumerate(ls)
            if re.search(rf"\.toEqual\({PRIMITIVE}\)\s*(?://.*)?$", l)
            or re.search(r"\.toEqual\([A-Z][A-Z0-9_]*\s*[-+*/]\s*[A-Z0-9_]+n?\)\s*$", l)]


def t_r7_plant(ls, ctx):
    cands = [(i, m) for i, l in enumerate(ls)
             if (m := re.match(rf"^(\s*(?:await )?expect\(.*\)(?:\.resolves)?)\.toBe\(({PRIMITIVE})\)(\s*(?://.*)?)$", l))]
    if not cands:
        return None
    i, m = choose(ls, cands, "t7")                          # any assertion, not always the first one
    return replace(ls, i, f"{m.group(1)}.toEqual({m.group(2)}){m.group(3)}"), i, ls[i]


TESTS = {"R1": (t_r1_detect, t_r1_plant), "R2": (t_r2_detect, t_r2_plant), "R4": (t_r4_detect, t_r4_plant),
         "R5": (t_r5_detect, t_r5_plant), "R7": (t_r7_detect, t_r7_plant)}


def tests_undecidable(ls):
    """The right label needs information outside the chunk: leave the test out (see rule.yaml decisions)."""
    t = text(ls)
    if re.search(r"\.toEqual\([A-Z][A-Z0-9_]*\)\s*$", t, re.M):            # R7: constant may be an object
        return "R7: toEqual(CONSTANT)"
    for mock in re.findall(r"expect\(([\w.]+)\)\.toHaveBeenCalledTimes\(", t):  # R2: count only, args unknown
        if not re.search(rf"expect\({re.escape(mock)}\)\.toHaveBeenCalledWith\(", t):
            return "R2: toHaveBeenCalledTimes only"
    if t_r2_detect(ls):
        return "R2: bare toHaveBeenCalled, arity unknown"
    if r5_undecidable(ls):
        return "R5: error constant, module-local class, toThrow(new X()) or name only"
    return None


# ================================================================== .d.ts (skills/wdk-review-dts.SKILL.md), kind "dts"
# A dts chunk is one top-level `class` / `interface` declaration of a `types/**/*.d.ts` file with the JSDoc block right
# above it. WDK .d.ts files keep the JSDoc of the JS source (tsc copies it; TD1 keeps it in step by hand), so the
# block's own @interface / @abstract tag says what the JS class is. A block without either tag is a concrete class,
# except an `I`-named class: its .d.ts block may have lost the tag, and only the JS source can tell (left out).
DTS_DECL = r"^(export\s+)?(default\s+)?(declare\s+)?(abstract\s+)?(class|interface)\s+(\w+)"


def dts_tags(ls):
    """The tags of the declaration's JSDoc block (one-line blocks included): {'interface', 'abstract', ...}."""
    tags = set()
    for l in ls[:-1]:
        body = re.sub(r"^\s*/\*\*|\*/\s*$", "", l).strip()
        body = re.sub(r"^\*\s?", "", body).strip()
        if body.startswith("@"):
            tags |= set(re.findall(r"(?:^|\s)@(\w+)", body))
    return tags


def _dts_decl(ls):
    m = re.match(DTS_DECL, ls[-1]) if ls else None
    return m


def d_td7_detect(ls):
    m = _dts_decl(ls)
    if not m or "interface" not in dts_tags(ls) or m.group(5) != "class":
        return []
    l = ls[-1]
    fix = "" if re.search(r"\bimplements\b", l) else re.sub(r"\b(?:declare\s+)?(?:abstract\s+)?class\b", "interface", l, count=1)
    return [(len(ls) - 1, fix)]


def d_td7_plant(ls, ctx):
    m = _dts_decl(ls)
    if not m or "interface" not in dts_tags(ls) or m.group(5) != "interface" or m.group(3):
        return None
    l, i = ls[-1], len(ls) - 1
    forms = []
    ext = re.search(r"\bextends\s+(.+?)\s*\{\s*$", l)
    parts = [p.strip() for p in re.split(r",(?![^<]*>)", ext.group(1))] if ext else []
    head = l[:ext.start()].rstrip() if ext else re.sub(r"\s*\{\s*$", "", l)
    if len(parts) <= 1:                                     # what tsc emits for a JS `@interface` class
        forms.append(re.sub(r"\binterface\b", "class", l, count=1))
        if not m.group(2):
            forms.append(re.sub(r"\binterface\b", "abstract class", l, count=1))
    else:                                                   # a class can extend one parent only
        h = re.sub(r"\binterface\b", "class", head, count=1)
        forms.append(f"{h} extends {parts[0]} implements {', '.join(parts[1:])} {{")
        forms.append(f"{h} implements {', '.join(parts)} {{")
    forms = [(replace(ls, i, f), i, l) for f in forms if f != l]
    forms = [f for f in forms if any(k == f[1] for k, _ in d_td7_detect(f[0]))]
    return choose(ls, forms, "td7")


def d_td8_detect(ls):
    m = _dts_decl(ls)
    tags = dts_tags(ls)
    if not m or "abstract" not in tags or "interface" in tags or (m.group(5) == "class" and m.group(4)):
        return []
    l = ls[-1]
    fix = re.sub(r"\bclass\b", "abstract class", l, count=1) if m.group(5) == "class" else ""
    return [(len(ls) - 1, fix)]


def d_td8_plant(ls, ctx):
    m = _dts_decl(ls)
    tags = dts_tags(ls)
    if not m or "abstract" not in tags or "interface" in tags or m.group(5) != "class" or not m.group(4):
        return None
    l, i = ls[-1], len(ls) - 1
    new = re.sub(r"\babstract\s+class\b", "class", l, count=1)
    r = (replace(ls, i, new), i, l)
    return r if any(k == i for k, _ in d_td8_detect(r[0])) else None


DTS = {"TD7": (d_td7_detect, d_td7_plant), "TD8": (d_td8_detect, d_td8_plant)}


def dts_undecidable(ls):
    """The right label needs the JS source: leave the chunk out."""
    m = _dts_decl(ls)
    if not m or len(ls) < 2 or not ls[-2].strip().endswith("*/"):
        return "TD7/TD8: no declaration with a JSDoc block"
    tags = dts_tags(ls)
    if "interface" in tags and "abstract" in tags:
        return "TD7/TD8: both @interface and @abstract"
    if not tags & {"interface", "abstract"} and m.group(5) == "class" and re.match(r"^I[A-Z]", m.group(6)):
        return "TD7: I-named class without @interface in its .d.ts block (the JS source decides)"
    return None


ENGINE = {"jsdoc": JSDOC, "tests": TESTS, "dts": DTS}


def rule_num(rule):
    """Sort key of a rule id: R12 -> 12, E6 -> 6, TD7 -> 7."""
    return int(re.sub(r"\D", "", rule))


def detect(kind, ls):
    """All violations in a chunk: [(rule, index, suggestion)], sorted, one per (rule, line)."""
    seen, out = set(), []
    for rule, (det, _) in ENGINE[kind].items():
        for i, s in (j_detect(rule, ls) if kind == "jsdoc" else det(ls)):
            if (rule, i) not in seen:
                seen.add((rule, i))
                out.append((rule, i, s))
    return sorted(out, key=lambda f: (f[1], rule_num(f[0])))


def undecidable(kind, ls):
    return tests_undecidable(ls) if kind == "tests" else dts_undecidable(ls) if kind == "dts" else jsdoc_undecidable(ls)


# ================================================================== context packs (round 10): test JUDGEMENT rules
# The judgement rules of wdk-review-tests need more than one `test(...)`: R3 (one unit / no redundancy), R6 (all returned
# fields), R8 (hooks hold only shared setup) and R11 (optional params and @throws covered) are judged on a
# "testsuite" pack: one method-level `describe` (the innermost describe that holds tests), the opening lines, hooks and
# one-line declarations of its ancestor describes, and, as unnumbered context, the JSDoc of the method under test (found
# through the nearest ancestor describe named after a class of the repo) plus the typedef of its return type.
# R10 (new public methods have tests) is judged on a "testcov" pack: the public method declarations of one source class
# (numbered, from the source file) and the describe titles of its test file as context.
# Packs are cut from whole files, so a plant edits the FILE and the pack is cut again (line numbers stay true).
# R9 (only mock external dependencies) is not trained: see training/TESTRULES_V11.md.
PACK_MAX_CHARS = 5500          # longer packs are left out (training) / not reviewed (CI); <= ~1,900 Granite tokens
BLOCK_OPEN = re.compile(r"^(\s*)(describe|test|it|beforeEach|beforeAll|afterEach|afterAll)"
                        r"((?:\.each|\.only|\.skip|\.concurrent)(?:\(.*?\))?)?\s*\(")
HOOKS = ("beforeEach", "beforeAll", "afterEach", "afterAll")


def suite_blocks(lines):
    """Every describe/test/hook block of a test file: {type, start, end, indent, title, children, parent} (0-based lines).
    A block closes at the first `})` (or `}, <timeout>)`) with the opening line's indentation."""
    out = []
    for i, l in enumerate(lines):
        m = BLOCK_OPEN.match(l)
        if not m:
            continue
        ind, end = m.group(1), None
        for j in range(i + 1, len(lines)):
            if re.match(re.escape(ind) + r"\}(?:\)|,\s*\d)", lines[j]):
                end = j
                break
            if lines[j].strip() and len(indent(lines[j])) < len(ind):
                break
        if end is None:
            continue
        t = re.search(r"""\(\s*(['"`])((?:\\.|(?!\1).)*)\1""", l[m.end() - 1:])
        out.append({"type": m.group(2), "start": i, "end": end, "indent": len(ind), "each": bool(m.group(3) and "each" in m.group(3)),
                    "title": t.group(2) if t else None, "children": [], "parent": None})
    stack = []
    for b in out:
        while stack and not stack[-1]["start"] < b["start"] <= stack[-1]["end"]:
            stack.pop()
        if stack:
            b["parent"] = stack[-1]
            stack[-1]["children"].append(b)
        if b["type"] == "describe":
            stack.append(b)
    return out


def _is_test(b):
    return b["type"] in ("test", "it")


def method_describes(blocks):
    """The describes that hold tests directly (one pack each)."""
    return [b for b in blocks if b["type"] == "describe" and any(_is_test(c) for c in b["children"])]


def ancestors(b):
    out, p = [], b["parent"]
    while p:
        out.insert(0, p)
        p = p["parent"]
    return out


def _tests_in(d):
    out = []
    for c in d["children"]:
        out += [c] if _is_test(c) else _tests_in(c) if c["type"] == "describe" else []
    return out


# ---- source side: the class, the method's JSDoc, the return type's typedef
class Resolver:
    """Finds source files for packs. `root` = the repo checkout; `fallback` = a folder with sibling WDK repos (training:
    /Users/dev/TetherProjects) used when node_modules lacks a package. CI passes fallback=None (or a checkout)."""

    def __init__(self, root, fallback=None):
        import glob as _g, os as _o
        self.root, self.fallback, self._g, self._o, self._cache = root, fallback, _g, _o, {}

    def _files(self, base):
        if base not in self._cache:
            fs = sorted(self._g.glob(self._o.path.join(base, "src", "**", "*.js"), recursive=True))
            self._cache[base] = [(self._o.path.relpath(f, base), open(f, encoding="utf-8").read().split("\n")) for f in fs]
        return self._cache[base]

    def src(self):
        return self._files(self.root)

    def pkg(self, name):
        nm = self._o.path.join(self.root, "node_modules", name)
        if self._o.path.isdir(self._o.path.join(nm, "src")):
            return self._files(nm)
        if self.fallback:
            sib = self._o.path.join(self.fallback, name.split("/")[-1])
            if self._o.path.isdir(self._o.path.join(sib, "src")):
                return self._files(sib)
        return []

    def tests(self):
        """{rel: lines} of the repo's unit test files (test*/**/*.test.js, no integration/testnet)."""
        if "__tests" not in self._cache:
            fs = sorted(self._g.glob(self._o.path.join(self.root, "test*", "**", "*.test.js"), recursive=True))
            self._cache["__tests"] = {self._o.path.relpath(f, self.root): open(f, encoding="utf-8").read().split("\n") for f in fs
                                      if "/integration/" not in f and "/testnet/" not in f and not f.endswith(".integration.test.js")}
        return self._cache["__tests"]

    def mentioned(self, name):
        """Some unit test of the repo calls `.name(`."""
        return any(re.search(r"\." + re.escape(name) + r"\s*\(", "\n".join(ls)) for ls in self.tests().values())

    def find_class(self, name):
        if not name or not re.match(r"^[A-Z]\w*$", name):
            return None
        for rel, ls in self.src():
            for i, l in enumerate(ls):
                if re.match(r"^(?:export\s+)?(?:default\s+)?class\s+" + name + r"\b", l):
                    return rel, ls, i
        return None


def class_end(ls, i):
    for j in range(i + 1, len(ls)):
        if ls[j].startswith("}"):
            return j
    return len(ls) - 1


def method_decl(ls, ci, name):
    """Line index of `name (...) {` (method, static or async; not a getter) inside the class that starts at line ci."""
    for j in range(ci + 1, class_end(ls, ci)):
        if re.match(r"^  (?:static\s+)?(?:async\s+)?\*?" + re.escape(name) + r"\s*\(", ls[j]):
            return j
    return None


def jsdoc_above(ls, j):
    """The JSDoc block that ends right above line j, plus line j (dedented), or [ls[j]] if there is none."""
    k = j - 1
    if k < 0 or not ls[k].strip().endswith("*/"):
        return [ls[j].strip()]
    while k >= 0 and not ls[k].strip().startswith("/**"):
        k -= 1
    return [l[2:] if l.startswith("  ") else l for l in ls[k:j + 1]]


def _typedef_block(ls, name):
    """`@typedef {Object} name` block of a file: (lines with only the typedef/property tags, props) or None."""
    for i, l in enumerate(ls):
        if re.search(r"@typedef\s*\{Object\}\s*" + re.escape(name) + r"\s*$", l):
            props, out = [], ["/**", " * @typedef {Object} " + name]
            for m in ls[i + 1:]:
                if m.strip().endswith("*/"):
                    break
                p = re.match(r"^\s*\* @property\s*" + TYPE_EXPR + r"\s*(\[)?(\w+)", m)
                if p:
                    props.append((p.group(2), bool(p.group(1))))
                    out.append(" " + m.strip())
            return out + [" */"], props
    return None


def resolve_typedef(res, rel, ls, name, depth=0):
    if depth > 2:
        return None
    r = _typedef_block(ls, name)
    if r:
        return r
    for l in ls:
        m = re.search(r"@typedef\s*\{import\(['\"]([^'\"]+)['\"]\)\.(\w+)\}\s*" + re.escape(name) + r"\b", l)
        if not m:
            continue
        mod, real = m.group(1), m.group(2)
        if mod.startswith("."):
            target = res._o.path.normpath(res._o.path.join(res._o.path.dirname(rel), mod))
            files = [(f, x) for f, x in res.src() if f == target]
        else:
            files = res.pkg(mod)
        for f, x in files:
            got = resolve_typedef(res, f, x, real, depth + 1)
            if got:
                return got
    return None


def return_shape(res, rel, ls, jsdoc):
    """For `@returns {Promise<X>}` / `{X}` / `Omit<X, 'a'>` / `Pick<X, 'a' | 'b'>` with X an object typedef:
    (typedef lines, required field names). None otherwise."""
    t = next((re.search(r"@returns\s*(" + TYPE_EXPR + ")", l) for l in jsdoc if "@returns" in l), None)
    if not t:
        return None
    typ = t.group(1)[1:-1].strip()
    m = re.match(r"^Promise<(.*)>$", typ)
    typ = m.group(1).strip() if m else typ
    lines, req = [], []
    for part in [x.strip() for x in typ.split("&")]:      # `A & B`: the fields of both typedefs
        omit, pick = set(), None
        m = re.match(r"^(Omit|Pick)<(\w+),\s*((?:'\w+'\s*\|?\s*)+)>$", part)
        if m:
            keys = set(re.findall(r"'(\w+)'", m.group(3)))
            part = m.group(2)
            omit, pick = (keys, None) if m.group(1) == "Omit" else (set(), keys)
        if not re.match(r"^[A-Z]\w*$", part):
            return None
        r = resolve_typedef(res, rel, ls, part)
        if not r:
            return None
        lines += r[0]
        req += [p for p, opt in r[1] if not opt and p not in omit and (pick is None or p in pick) and p not in req]
    return lines, req


def method_context(res, d):
    """Source context of a method describe: (src_rel, jsdoc lines, typedef lines, required fields) or None."""
    name = re.sub(r"^static\s+|\(\)$", "", (d["title"] or "").strip())
    if not re.match(r"^\w+$", name) or name == "constructor":
        return None
    for a in reversed(ancestors(d)):
        found = res.find_class((a["title"] or "").strip())
        if not found:
            continue
        rel, ls, ci = found
        j = method_decl(ls, ci, name)
        if j is None:
            return None
        doc = jsdoc_above(ls, j)
        if "@returns" not in "\n".join(doc) and "@throws" not in "\n".join(doc) and "@param" not in "\n".join(doc):
            return None
        shape = return_shape(res, rel, ls, doc)
        return {"src": rel, "doc": doc, "typedef": shape[0] if shape else [], "fields": shape[1] if shape else None,
                "name": name}
    return None


# ---- the testsuite pack
def suite_pack(path, lines, d, res):
    """Numbered test lines (ancestor openings + their hooks and one-line declarations + the whole describe) and the
    source context. Returns None if the pack is too long."""
    keep = set()
    for a in ancestors(d):
        keep.add(a["start"])
        body = None
        for c in a["children"]:
            if c["type"] in HOOKS:
                keep |= set(range(c["start"], c["end"] + 1))
        for k in range(a["start"] + 1, a["end"]):
            l = lines[k]
            if body is None and l.strip():
                body = indent(l)
            if body is not None and l.startswith(body) and not l.startswith(body + " ") \
                    and re.match(r"^\s*(?:let|const|var)\s+[\w{}\[\], ]+(?:=.*[^{(\[,]\s*)?$", l) \
                    and not any(c["start"] <= k <= c["end"] for c in a["children"]):
                keep.add(k)
    keep |= set(range(d["start"], d["end"] + 1))
    ctx = method_context(res, d) if res else None
    extra = []
    if ctx:                                                  # the method's tests in other describes (R11 coverage)
        for b in suite_blocks(lines):
            if _is_test(b) and not d["start"] <= b["start"] <= d["end"] \
                    and re.search(r"\." + re.escape(ctx["name"]) + r"\s*\(", "\n".join(lines[b["start"]:b["end"] + 1])):
                extra.append(b)
                keep |= set(range(b["start"], b["end"] + 1))
                if b["parent"]:
                    keep.add(b["parent"]["start"])
    nums = sorted(keep)
    pack = {"kind": "testsuite", "file": path, "start": nums[0] + 1, "nums": [n + 1 for n in nums],
            "lines": [lines[n] for n in nums], "desc": d, "file_lines": lines, "ctx": ctx, "extra": extra}
    if len(render_pack(pack, path)) > PACK_MAX_CHARS:
        return None
    return pack


def suite_packs(path, lines, res):
    out = []
    for d in method_describes(suite_blocks(lines)):
        p = suite_pack(path, lines, d, res)
        if p:
            out.append(p)
    return out


def render_pack(p, display_path, src_display=None):
    """The user message of a pack: FILE/LINES, the unnumbered source context, then the numbered lines ('…' marks a gap)."""
    head = [f"FILE: {display_path}", f"LINES: {p['nums'][0]}-{p['nums'][-1]}"]
    ctx = p.get("ctx")
    if p["kind"] == "testsuite" and ctx:
        head.append(f"SOURCE: {src_display or ctx['src']}")
        head += [f"     | {l}" for l in ctx["doc"] + ctx["typedef"]]
        head.append("TEST:")
    if p["kind"] == "testcov" and ctx:
        head.append(f"TESTS: {src_display or ctx['test']}")
        head += [f"     | {l}" for l in ctx["titles"]]
        head.append("SOURCE:")
    body, prev = [], None
    for n, l in zip(p["nums"], p["lines"]):
        if prev is not None and n != prev + 1:
            body.append("   … |")
        body.append(f"{n:>4} | {l}")
        prev = n
    return "\n".join(head + body)


# ---- statements of a block body
def body_statements(lines, b):
    """[(first, last)] 0-based line ranges of the top-level statements of a block's body."""
    out, body, k = [], None, b["start"] + 1
    while k < b["end"]:
        l = lines[k]
        if not l.strip() or l.strip().startswith("//"):
            k += 1
            continue
        if body is None:
            body = indent(l)
        j = k
        while j + 1 < b["end"] and (not lines[j + 1].strip() and j + 2 < b["end"] and len(indent(lines[j + 2])) > len(body)
                                    or lines[j + 1].strip() and (len(indent(lines[j + 1])) > len(body)
                                                                 or re.match(r"^\s*[})\]]", lines[j + 1]) and len(indent(lines[j + 1])) == len(body)
                                                                 or re.match(r"^\s*\.", lines[j + 1]))):
            j += 1
        out.append((k, j))
        k = j + 1
    return out


def _stmt(lines, s):
    return "\n".join(lines[s[0]:s[1] + 1])


def _norm(t):
    return re.sub(r"\s+", " ", t).strip()


def _is_expect(t):
    return bool(re.match(r"^\s*(?:await\s+)?expect\b", t))


def _declares(t, name):
    return bool(re.search(r"\b(?:const|let|var)\s+(?:\{[^}]*\b" + name + r"\b[^}]*\}|" + name + r"\b)", t))


# ---- R3 one unit per test, no redundant tests/assertions
def _sut_calls(t, method):
    """Objects the method under test is called on: `obj.method(`."""
    return set(re.findall(r"\b([a-zA-Z_]\w*)\." + re.escape(method) + r"\s*\(", t))


def r3_findings(p):
    """[(file_line_0, suggestion)] and a list of undecidable reasons."""
    ls, d = p["file_lines"], p["desc"]
    out, why = [], []
    tests = [c for c in d["children"] if _is_test(c)]
    seen = {}
    for t in tests:
        body = _norm(_stmt(ls, (t["start"] + 1, t["end"] - 1)))
        if body in seen and body:
            out.append((t["start"], ""))                     # the same test twice (only the title differs)
        seen.setdefault(body, t)
        sts = body_statements(ls, t)
        prev = {}
        for n, s in enumerate(sts):
            txt = _norm(_stmt(ls, s))
            if _is_expect(txt) and "resolves" not in txt and "rejects" not in txt:
                if txt in prev:
                    between = sts[prev[txt] + 1:n]
                    if all(_is_expect(_stmt(ls, b)) for b in between):
                        out.append((s[0], ""))               # the same assertion again, nothing ran in between
                    else:
                        why.append("R3: repeated assertion after another step")
                prev[txt] = n
    method = re.sub(r"^static\s+|\(\)$", "", (d["title"] or "").strip())
    if re.match(r"^\w+$", method):
        for t in tests:
            tt = _stmt(ls, (t["start"], t["end"]))
            objs = _sut_calls(tt, method)
            if not objs:
                continue
            for s in body_statements(ls, t):
                st = _stmt(ls, s)
                m = re.match(r"^\s*(?:const|let)\s+(\{[^}]*\}|\w+)\s*=\s*(?:await\s+)?(\w+)\.(\w+)\s*\((\)?)", st)
                if not m or m.group(3) == method:
                    continue
                obj, other, noarg = m.group(2), m.group(3), bool(m.group(4))
                names = re.findall(r"(?:\w+\s*:\s*)?(\w+)", m.group(1).strip("{}")) if m.group(1).startswith("{") else [m.group(1)]
                rest = _stmt(ls, (s[1] + 1, t["end"]))
                as_arg = [x for x in names if re.search(r"\." + re.escape(method) + r"\s*\((?:[^()]|\([^()]*\))*\b" + x + r"\b", rest)]
                as_exp = [x for x in names if re.search(r"\)\s*\.(?:resolves\.|not\.)?to\w+\([^\n]*\b" + x + r"\b", rest)]
                if as_arg and obj in objs:
                    out.append((s[0], ""))                   # another SUT method's output is the input of the method under test
                elif as_arg:
                    why.append("R3: another object's output is the input of the method under test (is it the SUT?)")
                elif as_exp and obj in objs and noarg and not re.search(r"\b" + obj + r"\." + other + r"\s*\(", rest):
                    out.append((s[0], ""))                   # a SUT getter computes the expected value
                elif as_exp:
                    why.append("R3: a method's output compared with a later output (observation or a second unit?)")
    return sorted(set(out)), why


def _retitle(title, salt):
    forms = [lambda s: re.sub(r"^should ", "should also ", s), lambda s: s + " (again)",
             lambda s: re.sub(r"^should return the correct ", "should return the ", s),
             lambda s: re.sub(r"^should ", "should correctly ", s), lambda s: s.replace("should ", "should still ", 1)]
    for k in range(len(forms)):
        new = forms[(pick([title], len(forms), salt) + k) % len(forms)](title)
        if new != title:
            return new
    return title + " 2"


def _file_with(ls, start, end, new_block):
    return ls[:start] + new_block + ls[end + 1:]


def r3_plants(p):
    """[(new_file_lines, describe_start_0, finding_line_0, form)]"""
    ls, d = p["file_lines"], p["desc"]
    out = []
    tests = [c for c in d["children"] if _is_test(c)]
    for t in tests:                                          # 1. a single-line assertion written twice
        for s in body_statements(ls, t):
            if s[0] == s[1] and _is_expect(ls[s[0]]) and "resolves" not in ls[s[0]] and "rejects" not in ls[s[0]]:
                new = ls[:s[0] + 1] + [ls[s[0]]] + ls[s[0] + 1:]
                out.append((new, d["start"] + (d["start"] > s[0]), s[0] + 1, "duplicate-assertion"))
    for t in tests:                                          # 2. the same test twice under a reworded title
        if t["end"] - t["start"] > 14 or not t["title"]:
            continue
        block = ls[t["start"]:t["end"] + 1]
        new_title = _retitle(t["title"], "r3t")
        q = block[0][block[0].find(t["title"]) - 1]
        copy = [block[0].replace(q + t["title"] + q, q + new_title.replace(q, "\\" + q) + q, 1)] + block[1:]
        new = ls[:t["end"] + 1] + [""] + copy + ls[t["end"] + 1:]
        out.append((new, d["start"], t["end"] + 2, "duplicate-test"))
    out += _r3_dataflow_plants(p)
    return out


def _known_outputs(ls):
    """{(obj, method): CONSTANT} from assertions like `expect(await obj.m()).toBe(CONST)` (a no-argument SUT method
    whose value the file hardcodes elsewhere)."""
    out = {}
    for l in ls:
        m = re.match(r"^\s*expect\((?:await\s+)?(\w+)\.(\w+)\(\)\)\.toBe\(([A-Z][A-Z0-9_]*)\)\s*$", l)
        if m:
            out[(m.group(1), m.group(2))] = m.group(3)
    return out


def _r3_dataflow_plants(p):
    ls, d = p["file_lines"], p["desc"]
    method = re.sub(r"^static\s+|\(\)$", "", (d["title"] or "").strip())
    out = []
    if not re.match(r"^\w+$", method):
        return out
    known = _known_outputs(ls)
    for t in [c for c in d["children"] if _is_test(c)]:
        if "async" not in ls[t["start"]]:
            continue
        tt = _stmt(ls, (t["start"], t["end"]))
        for (obj, m), const in sorted(known.items()):
            if m == method or obj not in _sut_calls(tt, method):
                continue
            for s in body_statements(ls, t):
                l = ls[s[0]]
                if s[0] != s[1] or not _is_expect(l) or not re.search(r"\)\.(?:not\.)?to\w+\(" + const + r"\)\s*$", l):
                    continue
                var = re.sub(r"^get", "", m)
                var = (var[:1].lower() + var[1:]) or "value"
                if re.search(r"\b" + var + r"\b", tt):
                    continue
                ind = indent(l)
                new = ls[:s[0]] + [f"{ind}const {var} = await {obj}.{m}()", ""] + \
                    [re.sub(r"\(" + const + r"\)\s*$", f"({var})", l)] + ls[s[0] + 1:]
                out.append((new, d["start"], s[0], "sut-expected-value"))
                break
    known = _known_call_outputs(ls)                          # data-v13: another SUT method's output as an INPUT
    for t in [c for c in d["children"] if _is_test(c)]:
        tt = _stmt(ls, (t["start"], t["end"]))
        if not _sut_calls(tt, method):
            continue
        done = False
        for (obj, m, args, aw), const in sorted(known.items()):
            if done or m == method or obj not in _sut_calls(tt, method):
                continue
            var = re.sub(r"^DUMMY_|^EXPECTED_", "", const).lower()
            var = re.sub(r"_(\w)", lambda x: x.group(1).upper(), var)
            if not re.match(r"^[a-z]\w*$", var) or re.search(r"\b" + var + r"\b", tt):
                continue
            for s in body_statements(ls, t):
                if s[0] != s[1] or not re.search(re.escape(obj) + r"\." + re.escape(method) + r"\s*\([^\n]*\b" + const + r"\b", ls[s[0]]):
                    continue
                l = ls[s[0]]
                at = l.index(obj + "." + method)
                ind = indent(l)
                new = ls[:s[0]] + [f"{ind}const {var} = {'await ' if aw else ''}{obj}.{m}({args})", ""] + \
                    [l[:at] + re.sub(r"\b" + const + r"\b", var, l[at:], count=1)] + ls[s[0] + 1:]
                out.append((new, d["start"], s[0], "sut-input-value"))
                done = True
                break
    return out


def _known_call_outputs(ls):
    """{(obj, method, args, awaited): CONSTANT} from `expect(await obj.m(ARGS)).toBe(CONST)` with simple arguments
    (the file hardcodes what the SUT method returns for those arguments)."""
    out = {}
    for l in ls:
        m = re.match(r"^\s*expect\((await\s+)?(\w+)\.(\w+)\(([\w\s,.'\"]+)\)\)\.toBe\(([A-Z][A-Z0-9_]*)\)\s*$", l)
        if m and m.group(4).strip():
            out[(m.group(2), m.group(3), m.group(4).strip(), bool(m.group(1)))] = m.group(5)
    return out


# ---- R6 assert all relevant return fields
def _asserted_fields(ls, t, method, fields):
    """For each test statement capturing the method's result: (capture line, asserted fields | 'all') ; None if unclear."""
    caps = []
    sts = body_statements(ls, t)
    for n, s in enumerate(sts):
        st = _stmt(ls, s)
        rest = "\n".join(_stmt(ls, x) for x in sts[n + 1:])
        m = re.match(r"^\s*(?:const|let)\s+\{([^}]*)\}\s*=\s*(?:await\s+)?\w+\." + re.escape(method) + r"\s*\(", st)
        if m:
            if "..." in m.group(1):
                return None
            got = set()
            for part in m.group(1).split(","):
                kv = [x.strip() for x in part.split(":")]
                if not kv[0]:
                    continue
                local = kv[-1].split("=")[0].strip()
                if re.search(r"expect\([^\n]*\b" + re.escape(local) + r"\b", rest):
                    got.add(kv[0])
            caps.append((s[0], got))
            continue
        m = re.match(r"^\s*(?:const|let)\s+(\w+)\s*=\s*(?:await\s+)?\w+\." + re.escape(method) + r"\s*\(", st)
        if m:
            v = m.group(1)
            if re.search(r"expect\(" + v + r"\)\s*\.(?:toEqual|toStrictEqual)\(", rest):
                caps.append((s[0], "all"))
            else:
                caps.append((s[0], set(re.findall(r"expect\(" + v + r"\.(\w+)", rest))))
            continue
        if re.search(r"expect\((?:await\s+)?\w+\." + re.escape(method) + r"\s*\(", st) and re.search(r"\.(?:toEqual|toStrictEqual)\(", st):
            caps.append((s[0], "all"))
        elif re.search(r"expect\(\w+\." + re.escape(method) + r"\s*\(.*\)\)\s*\.resolves\.(?:toEqual|toStrictEqual)\(", st):
            caps.append((s[0], "all"))
    return caps


def r6_findings(p):
    ctx, ls, d = p.get("ctx"), p["file_lines"], p["desc"]
    out, why = [], []
    if not ctx or not ctx.get("fields") or len(ctx["fields"]) < 2:
        return out, why
    for t in [c for c in d["children"] if _is_test(c)]:
        caps = _asserted_fields(ls, t, ctx["name"], ctx["fields"])
        if caps is None:
            why.append("R6: rest destructuring")
            continue
        for line, got in caps:
            if got == "all":
                continue
            missing = [f for f in ctx["fields"] if f not in got]
            if missing and got:
                out.append((line, ""))                       # some returned fields asserted, others not
            elif missing:
                why.append("R6: result captured but no field asserted")
    return out, why


def r6_plants(p):
    ctx, ls, d = p.get("ctx"), p["file_lines"], p["desc"]
    out = []
    if not ctx or not ctx.get("fields") or len(ctx["fields"]) < 2:
        return out
    for t in [c for c in d["children"] if _is_test(c)]:
        for s in body_statements(ls, t):
            st = ls[s[0]]
            mv = re.match(r"^\s*(?:const|let)\s+(\w+)\s*=\s*(?:await\s+)?\w+\." + re.escape(ctx["name"]) + r"\s*\(.*\)\s*$", st)
            if mv and s[0] == s[1]:                          # data-v13: `const result = ...` + expect(result.<field>) lines
                v = mv.group(1)
                rest = range(s[1] + 1, t["end"])
                per = {f: [i for i in rest if re.search(r"expect\(" + v + r"\." + f + r"\b", ls[i])] for f in ctx["fields"]}
                other = any(re.search(r"\b" + v + r"\b(?!\.(?:" + "|".join(ctx["fields"]) + r")\b)", ls[i]) for i in rest)
                if not other and all(per.values()) and all(_is_expect(ls[i]) and ls[i].strip().endswith(")") for f in per for i in per[f]):
                    f = choose(ls[s[0]:s[0] + 1], ctx["fields"], "r6v")
                    out.append(([x for i, x in enumerate(ls) if i not in per[f]], d["start"], s[0], "drop-field-var"))
            m = re.match(r"^(\s*(?:const|let)\s+\{)([^}]*)(\}\s*=\s*(?:await\s+)?\w+\." + re.escape(ctx["name"]) + r"\s*\(.*)$", st)
            if not m or s[0] != s[1] and not ls[s[1]].strip().endswith(")"):
                continue
            keys = [x.strip() for x in m.group(2).split(",") if x.strip()]
            if any(":" in k or "=" in k for k in keys) or set(keys) != set(ctx["fields"]):
                continue
            for k in keys:
                lines_k = [i for i in range(s[1] + 1, t["end"]) if re.search(r"\b" + k + r"\b", ls[i])]
                if not lines_k or any(not (_is_expect(ls[i]) and ls[i].strip().endswith(")")) for i in lines_k):
                    continue                                 # only drop single-line assertions that name the field
                kept = [x for x in keys if x != k]
                new_l = f"{m.group(1)} {', '.join(kept)} {m.group(3)}"
                new = [x for i, x in enumerate(ls) if i not in lines_k]
                new[s[0]] = new_l
                out.append((new, d["start"], s[0], "drop-field"))
    return out


# ---- R8 hooks hold only the setup every test of the suite shares
def _uses(t_text, name):
    return bool(re.search(r"(?<![.\w])" + re.escape(name) + r"\b", t_text)) and not _declares(t_text, name)


def r8_findings(p):
    ls, d = p["file_lines"], p["desc"]
    out, why = [], []
    hooks = [c for c in d["children"] if c["type"] in ("beforeEach", "beforeAll")]
    tests = _tests_in(d)
    for h in hooks:
        for s in body_statements(ls, h):
            st = _stmt(ls, s)
            m = re.match(r"^\s*(\w+)\s*=\s*(.*)", st, re.S)
            if re.match(r"^\s*(?:jest\.(?:clearAllMocks|resetAllMocks|restoreAllMocks)\(\)|\w+\.mock(?:Clear|Reset)\(\))\s*$", st):
                continue                                     # resetting mocks: not setup
            if not m or re.match(r"^\s*\w+\s*==", st):
                why.append("R8: hook statement other than a variable assignment")
                continue
            name, rhs = m.group(1), m.group(2)
            if re.search(r"jest\.fn|mock", rhs, re.I):
                why.append("R8: mock wiring in a hook")
                continue
            texts = [_stmt(ls, (t["start"], t["end"])) for t in tests]
            others = "\n".join(_stmt(ls, x) for x in body_statements(ls, h) if x != s)
            exp = re.search(r"^(?:await\s+)?(\w+)\.(\w+)\s*\(", rhs.strip())
            if exp and any(re.search(r"\)\s*\.(?:resolves\.|not\.)?to\w+\([^\n]*\b" + name + r"\b", x) for x in texts) \
                    and not any(re.search(r"\b" + name + r"\.\w+\s*\(", x) for x in texts):
                out.append((s[0], ""))                       # the SUT computes an expected value in the hook
                continue
            if _uses(others, name):
                continue
            used = [_uses(x, name) for x in texts]
            if not all(used):
                out.append((s[0], ""))                       # setup that only some tests need
    return out, why


def r8_plants(p):
    """Move one test's own setup into a hook of the describe; or compute an expected value with the SUT in a hook."""
    ls, d = p["file_lines"], p["desc"]
    out = []
    tests = [c for c in d["children"] if _is_test(c)]
    if len(tests) < 2 or any(c["type"] == "describe" for c in d["children"]):
        return out
    hooks = [c for c in d["children"] if c["type"] == "beforeEach"]
    first_child = min(c["start"] for c in d["children"])
    ind = " " * (d["indent"] + 2)
    for t in tests:
        sts = body_statements(ls, t)
        for s in sts[:2]:
            st = _stmt(ls, s)
            m = re.match(r"^(\s*)const\s+(\w+)\s*=\s*(.*)$", ls[s[0]])
            if not m or s[1] - s[0] > 6 or re.search(r"\b(?:expect|jest)\b", st):
                continue
            name = m.group(2)
            if any(_uses(_stmt(ls, (o["start"], o["end"])), name) or re.search(r"\b" + name + r"\b", _stmt(ls, (o["start"], o["end"])))
                   for o in tests if o is not t):
                continue
            if re.search(r"\b" + name + r"\b", "\n".join(ls[d["start"]:first_child])):
                continue
            body = [ls[s[0]].replace(m.group(1) + "const ", ind + "  ", 1)] + \
                   [ind + "  " + l[len(m.group(1)):] if l.startswith(m.group(1)) else l for l in ls[s[0] + 1:s[1] + 1]]
            is_async = "await " in st
            wo = ls[:s[0]] + ls[s[1] + 1 + (s[1] + 1 < len(ls) and not ls[s[1] + 1].strip()):]
            if hooks:                                        # into the existing hook (its first statement)
                h = hooks[0]
                hb = body_statements(ls, h)
                at = hb[-1][1] + 1 if hb else h["start"] + 1
                if at > s[0]:
                    continue
                new = wo[:at] + body + wo[at:]
                if is_async and "async" not in new[h["start"]]:
                    new[h["start"]] = new[h["start"]].replace("(() =>", "(async () =>", 1)
                decl = ind + f"let {name}"
                new = new[:d["start"] + 1] + [decl, ""] + new[d["start"] + 1:]
                line = at + 2
            else:
                hook = [ind + f"let {name}", "", ind + f"beforeEach({'async ' if is_async else ''}() => {{"] + body + [ind + "})", ""]
                new = wo[:first_child] + hook + wo[first_child:]
                line = first_child + 3
            if not re.match(r"^\s*" + name + r"\s*=", new[line]):
                continue
            out.append((new, d["start"], line, "move-setup"))
            break
    known = _known_outputs(ls)
    for (obj, m), const in sorted(known.items()):          # the SUT computes the expected value in a hook
        hits = [i for t in tests for i in range(t["start"], t["end"] + 1)
                if re.search(r"\)\.(?:not\.)?to\w+\(" + const + r"\)\s*$", ls[i]) and obj in _stmt(ls, (t["start"], t["end"]))]
        if not hits or hooks or re.match(r"^\w+$", d["title"] or "") and d["title"] == m:
            continue
        scope = "\n".join("\n".join(ls[a["start"]:min([c["start"] for c in a["children"] if c["type"] not in HOOKS] + [a["end"]])])
                          for a in ancestors(d) + [d])
        if not re.search(r"(?:\b(?:let|const|var)\s+" + obj + r"\b|^\s*" + obj + r"\s*=)", scope, re.M):
            continue                                         # the hook can only use an object the describe chain holds
        var = re.sub(r"^get", "", m)
        var = var[:1].lower() + var[1:]
        if re.search(r"\b" + var + r"\b", _stmt(ls, (d["start"], d["end"]))):
            continue
        new = [re.sub(r"\(" + const + r"\)\s*$", f"({var})", l) if i in hits else l for i, l in enumerate(ls)]
        hook = [ind + f"let {var}", "", ind + "beforeEach(async () => {", ind + f"  {var} = await {obj}.{m}()", ind + "})", ""]
        new = new[:first_child] + hook + new[first_child:]
        out.append((new, d["start"], first_child + 3, "sut-value-in-hook"))
        break
    return out


# ---- R11 optional parameters and documented errors covered
def _call_arg_count(t, at):
    """Number of top-level arguments of the call whose '(' is at index `at` of t."""
    depth, n, empty = 0, 0, True
    for ch in t[at:]:
        if ch in "([{":
            depth += 1
            if depth == 1:
                continue
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return 0 if empty else n + 1
        if depth == 1:
            if ch == ",":
                n += 1
            elif not ch.isspace():
                empty = False
    return None


def r11_items(ctx):
    """What the method's contract asks tests for: [('throws', ErrorClass)] + [('param', name, position)]."""
    doc = "\n".join(ctx["doc"])
    items = [("throws", m) for m in dict.fromkeys(re.findall(r"@throws\s*\{(\w+)\}", doc)) if m != "Error"]
    params = _params(ctx["doc"][-1]) or []
    names = [re.split(r"\s*=", re.sub(r"^\.\.\.", "", x))[0].strip() for x in params]
    for m in re.finditer(r"@param\s*" + TYPE_EXPR + r"\s*\[([\w$]+)(?:=[^\]]*)?\]", doc):
        if m.group(1) in names:
            items.append(("param", m.group(1), names.index(m.group(1))))
    return items


def _covers(item, ls, t, method):
    tt = _stmt(ls, (t["start"], t["end"]))
    if item[0] == "throws":
        return any(_is_expect(_stmt(ls, s)) and re.search(r"\b" + item[1] + r"\b", _stmt(ls, s)) for s in body_statements(ls, t)) \
            or bool(re.search(r"\b" + item[1] + r"\b", tt) and re.search(r"toThrow|rejects|toBeInstanceOf", tt))
    for m in re.finditer(r"\." + re.escape(method) + r"\s*\(", tt):
        n = _call_arg_count(tt, m.end() - 1)
        if n is not None and n > item[2]:
            return True
    return False


def r11_findings(p):
    """An item of the contract (a documented @throws class, an optional parameter) that no test of the method covers
    (its describe or another test of the file that calls it): a finding on the describe line. build_v11 leaves out
    ORIGINAL packs with such a finding (an untested @throws may be dead, which is E4, not R11); plants are exact."""
    ctx, ls, d = p.get("ctx"), p["file_lines"], p["desc"]
    if not ctx:
        return [], []
    tests = _tests_in(d) + p.get("extra", [])
    for item in r11_items(ctx):
        if not any(_covers(item, ls, t, ctx["name"]) for t in tests):
            return [(d["start"], "")], []
    return [], []


def r11_plants(p):
    ctx, ls, d = p.get("ctx"), p["file_lines"], p["desc"]
    out = []
    if not ctx or any(c["type"] == "describe" for c in d["children"]):
        return out
    tests = [c for c in d["children"] if _is_test(c)]
    for item in r11_items(ctx):
        cov = [t for t in tests if _covers(item, ls, t, ctx["name"])]
        if not cov or len(cov) == len(tests) or any(_covers(item, ls, t, ctx["name"]) for t in p.get("extra", [])):
            continue
        drop = set()
        for t in cov:
            e = t["end"] + (t["end"] + 1 < len(ls) and not ls[t["end"] + 1].strip())
            if t is tests[-1] and not ls[t["start"] - 1].strip():
                drop |= set(range(t["start"] - 1, t["end"] + 1))
            else:
                drop |= set(range(t["start"], e + 1))
        new = [l for i, l in enumerate(ls) if i not in drop]
        start = d["start"] - sum(1 for i in drop if i < d["start"])
        out.append((new, start, start, f"untested-{item[0]}"))
    return out


TESTSUITE = {"R3": r3_findings, "R6": r6_findings, "R8": r8_findings, "R11": r11_findings}
TESTSUITE_PLANTS = {"R3": r3_plants, "R6": r6_plants, "R8": r8_plants, "R11": r11_plants}


def suite_detect(p):
    """Findings of a testsuite pack: [(rule, file_line_1based, suggestion)] and the undecidable reasons."""
    out, why = [], []
    for rule, fn in TESTSUITE.items():
        fs, w = fn(p)
        out += [(rule, i + 1, s) for i, s in fs]
        why += w
    seen, uniq = set(), []
    for f in sorted(out, key=lambda f: (f[1], rule_num(f[0]))):
        if f[1] not in seen:                                 # one finding per line
            seen.add(f[1])
            uniq.append(f)
    return uniq, why


def suite_undecidable(p):
    """The right label needs information the pack doesn't show (training leaves the pack out, CI doesn't review it)."""
    d = p["desc"]
    if d["each"] or any(c.get("each") for c in _tests_in(d)):
        return "testsuite: describe.each / test.each (titles and arguments are generated)"
    fs, why = suite_detect(p)
    if why:
        return why[0]
    return None                                              # (R6 is trained since data-v13)


# ---- R10: the testcov pack (source class public methods vs the test file's describes)
def public_methods(ls, ci):
    """[(line_index, name)] of public methods declared in the class at line ci (no _/# names, no constructor/getter,
    no @private/@protected JSDoc)."""
    out = []
    for j in range(ci + 1, class_end(ls, ci)):
        m = re.match(r"^  (?:static\s+)?(?:async\s+)?\*?([a-zA-Z]\w*)\s*\(.*\)\s*\{", ls[j])
        if not m or m.group(1) in ("constructor", "if", "for", "while", "switch", "catch") or re.match(r"^  (?:get|set)\s", ls[j]):
            continue
        doc = "\n".join(jsdoc_above(ls, j))
        if re.search(r"@(?:private|protected|internal|abstract)\b", doc) or ls[j + 1].strip().startswith("throw "):
            continue                                         # (a stub that only throws: abstract / unsupported)
        out.append((j, m.group(1)))
    if re.search(r"@(?:interface|abstract)\b", "\n".join(jsdoc_above(ls, ci))):
        return []                                            # an interface / abstract class: nothing to test here
    return out


def tested_names(titles):
    return {re.sub(r"^static\s+|\(\)$", "", t.strip()) for t in titles}


def cov_pack(src_rel, src_lines, ci, test_rel, test_lines):
    blocks = suite_blocks(test_lines)
    cname = re.match(r"^(?:export\s+)?(?:default\s+)?class\s+(\w+)", src_lines[ci]).group(1)
    tops = [b for b in blocks if b["type"] == "describe" and (b["title"] or "").strip() == cname]
    if not tops:
        return None
    top = tops[0]
    titles, describes = [], []
    for b in blocks:
        if b["type"] == "describe" and top["start"] <= b["start"] <= top["end"]:
            depth = len([a for a in ancestors(b) if top["start"] <= a["start"]])
            titles.append("  " * depth + f"describe('{b['title']}')")
            if b is not top:
                describes.append(b["title"] or "")
    meths = public_methods(src_lines, ci)
    if not meths:
        return None
    nums = [ci] + [j for j, _ in meths]
    p = {"kind": "testcov", "file": src_rel, "start": ci + 1, "nums": [n + 1 for n in nums], "lines": [src_lines[n] for n in nums],
         "ctx": {"test": test_rel, "titles": titles, "describes": describes}, "methods": meths, "class": cname,
         "file_lines": src_lines, "test_lines": test_lines, "top": top}
    if len(render_pack(p, src_rel)) > PACK_MAX_CHARS:
        return None
    return p


def cov_undecidable(p, mentioned):
    _, why = cov_detect(p, mentioned)
    return why[0] if why else None


def cov_detect(p, mentioned=None):
    """R10 on a testcov pack. A method without a describe of its name is a finding when no test of the repo calls it
    (`mentioned(name)` False); when some test calls it elsewhere, the pack is undecidable."""
    names = tested_names(p["ctx"]["describes"])
    out, why = [], []
    for j, name in p["methods"]:
        if name in names:
            continue
        if mentioned is not None and not mentioned(name):
            out.append(("R10", j + 1, ""))
        else:
            why.append(f"R10: {name} has no describe of its own but may be tested elsewhere")
    return out, why


def cov_packs(path, lines, res):
    """testcov packs of one source file: each class with a paired unit test file (a describe named after the class)."""
    out = []
    for i, l in enumerate(lines):
        m = re.match(r"^(?:export\s+)?(?:default\s+)?class\s+(\w+)", l)
        if not m:
            continue
        for rel, tl in sorted(res.tests().items()):
            if any(b["type"] == "describe" and (b["title"] or "").strip() == m.group(1) for b in suite_blocks(tl)):
                p = cov_pack(path, lines, i, rel, tl)
                if p:
                    out.append(p)
                break
    return out


def pack_undecidable(p, res):
    if p["kind"] == "method":
        return method_undecidable(p)
    return suite_undecidable(p) if p["kind"] == "testsuite" else cov_undecidable(p, res.mentioned)


def cov_plants(p):
    """Remove the describe of one public method from the test file (its tests are missing)."""
    out = []
    blocks = suite_blocks(p["test_lines"])
    for j, name in p["methods"]:
        ds = [b for b in blocks if b["type"] == "describe" and re.sub(r"^static\s+|\(\)$", "", (b["title"] or "").strip()) == name
              and p["top"]["start"] < b["start"] <= p["top"]["end"]]
        if len(ds) != 1:
            continue
        b = ds[0]
        e = b["end"] + (b["end"] + 1 < len(p["test_lines"]) and not p["test_lines"][b["end"] + 1].strip())
        new_t = p["test_lines"][:b["start"]] + p["test_lines"][e + 1:]
        if re.search(r"\." + name + r"\s*\(", "\n".join(new_t)):
            continue                                         # still called by another test: not a clean plant
        out.append((new_t, j, name))
    return out


# ================================================================== method packs (phase 2, data-v13)
# jsdoc R16, R19, R27, R31, R33 and errors E7, E8 judge a METHOD WITH ITS BODY, so they get their own input kind
# "method": the enclosing class's JSDoc block + class line (R19 / E7 need the class's @interface / @abstract tag) and,
# after a gap, the method's JSDoc block(s) (earlier @overload blocks included, R27) + declaration + body. All lines are
# real file lines (numbered). Only documented class members are packed (methods, getters, constructors, static ones);
# one-line bodies and multi-line signatures are not. Detectors return [(rule, file_line_0, suggestion)] plus
# undecidable reasons (a pack with a reason is left out of training and not reviewed in CI).
# Not trained: errors E3 (needs to know what an external dependency throws and whether its condition can occur by
# construction: judgement, see training/PHASE2_V13.md).
CLASS_DECL = r"^(?:export\s+)?(?:default\s+)?class\s+(\w+)"
MEMBER_DECL = re.compile(r"^  (?:static\s+)?(?:async\s+)?(?:(get)\s+)?\*?(#?[\w$]+)\s*\((.*)\)\s*\{\s*$")
NIE = r"\bthrow new NotImplementedError\b"
AE = r"\bthrow new AssertionError\b"
COMPOUND = r"^[a-z][a-zA-Z0-9]*Or[A-Z]\w*$"                     # seedOrSigner: a union of modes in one name
AMOUNT_NAME = r"^(?:amount|fee|maxFee|[a-z]\w*(?:Amount|Fee))$"   # user-facing numeric inputs (R33)


def doc_blocks_above(ls, j):
    """[(start, end)] 0-based: the JSDoc block that ends right above line j, plus the @overload blocks before it that
    are separated from it by blank lines only (R27)."""
    k = j - 1
    if k < 0 or not ls[k].strip().endswith("*/"):
        return []
    out = []
    while True:
        e = k
        while k >= 0 and not ls[k].strip().startswith("/**"):
            k -= 1
        if k < 0:
            return out
        out.insert(0, (k, e))
        m = k - 1
        while m >= 0 and not ls[m].strip():
            m -= 1
        if m < 0 or m == k - 1 or not ls[m].strip().endswith("*/"):
            return out
        s = m
        while s >= 0 and not ls[s].strip().startswith("/**"):
            s -= 1
        if s < 0 or "@overload" not in "\n".join(ls[s:m + 1]):
            return out
        k = m


def class_tag(ls, ci):
    """'interface' / 'abstract' / None: the tag of the class's JSDoc block."""
    bs = doc_blocks_above(ls, ci)
    t = "\n".join(ls[bs[-1][0]:bs[-1][1] + 1]) if bs else ""
    return "interface" if re.search(r"@interface\b", t) else "abstract" if re.search(r"@abstract\b", t) else None


def param_names(decl):
    """Names of a one-line signature's parameters (defaults dropped, a destructured parameter gives its keys)."""
    out = []
    for x in _params(decl) or []:
        x = re.sub(r"^\.\.\.", "", x).split("=")[0].strip()
        out += re.findall(r"[A-Za-z_$][\w$]*", x) if x[:1] in "{[" else [x]
    return out


def method_pack(path, ls, ci, j):
    m = MEMBER_DECL.match(ls[j])
    blocks = doc_blocks_above(ls, j)
    if not m or not blocks:
        return None
    ce = class_end(ls, ci)
    end = next((k for k in range(j + 1, ce) if re.match(r"^  \}\s*$", ls[k])), None)
    if end is None:
        return None
    cb = doc_blocks_above(ls, ci)
    nums = list(range(cb[-1][0] if cb else ci, ci + 1)) + list(range(blocks[0][0], end + 1))
    p = {"kind": "method", "file": path, "start": nums[0] + 1, "nums": [n + 1 for n in nums], "lines": [ls[n] for n in nums],
         "file_lines": ls, "class_line": ci, "class_name": re.match(CLASS_DECL, ls[ci]).group(1), "docs": blocks, "decl": j,
         "end": end, "name": m.group(2), "getter": bool(m.group(1)), "params": param_names(ls[j])}
    if len(render_pack(p, path)) > PACK_MAX_CHARS:
        return None
    return p


def method_packs(path, lines, res=None):
    """Method packs of one source file: every documented member of every top-level class."""
    out = []
    for ci, l in enumerate(lines):
        if not re.match(CLASS_DECL, l):
            continue
        for j in range(ci + 1, class_end(lines, ci)):
            if MEMBER_DECL.match(lines[j]):
                p = method_pack(path, lines, ci, j)
                if p:
                    out.append(p)
    return out


def repack_method(p, new, ci, j):
    """The pack of the same member after a plant edited the file (ci/j = the class and declaration lines in `new`)."""
    return method_pack(p["file"], new, ci, j)


# ---- shared facts of a method pack
def _doc_lines(p):
    return [k for b, e in p["docs"] for k in range(b, e + 1)]


def _doc_text(p):
    return "\n".join(p["file_lines"][k] for k in _doc_lines(p))


def _body(p):
    return list(range(p["decl"] + 1, p["end"]))


def _nested(p):
    """{body line: True when it sits inside a nested function (arrow / function expression / object method)}."""
    ls, out, frames = p["file_lines"], {}, []
    for k in _body(p):
        l, s = p["file_lines"][k], p["file_lines"][k].strip()
        ind = len(indent(l))
        while frames and s.startswith("}") and ind <= frames[-1]:
            frames.pop()
        out[k] = bool(frames)
        if re.search(r"(?:=>|\bfunction\b[^{]*)\s*\{\s*$", l) or \
                re.match(r"^\s*(?:async\s+)?(?!if\b|for\b|while\b|switch\b|catch\b|else\b)[\w$]+\s*\([^()]*\)\s*\{\s*$", l):
            frames.append(ind)
    return out


def _is_stub(p):
    """The body is one `throw new NotImplementedError(...)` statement."""
    ls = p["file_lines"]
    code = [k for k in _body(p) if ls[k].strip() and not ls[k].strip().startswith("//")]
    return bool(code) and re.search(NIE, ls[code[0]]) and ls[code[0]].strip().startswith("throw") and \
        all(len(indent(ls[k])) > len(indent(ls[code[0]])) or re.match(r"^\s*\)\s*$", ls[k]) for k in code[1:])


def _public(p):
    return not p["name"].startswith(("_", "#")) and not re.search(r"@(?:private|protected|internal)\b", _doc_text(p))


def _tag_params(p, k_lines):
    """[(line, type, name, optional, dotted)] of the @param tags on the given lines."""
    out = []
    for k in k_lines:
        m = re.match(r"^\s*\* @param\s*(" + TYPE_EXPR + r")\s*(\[)?([\w$.]+)", p["file_lines"][k])
        if m:
            out.append((k, m.group(1)[1:-1].strip(), m.group(3), bool(m.group(2)), "." in m.group(3)))
    return out


# ---- R16 @returns includes | null when the method can return null
NULL_RETURN = re.compile(r"(?:^|[;{)]\s*|\belse\s+)return\s+(.*?);?\s*(?://.*)?$")


def _null_returns(p):
    """(lines that can return null, lines whose returned expression holds null in a way the detector can't read)."""
    ls, nested, sure, unsure = p["file_lines"], _nested(p), [], []
    for k in _body(p):
        if nested[k]:
            continue
        m = NULL_RETURN.search(ls[k].strip())
        if not m or not re.search(r"\bnull\b", re.sub(r"[!=]==?\s*null\b|\bnull\s*[!=]==?", "", m.group(1))):
            continue                                         # (null only compared with: not returned)
        e = m.group(1).strip()
        if e == "null" or (not re.search(r"[{\[(]", e) and re.search(r"(?:\?\?|\|\||\?|:)\s*null$|\?\s*null\s*:", e)):
            sure.append(k)
        else:
            unsure.append(k)
    return sure, unsure


def _add_null(l):
    m = re.search(r"@returns\s*(" + TYPE_EXPR + ")", l)
    t = m.group(1)[1:-1]
    pm = re.match(r"^(\s*)Promise<(.*)>(\s*)$", t)
    new = f"{pm.group(1)}Promise<{pm.group(2)} | null>{pm.group(3)}" if pm else f"{t} | null"
    return l[:m.start(1)] + "{" + new + "}" + l[m.end(1):]


def m_r16(p):
    ls = p["file_lines"]
    sure, unsure = _null_returns(p)
    if not sure and not unsure:
        return [], []
    rets = [k for b, e in p["docs"] for k in range(b, e + 1) if re.search(r"@returns\b", ls[k])]
    if not rets:
        return [], ["R16: the method returns null but has no @returns tag"]
    k = rets[-1]
    m = re.search(r"@returns\s*(" + TYPE_EXPR + ")", ls[k])
    if not m:
        return [], ["R16: the @returns type spans lines"]
    if re.search(r"\b(?:null|unknown|any)\b|\{\*\}", m.group(1)):
        return [], []                                        # (unknown / any already admit null)
    if sure:
        return [("R16", k, _add_null(ls[k]))], []
    return [], ["R16: null inside a returned expression"]


def r16_plants(p):
    """[(new_file, ci, j, finding_line_0, form)]: `| null` dropped from a method that returns null; a `return null`
    guard added after the first `const x = await ...` of a method whose @returns has no null."""
    ls, out = p["file_lines"], []
    sure, unsure = _null_returns(p)
    rets = [k for b, e in p["docs"] for k in range(b, e + 1) if re.search(r"@returns\b", ls[k])]
    if not rets or unsure:
        return out
    k = rets[-1]
    if sure and re.search(r"@returns\s*\{[^{}]*\s\|\s*null\b", ls[k]):
        new_l = re.sub(r"\s*\|\s*null\b", "", ls[k], count=1)
        out.append((replace(ls, k, new_l), p["class_line"], p["decl"], k, "drop-null"))
    m = re.search(r"@returns\s*(" + TYPE_EXPR + ")", ls[k])
    if not sure and m and not re.search(r"\b(?:null|void|undefined|boolean|never|unknown|any)\b|Promise<void>|\{\*\}", m.group(1)) and not p["getter"]:
        nested = _nested(p)
        for b in _body(p):
            mm = re.match(r"^(    )const (\w+) = await [\w.]+\(.*\)\s*$", ls[b])
            if mm and not nested[b]:
                ind = mm.group(1)
                new = ls[:b + 1] + ["", f"{ind}if (!{mm.group(2)}) {{", f"{ind}  return null", f"{ind}}}"] + \
                    ([""] if ls[b + 1].strip() else []) + ls[b + 1:]
                out.append((new, p["class_line"], p["decl"], k, "null-guard"))
                break
    return out


def r16_negatives(p):
    """Clean look-alike: the null-guard position, but the guard throws the method's own documented error."""
    ls = p["file_lines"]
    sure, unsure = _null_returns(p)
    thr = re.findall(r"@throws\s*\{(\w+)\}", _doc_text(p))
    thr = [t for t in thr if t not in ("Error", "NotImplementedError", "AssertionError") and not re.fullmatch(REASON_ERRORS, t)]
    if sure or unsure or not thr or p["getter"]:
        return []
    nested = _nested(p)
    for b in _body(p):
        mm = re.match(r"^(    )const (\w+) = await [\w.]+\(.*\)\s*$", ls[b])
        if mm and not nested[b]:
            ind, v = mm.group(1), mm.group(2)
            msg = f"The {words(v)} is not available."
            new = ls[:b + 1] + ["", f"{ind}if ({v} === null) {{", f"{ind}  throw new {choose(ls[b:b + 1], thr, 'r16n')}('{msg}')",
                                f"{ind}}}"] + ([""] if ls[b + 1].strip() else []) + ls[b + 1:]
            return [(new, p["class_line"], p["decl"], "null-check-throws")]
    return []


# ---- R19 @abstract on abstract methods, @interface / @abstract on the class
def m_r19(p):
    ls, ctag, t = p["file_lines"], class_tag(p["file_lines"], p["class_line"]), _doc_text(p)
    mabs = bool(re.search(r"@abstract\b", t))
    if ctag == "abstract" and not mabs and _is_stub(p):
        return [("R19", p["decl"], "")], []               # an abstract class's placeholder method without @abstract
    if ctag is None and mabs:
        if re.match(r"^I[A-Z]", p["class_name"]):
            return [], ["R19: an I-named class with an @abstract method (missing @interface or @abstract?)"]
        return [("R19", p["class_line"], "")], []         # an @abstract method in a class without @abstract
    return [], []


def _drop_tag(ls, b, e, tag):
    """Remove the `@tag` line of the block b..e (a one-line block loses the tag; an empty block is removed)."""
    for k in range(b, e + 1):
        if re.match(r"^\s*/\*\*\s*@" + tag + r"\s*\*/\s*$", ls[k]):
            return ls[:k] + ls[k + 1:], -1
        if re.match(r"^\s*/\*\*.*@" + tag + r"\b.*\*/\s*$", ls[k]):
            return replace(ls, k, re.sub(r"\s*@" + tag + r"\b", "", ls[k], count=1)), 0
        if re.match(r"^\s*\* @" + tag + r"\s*$", ls[k]):
            new = ls[:k] + ls[k + 1:]
            if re.match(r"^\s*\*\s*$", new[k - 1]) and (re.match(r"^\s*\*/\s*$", new[k]) or k - 2 >= 0 and new[k - 2].strip() == "/**"):
                new = new[:k - 1] + new[k:]
                return new, -2
            return new, -1
    return None, 0


def r19_plants(p):
    ls, out = p["file_lines"], []
    ctag, t = class_tag(ls, p["class_line"]), _doc_text(p)
    if ctag == "abstract" and re.search(r"@abstract\b", t) and _is_stub(p):
        b, e = p["docs"][-1]
        new, d = _drop_tag(ls, b, e, "abstract")
        if new:
            out.append((new, p["class_line"], p["decl"] + d, p["decl"] + d, "method-tag-dropped"))
        cb = doc_blocks_above(ls, p["class_line"])
        if cb:
            new, d = _drop_tag(ls, cb[-1][0], cb[-1][1], "abstract")
            if new and not re.match(r"^I[A-Z]", p["class_name"]):
                out.append((new, p["class_line"] + d, p["decl"] + d, p["class_line"] + d, "class-tag-dropped"))
    return out


def r19_negatives(p):
    """Clean look-alike: an @interface class's placeholder method WITH @abstract (the skill's own example)."""
    ls = p["file_lines"]
    if class_tag(ls, p["class_line"]) != "interface" or not _is_stub(p) or re.search(r"@abstract\b", _doc_text(p)):
        return []
    b, e = p["docs"][-1]
    if ls[b].strip() != "/**":
        return []
    at = next((k for k in range(b, e + 1) if re.match(r"^\s*\* @(?:param|returns|throws|type)\b", ls[k])), e)
    ind = indent(ls[b])
    new = ls[:at] + [f"{ind} * @abstract"] + ls[at:]
    return [(new, p["class_line"], p["decl"] + 1, "interface-method-abstract")]


# ---- E7 NotImplementedError only in interface methods and @abstract methods
def m_e7(p):
    ls = p["file_lines"]
    sites = [k for k in _body(p) if re.search(NIE, ls[k])]
    if not sites:
        return [], []
    ctag, mabs = class_tag(ls, p["class_line"]), bool(re.search(r"@abstract\b", _doc_text(p)))
    if ctag == "interface" or mabs:
        return [], []
    if ctag is None and re.match(r"^I[A-Z]", p["class_name"]):
        return [], ["E7: an I-named class without @interface (missing tag?)"]
    if ctag == "abstract" and _is_stub(p):
        return [], []                                    # R19: the method's @abstract tag is missing
    return [("E7", k, "") for k in sites], []


def e7_plants(p, err="NotImplementedError"):
    """A concrete class's method body replaced by a placeholder throw (form 'stub')."""
    ls = p["file_lines"]
    if class_tag(ls, p["class_line"]) or re.match(r"^I[A-Z]", p["class_name"]) or p["name"] == "constructor" or p["getter"]:
        return []
    if any(re.search(r"\bthrow new (?:NotImplementedError|UnsupportedOperationError)\b", ls[k]) for k in _body(p)):
        return []
    if len(_body(p)) < 2 or p["params"] is None:
        return []
    sig = f"{p['name']}({', '.join(p['params'])})"
    msg = f"'{sig}'" if err == "NotImplementedError" else f"'{p['name']} is not supported by this wallet.'"
    new = ls[:p["decl"] + 1] + [f"    throw new {err}({msg})"] + ls[p["end"]:]
    return [(new, p["class_line"], p["decl"], p["decl"] + 1, "stub")]


def e7_negatives(p):
    """Clean look-alike: the same stub with UnsupportedOperationError (E1 decides whether the contract declares it)."""
    return [(n, ci, j, "unsupported-stub") for n, ci, j, _, _ in e7_plants(p, "UnsupportedOperationError")]


# ---- E8 AssertionError never for caller input
def _guard(ls, k):
    """The condition guarding the throw on line k: `if (cond) throw ...` on the same line, or `if (cond) {` right above."""
    m = re.match(r"^\s*(?:\}\s*else\s+)?if\s*\((.*)\)\s*throw\b", ls[k])
    if m:
        return m.group(1)
    j = k - 1
    m = re.match(r"^\s*(?:\}\s*else\s+)?if\s*\((.*)\)\s*\{\s*$", ls[j]) if j >= 0 else None
    if m and len(indent(ls[j])) + 2 == len(indent(ls[k])):
        return m.group(1)
    return None


def _reassigned(p):
    """Parameters the body assigns to (after that they no longer hold the caller's input)."""
    t = "\n".join(code_only(p["file_lines"][k]) for k in _body(p))
    return {x for x in p["params"] or [] if re.search(r"(?<![.\w$])" + re.escape(x) + r"\s*(?:[-+*/%]|\?\?|\|\||&&)?=(?!=)", t)}


def m_e8(p):
    ls, out, why = p["file_lines"], [], []
    for k in _body(p):
        if not re.search(AE, ls[k]):
            continue
        cond = _guard(ls, k)
        refs = set(re.findall(r"(?<![.\w$])([A-Za-z_$][\w$]*)", code_only(cond or "")))
        given = refs & set(p["params"] or []) - _reassigned(p)
        if cond is not None and given and "this." not in cond:
            out.append(("E8", k, ""))                       # an AssertionError validating caller input
        else:
            why.append("E8: an AssertionError guarding internal state (genuine invariant or not: judgement)")
    return out, why


def e8_plants(p):
    """A parameter guard's ValueError turned into an AssertionError."""
    ls, out = p["file_lines"], []
    for k in _body(p):
        if not re.search(r"\bthrow new ValueError\b", ls[k]):
            continue
        cond = _guard(ls, k)
        refs = set(re.findall(r"(?<![.\w$])([A-Za-z_$][\w$]*)", code_only(cond or "")))
        if cond is None or not refs & set(p["params"] or []) - _reassigned(p) or "this." in cond:
            continue
        out.append((replace(ls, k, ls[k].replace("throw new ValueError", "throw new AssertionError", 1)),
                    p["class_line"], p["decl"], k, "param-guard"))
        break
    return out


# ---- R27 overloads: one @overload block per mode, with mode-specific parameter names
def m_r27(p):
    ls, out, why = p["file_lines"], [], []
    impl = p["params"] or []
    ov = [(b, e) for b, e in p["docs"] if re.search(r"@overload\b", "\n".join(ls[b:e + 1]))]
    if len(ov) >= 2:
        by_pos = {}
        for b, e in ov:
            tops = [x for x in _tag_params(p, range(b, e + 1)) if not x[4]]
            for i, (k, typ, name, _, _) in enumerate(tops):
                if i < len(impl) and name == impl[i] and re.match(COMPOUND, name):
                    out.append(("R27", k, ""))              # the implementation's union name in an overload
                by_pos.setdefault((i, name), set()).add(typ)
        if any(len(ts) > 1 and not re.match(COMPOUND, n) for (i, n), ts in by_pos.items()):
            why.append("R27: overloads share a parameter name with different types (is the name mode-specific?)")
    elif not ov:
        for k, typ, name, _, dotted in _tag_params(p, _doc_lines(p)):
            if not dotted and re.match(COMPOUND, name) and "|" in re.sub(r"<[^<>]*>", "", typ):
                out.append(("R27", k, ""))                  # one union parameter for several modes, no @overload blocks
    return out, (why if not out else [])


def r27_plants(p):
    ls, out, impl = p["file_lines"], [], p["params"] or []
    ov = [(b, e) for b, e in p["docs"] if re.search(r"@overload\b", "\n".join(ls[b:e + 1]))]
    if len(ov) < 2 or len(ov) != len(p["docs"]):
        return out
    tops = [[x for x in _tag_params(p, range(b, e + 1)) if not x[4]] for b, e in ov]
    if not all(tops) or not impl or not re.match(COMPOUND, impl[0]) or any(t[0][2] == impl[0] for t in tops):
        return out
    # 1. one overload names its parameter after the implementation's union name
    bi = pick(ls[p["decl"]:p["decl"] + 1], len(ov), "r27o")
    k, typ, name = tops[bi][0][:3]
    new = replace(ls, k, re.sub(r"(@param\s*" + re.escape("{" + typ + "}") + r"\s*\[?)" + re.escape(name) + r"\b",
                                lambda m: m.group(1) + impl[0], ls[k], count=1))
    out.append((new, p["class_line"], p["decl"], k, "overload-union-name"))
    # 2. the overload blocks merged into one block with a union parameter named after the implementation's parameter
    if len({len(t) for t in tops}) != 1:
        return out
    types = []
    for t in tops:
        for x in [y.strip() for y in t[0][1].split("|")]:
            if x not in types:
                types.append(x)
    throws, seen = [], set()
    for b, e in ov:
        kk = b
        while kk <= e:
            if re.match(r"^\s*\* @throws\b", ls[kk]):
                tag = ls[kk:cont_end(ls, kk)]
                if tag[0].strip() not in seen:
                    seen.add(tag[0].strip())
                    throws += tag
                kk = cont_end(ls, kk)
                continue
            kk += 1
    fb, fe = ov[0]
    merged, at, kk = [], None, fb
    while kk <= fe:
        l = ls[kk]
        if re.match(r"^\s*\* @overload\s*$", l):
            kk += 1
            continue
        if re.match(r"^\s*\* @throws\b", l):
            kk = cont_end(ls, kk)
            continue
        if kk == fe:
            merged += throws
        if kk == tops[0][0][0]:
            at = len(merged)
            l = l.replace("{" + tops[0][0][1] + "}", "{" + " | ".join(types) + "}", 1)
            l = re.sub(r"(\}\s*\[?)" + re.escape(tops[0][0][2]) + r"\b", lambda m: m.group(1) + impl[0], l, count=1)
        merged.append(l)
        kk += 1
    if at is None or len(types) < 2:
        return out
    le = ov[-1][1]
    new = ls[:fb] + merged + ls[le + 1:]
    out.append((new, p["class_line"], p["decl"] + len(merged) - (le - fb + 1), fb + at, "merged-union"))
    return out


def r27_negatives(p):
    """Clean look-alike: an overload's description mentions the other mode; the names stay mode-specific."""
    ls, impl = p["file_lines"], p["params"] or []
    ov = [(b, e) for b, e in p["docs"] if re.search(r"@overload\b", "\n".join(ls[b:e + 1]))]
    if len(ov) < 2:
        return []
    for b, e in ov:
        for k, typ, name, _, dotted in _tag_params(p, range(b, e + 1)):
            if not dotted and impl and name != impl[0] and re.match(COMPOUND, impl[0]) and re.search(r" - .+\.\s*$", ls[k]):
                other = re.split(r"Or(?=[A-Z])", impl[0])
                if name.lower() not in (o.lower() for o in other):
                    continue
                alt = next(o for o in other if o.lower() != name.lower())
                new_l = re.sub(r"\.\s*$", f" (a {words(alt)} is given through the other overload).", ls[k])
                return [(replace(ls, k, new_l), p["class_line"], p["decl"], "overload-description")]
    return []


# ---- R31 Pick<Config, ...>, not Partial<Config>, for a parameter of which only some fields are read
def _field_use(p, name):
    """(fields read in first-read order, True if the parameter is also used whole)."""
    ls, fields, whole = p["file_lines"], [], False
    for k in _body(p):
        c = code_only(ls[k])
        for m in re.finditer(r"(?<![.\w$])" + re.escape(name) + r"\b(\??\.(\w+))?", c):
            if m.group(2):
                if m.group(2) not in fields:
                    fields.append(m.group(2))
                continue
            d = re.match(r"^\s*(?:const|let)\s+\{([^}]*)\}\s*=\s*" + re.escape(name) + r"\s*$", c)
            if d:
                for part in d.group(1).split(","):
                    f = part.split(":")[0].split("=")[0].strip()
                    if f and f not in fields:
                        fields.append(f)
                continue
            whole = True
    return fields, whole


def m_r31(p):
    ls, out, why = p["file_lines"], [], []
    for k, typ, name, opt, dotted in _tag_params(p, list(range(*p["docs"][-1])) + [p["docs"][-1][1]]):
        m = re.match(r"^Partial<(\w+)>$", typ)
        if not m or dotted or opt:
            continue                                         # an optional Partial<> is an override parameter: correct
        if name not in (p["params"] or []):
            why.append("R31: the Partial<> parameter is not in the signature")
            continue
        fields, whole = _field_use(p, name)
        if whole or not fields:
            why.append("R31: the Partial<> parameter is used whole (which fields are needed is not visible)")
            continue
        pick_t = "Pick<" + m.group(1) + ", " + " | ".join(f"'{f}'" for f in fields) + ">"
        out.append(("R31", k, ls[k].replace("{" + typ + "}", "{" + pick_t + "}", 1)))
    return out, why


def r31_plants(p):
    ls, out = p["file_lines"], []
    for k, typ, name, opt, dotted in _tag_params(p, list(range(*p["docs"][-1])) + [p["docs"][-1][1]]):
        if opt or dotted or name not in (p["params"] or []):
            continue
        fields, whole = _field_use(p, name)
        if whole or not fields:
            continue
        m = re.match(r"^Pick<(\w+),\s*((?:'\w+'\s*\|?\s*)+)>$", typ)
        if m and set(re.findall(r"'(\w+)'", m.group(2))) == set(fields):
            out.append((replace(ls, k, ls[k].replace("{" + typ + "}", "{Partial<" + m.group(1) + ">}", 1)),
                        p["class_line"], p["decl"], k, "pick-to-partial"))
        elif re.match(r"^[A-Z]\w*(?:Config|Options|Settings)$", typ) and name in ("config", "options", "settings", "cfg") \
                and len(fields) <= 4:
            out.append((replace(ls, k, ls[k].replace("{" + typ + "}", "{Partial<" + typ + ">}", 1)),
                        p["class_line"], p["decl"], k, "type-to-partial"))
    return out


def r31_negatives(p):
    """Clean look-alike: the same Partial<> parameter, but optional (an override parameter, which Partial<> is right for)."""
    out = []
    for new, ci, j, k, form in r31_plants(p):
        l = new[k]
        m = re.match(r"^(\s*\* @param\s*\{Partial<\w+>\}\s*)(\w+)(\s*-\s*)(.*)$", l)
        if m:
            out.append((replace(new, k, f"{m.group(1)}[{m.group(2)}]{m.group(3)}If set, overrides these options: {m.group(4)[:1].lower()}{m.group(4)[1:]}"),
                        ci, j, "optional-override"))
            break
    return out


# ---- R33 flexible input types: number | bigint amounts, string | number chain ids
def m_r33(p):
    ls, out, why = p["file_lines"], [], []
    if not _public(p):
        return out, why
    for k, typ, name, opt, dotted in _tag_params(p, _doc_lines(p)):
        leaf = name.split(".")[-1]
        if re.match(AMOUNT_NAME, leaf) and typ in ("number", "bigint"):
            out.append(("R33", k, ls[k].replace("{" + typ + "}", "{number | bigint}", 1)))
        elif leaf == "chainId" and typ in ("number", "string"):
            out.append(("R33", k, ls[k].replace("{" + typ + "}", "{string | number}", 1)))
        elif leaf == "chainId" and typ == "bigint":
            why.append("R33: a bigint chain id (which forms to accept is not clear)")
    return out, why


def r33_plants(p):
    ls, out = p["file_lines"], []
    if not _public(p):
        return out
    for k, typ, name, opt, dotted in _tag_params(p, _doc_lines(p)):
        leaf = name.split(".")[-1]
        if re.match(AMOUNT_NAME, leaf) and re.sub(r"\s", "", typ) in ("number|bigint", "bigint|number"):
            narrow = choose(ls[k:k + 1], ["bigint", "number", "bigint"], "r33a")
            out.append((replace(ls, k, ls[k].replace("{" + typ + "}", "{" + narrow + "}", 1)), p["class_line"], p["decl"], k, "amount-narrowed"))
        elif leaf == "chainId" and re.sub(r"\s", "", typ) in ("string|number", "number|string"):
            narrow = choose(ls[k:k + 1], ["number", "string"], "r33c")
            out.append((replace(ls, k, ls[k].replace("{" + typ + "}", "{" + narrow + "}", 1)), p["class_line"], p["decl"], k, "chain-id-narrowed"))
    return out


def r33_negatives(p):
    """Clean look-alike: the same narrowed type on a @private / @protected helper (an internal input, not user-facing)."""
    ls = p["file_lines"]
    if _public(p) or not re.search(r"@(?:private|protected)\b", _doc_text(p)):
        return []
    for k, typ, name, opt, dotted in _tag_params(p, _doc_lines(p)):
        if re.match(AMOUNT_NAME, name.split(".")[-1]) and re.sub(r"\s", "", typ) in ("number|bigint", "bigint|number"):
            return [(replace(ls, k, ls[k].replace("{" + typ + "}", "{bigint}", 1)), p["class_line"], p["decl"], "internal-bigint")]
    return []


METHOD = {"R16": m_r16, "R19": m_r19, "R27": m_r27, "R31": m_r31, "R33": m_r33, "E7": m_e7, "E8": m_e8}
METHOD_PLANTS = {"R16": r16_plants, "R19": r19_plants, "R27": r27_plants, "R31": r31_plants, "R33": r33_plants,
                 "E7": e7_plants, "E8": e8_plants}
METHOD_NEGATIVES = {"R16": r16_negatives, "R19": r19_negatives, "R27": r27_negatives, "R31": r31_negatives,
                    "R33": r33_negatives, "E7": e7_negatives}   # E8: the planted guard's ValueError original is its twin


def method_detect(p):
    """Findings of a method pack: [(rule, file_line_1based, suggestion)] (one per line) and the undecidable reasons."""
    out, why = [], []
    for rule, fn in METHOD.items():
        fs, w = fn(p)
        out += [(r, k + 1, s) for r, k, s in fs]
        why += w
    seen, uniq = set(), []
    for f in sorted(out, key=lambda f: (f[1], f[0][0], rule_num(f[0]))):
        if f[1] not in seen:
            seen.add(f[1])
            uniq.append(f)
    return uniq, why


def method_undecidable(p):
    _, why = method_detect(p)
    return why[0] if why else None
