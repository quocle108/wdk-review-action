"""Rule engine: for every trained rule, how to DETECT it in a chunk and how to PLANT it (make a broken copy).

Source of truth: skills/wdk-review-jsdocs.SKILL.md and skills/wdk-review-tests.SKILL.md (the NEW skills) plus
verify/DECISIONS.md. One section per rule, in rule order, so each rule can be reviewed on its own.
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


def j_r17_detect(ls):
    out = []
    for i, l in enumerate(ls):
        if not re.match(r"^\s*\* @throws\b", l):
            continue
        t = _throws_text(ls, i)
        if re.match(R17_MERGED, l) and not cont(ls, i) or t in R17_ALLOW or t.startswith(R17_ALLOW_PREFIX):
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


JSDOC = {"R1": (j_r1_detect, j_r1_plant), "R2": (j_r2_detect, j_r2_plant), "R3": (j_r3_detect, j_r3_plant),
         "R4": (j_r4_detect, j_r4_plant), "R5": (j_r5_detect, j_r5_plant), "R6": (j_r6_detect, j_r6_plant),
         "R7": (j_r7_detect, j_r7_plant), "R9": (j_r9_detect, j_r9_plant), "R11": (j_r11_detect, j_r11_plant),
         "R12": (j_r12_detect, j_r12_plant), "R13": (j_r13_detect, j_r13_plant), "R17": (j_r17_detect, j_r17_plant),
         "R18": (j_r18_detect, j_r18_plant), "R21": (j_r21_detect, j_r21_plant), "R22": (j_r22_detect, j_r22_plant),
         "R25": (j_r25_detect, j_r25_plant), "R26": (j_r26_detect, j_r26_plant), "R28": (j_r28_detect, j_r28_plant),
         "R29": (j_r29_detect, j_r29_plant), "R30": (j_r30_detect, j_r30_plant), "R32": (j_r32_detect, j_r32_plant),
         "R34": (j_r34_detect, j_r34_plant)}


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


ENGINE = {"jsdoc": JSDOC, "tests": TESTS}


def detect(kind, ls):
    """All violations in a chunk: [(rule, index, suggestion)], sorted, one per (rule, line)."""
    seen, out = set(), []
    for rule, (det, _) in ENGINE[kind].items():
        for i, s in (j_detect(rule, ls) if kind == "jsdoc" else det(ls)):
            if (rule, i) not in seen:
                seen.add((rule, i))
                out.append((rule, i, s))
    return sorted(out, key=lambda f: (f[1], int(f[0][1:])))


def undecidable(kind, ls):
    return tests_undecidable(ls) if kind == "tests" else jsdoc_undecidable(ls)
