"""Facts from OTHER files for the phase-3 rules (data-v14, "shape C"). The same file is in ci/ (ci/check_same.py proves it).

A review input of shape C = the code under review (numbered real lines) + a short FACTS section (unnumbered) that this
script writes. The script only looks things up; the model judges. Everything here is deterministic, offline and fast:
it reads the repo checkout, its node_modules (CI runs `npm ci`) and, when a WDK package is missing there, a sibling
checkout (`fallback`, training: /Users/dev/TetherProjects; CI: WDK_REVIEW_SIBLINGS). When a fact can't be resolved it
is UNKNOWN, and a rule that needs it stays silent (the pack is left out of training and not reviewed in CI).

Facts:
  imports        runtime `import` and `@typedef {import(...)}` aliases of a file, resolved to a local file or a package
                 (package.json "exports"/"main"/"imports" (#aliases), node_modules, sibling checkouts)
  exports        what a module exports (`export ... from`, `export default class`, typedef re-exports in index.js) and
                 the names `types/index.d.ts` exports
  classes        `extends` chain across files and packages, `@implements` interfaces, the nearest super-class
                 definition of a method (its JSDoc and `@throws`), error-class chains (`X extends Y extends WdkError`)
  typedefs       local typedef definitions, their properties, and where an alias really comes from
  call graph     WDK-internal: does a module export touch I/O (fetch, http(s), ws, net/tls, fs, RPC/client objects,
                 SDK clients)? yes / no / unknown (any call into a package = unknown, never "no")
  SDK types      type names (interfaces, type aliases, classes) a dependency's .d.ts exports, with their field names

Pack kinds built here (rules in parentheses; detectors and plants below each pack):
  override   a class member that overrides / implements a super-class definition + the parent's JSDoc   (jsdoc R8, errors E1 E2 E4)
  imports    the type-import header of a src file + what each alias resolves to and how often it's used (jsdoc R10 R14 R24)
  dtspair    a .d.ts member declaration + the JSDoc of the JS member it declares                          (jsdoc R23)
  exports    a public member's JSDoc + whether every type / error it references is exported               (dts TD3 TD4 TD5)
  typesindex index.js typedef re-exports + the names types/index.d.ts exports                             (dts TD2)
  mocks      the module mocks of a unit-test file + what each mocked WDK module export touches           (tests R9)
"""
import glob, json, os, re

import engine as E

TYPE_EXPR = E.TYPE_EXPR
BUILTIN_TYPES = {"string", "number", "bigint", "boolean", "object", "Object", "null", "undefined", "void", "unknown", "any",
                 "never", "true", "false", "Promise", "Array", "Record", "Partial", "Pick", "Omit", "Readonly", "Required",
                 "Map", "Set", "Uint8Array", "Buffer", "Error", "Date", "Function", "Symbol", "AsyncIterable", "Iterable",
                 "AsyncGenerator", "Generator", "ArrayBuffer", "RegExp", "WeakMap", "WeakSet", "Exclude", "Extract",
                 "NonNullable", "ReturnType", "Parameters", "InstanceType", "Awaited", "this", "typeof", "keyof", "Int8Array",
                 "Uint16Array", "Uint32Array", "BigInt", "String", "Number", "Boolean", "AbortSignal", "URL", "Response",
                 "Request", "Headers", "DataView", "TextEncoder", "TextDecoder", "Iterator", "PromiseLike", "ArrayLike",
                 "ReadonlyArray", "Infinity", "NaN"}
SPECIAL_ERRORS = {"NotImplementedError", "AssertionError"}      # signal our own bugs (errors E6-E8): never contract errors
BUILTIN_ERRORS = {"Error", "TypeError", "RangeError", "SyntaxError", "ReferenceError", "EvalError", "URIError",
                  "AggregateError"}
UNKNOWN = "unknown"


def _read(path):
    try:
        return open(path, encoding="utf-8").read().split("\n")
    except (OSError, UnicodeDecodeError):
        return None


def _code(l):
    """A line without its // comment (strings are not parsed: WDK code doesn't put // in strings on import lines)."""
    return re.sub(r"(?<![:'\"`])//.*$", "", l)


def jsdoc_block_above(ls, j):
    """(start, end) 0-based of the JSDoc block ending right above line j (a one-line /** ... */ too), or None."""
    k = j - 1
    if k < 0 or not ls[k].strip().endswith("*/"):
        return None
    while k >= 0 and not ls[k].strip().startswith("/**"):
        k -= 1
    return (k, j - 1) if k >= 0 else None


def tag_types(text, tag):
    """[(type, rest)] of every `@tag {type} rest` in a JSDoc text."""
    return [(m.group(1)[1:-1].strip(), m.group(2).strip())
            for m in re.finditer(r"@" + tag + r"\s*(" + TYPE_EXPR + r")([^\n]*)", text)]


def type_names(t):
    """Named types referenced in a JSDoc type expression (built-ins and string literals dropped)."""
    t = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", "", t)
    t = re.sub(r"import\(([^)]*)\)\.", "", t)
    names = []
    for m in re.finditer(r"(?<![\w$.])([A-Za-z_$][\w$]*)(?![\w$])\s*([:.?])?", t):
        n = m.group(1)
        if m.group(2) or n in BUILTIN_TYPES or n in names:           # `{ a: T }` / `{ a?: T }`: field names; `z.X`: a namespace
            continue
        names.append(n)
    return names


class Facts:
    """Fact lookups for one repo checkout. `root` = the repo; `fallback` = a folder with sibling WDK checkouts."""

    def __init__(self, root, fallback=None):
        self.root = os.path.abspath(root)
        self.fallback = os.path.abspath(fallback) if fallback else None
        self._files, self._pkg, self._exp, self._cls, self._io, self._dts, self._sdk = {}, {}, {}, {}, {}, {}, {}

    # ---------------------------------------------------------------- files and packages
    def lines(self, path):
        if path not in self._files:
            self._files[path] = _read(path)
        return self._files[path]

    def rel(self, path):
        """Path for display: relative to the repo, or `<package>/<path>` for a package file."""
        if path.startswith(self.root + os.sep) and "node_modules" not in path[len(self.root):]:
            return os.path.relpath(path, self.root)
        d = os.path.dirname(path)
        while d and d != os.path.dirname(d):
            pj = os.path.join(d, "package.json")
            if os.path.exists(pj):
                try:
                    name = json.load(open(pj)).get("name")
                except (OSError, ValueError):
                    name = None
                if name:
                    return f"{name}/{os.path.relpath(path, d)}"
            d = os.path.dirname(d)
        return os.path.basename(path)

    def package_json(self, d):
        p = os.path.join(d, "package.json")
        if p not in self._pkg:
            try:
                self._pkg[p] = json.load(open(p))
            except (OSError, ValueError):
                self._pkg[p] = None
        return self._pkg[p]

    def own_package(self, path):
        """(package dir, package.json) that contains a file."""
        d = os.path.dirname(os.path.abspath(path))
        while d and d != os.path.dirname(d):
            pj = self.package_json(d)
            if pj is not None:
                return d, pj
            d = os.path.dirname(d)
        return None, None

    def package_dir(self, name, from_path):
        """The directory of package `name` as seen from a file: node_modules up the tree, then the repo's, then a
        sibling checkout named like the package (its package.json name must match)."""
        d = os.path.dirname(os.path.abspath(from_path))
        seen = []
        while d and d != os.path.dirname(d):
            seen.append(os.path.join(d, "node_modules", name))
            d = os.path.dirname(d)
        seen.append(os.path.join(self.root, "node_modules", name))
        for c in seen:
            if os.path.isdir(c) and self.package_json(c) is not None:
                return c
        if self.fallback and name.startswith("@tetherto/"):
            sib = os.path.join(self.fallback, name.split("/")[-1])
            pj = self.package_json(sib) if os.path.isdir(sib) else None
            if pj and pj.get("name") == name:
                return sib
        return None

    @staticmethod
    def _cond(v, types=False):
        """Pick a target from an exports/imports condition object (default / node / import; types for .d.ts)."""
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            for k in (("types",) if types else ()) + ("node", "import", "default", "require"):
                if k in v:
                    got = Facts._cond(v[k], types)
                    if got:
                        return got
        if isinstance(v, list) and v:
            return Facts._cond(v[0], types)
        return None

    def _file(self, base):
        for c in (base, base + ".js", base + ".mjs", base + ".cjs", os.path.join(base, "index.js")):
            if os.path.isfile(c):
                return os.path.normpath(c)
        return None

    def resolve(self, from_path, spec, types=False):
        """(origin, file): origin 'local' (same package), 'package:<name>', or (UNKNOWN, None)."""
        if spec.startswith("."):
            f = self._file(os.path.join(os.path.dirname(from_path), spec))
            return ("local", f) if f else (UNKNOWN, None)
        if spec.startswith("#"):
            d, pj = self.own_package(from_path)
            tgt = self._cond(((pj or {}).get("imports") or {}).get(spec))
            f = self._file(os.path.join(d, tgt)) if d and tgt else None
            return ("local", f) if f else (UNKNOWN, None)
        if spec.startswith("node:") or spec in ("fs", "http", "https", "net", "tls", "crypto", "path", "os", "events",
                                                "stream", "buffer", "url", "util", "child_process", "dgram", "dns"):
            return ("package:" + spec.replace("node:", ""), None)
        parts = spec.split("/")
        name = "/".join(parts[:2]) if spec.startswith("@") else parts[0]
        sub = "./" + "/".join(parts[2 if spec.startswith("@") else 1:]) if len(parts) > (2 if spec.startswith("@") else 1) else "."
        d = self.package_dir(name, from_path)
        if not d:
            return ("package:" + name, None)
        pj = self.package_json(d) or {}
        tgt = None
        exp = pj.get("exports")
        if isinstance(exp, dict) and any(k.startswith(".") for k in exp):
            tgt = self._cond(exp.get(sub), types)
        elif sub == "." and exp is not None:
            tgt = self._cond(exp, types)
        if not tgt and sub == ".":
            tgt = (pj.get("types") or pj.get("typings")) if types else None
            tgt = tgt or pj.get("module") or pj.get("main") or "index.js"
        if not tgt and sub != ".":
            tgt = sub
        f = self._file(os.path.join(d, tgt)) if tgt else None
        if types and f and not f.endswith(".d.ts"):
            dt = re.sub(r"\.(m|c)?js$", ".d.ts", f)
            f = dt if os.path.isfile(dt) else f
        if types and not f and tgt and os.path.isfile(os.path.join(d, tgt)):
            f = os.path.normpath(os.path.join(d, tgt))
        return ("package:" + name, f)

    # ---------------------------------------------------------------- imports and exports of a JS module
    def imports(self, path):
        """{local name: (spec, imported name ('default' / '*' / name), line)} of the runtime imports of a file."""
        ls, out = self.lines(path) or [], {}
        text = "\n".join(_code(l) for l in ls)
        for m in re.finditer(r"^import\s+([^'\"]*?)\s+from\s+['\"]([^'\"]+)['\"]", text, re.M | re.S):
            what, spec = m.group(1).strip(), m.group(2)
            line = text[:m.start()].count("\n")
            dm = re.match(r"^([A-Za-z_$][\w$]*)\s*(?:,|$)", what)
            if dm:
                out[dm.group(1)] = (spec, "default", line)
            nm = re.search(r"\*\s+as\s+([A-Za-z_$][\w$]*)", what)
            if nm:
                out[nm.group(1)] = (spec, "*", line)
            bm = re.search(r"\{([^}]*)\}", what, re.S)
            if bm:
                for part in bm.group(1).split(","):
                    part = part.strip()
                    if not part:
                        continue
                    a = re.match(r"^([\w$]+)(?:\s+as\s+([\w$]+))?$", part)
                    if a:
                        out[a.group(2) or a.group(1)] = (spec, a.group(1), line)
        return out

    def typedef_imports(self, path):
        """{alias: (spec, name, line)} of `/** @typedef {import('spec').Name} Alias */` lines."""
        out = {}
        for i, l in enumerate(self.lines(path) or []):
            m = re.search(r"@typedef\s*\{import\(['\"]([^'\"]+)['\"]\)\.([\w$]+)(<[^}]*>)?\}\s*([\w$]+)", l)
            if m:
                out[m.group(4)] = (m.group(1), m.group(2), i)
        return out

    def local_typedefs(self, path):
        """{name: (line, type, [(prop, optional)])} of the typedefs a file defines itself (not import aliases)."""
        ls, out = self.lines(path) or [], {}
        for i, l in enumerate(ls):
            m = re.search(r"@typedef\s*(" + TYPE_EXPR + r")\s*([\w$]+)", l)
            if not m or "import(" in m.group(1):
                continue
            props = []
            for n in ls[i + 1:]:
                if n.strip().endswith("*/") or re.search(r"@typedef\b", n):
                    break
                p = re.match(r"^\s*\* @property\s*" + TYPE_EXPR + r"\s*(\[)?([\w$]+)", n)
                if p:
                    props.append((p.group(2), bool(p.group(1))))
            out[m.group(2)] = (i, m.group(1)[1:-1].strip(), props)
        for i, l in enumerate(ls):
            m = re.search(r"@callback\s+([\w$]+)", l)
            if m:
                out.setdefault(m.group(1), (i, "callback", []))
        return out

    def exports(self, path, depth=0):
        """{exported name: (file, name in that file, line in `path`)} of a JS module: runtime exports and, for typedef
        re-exports (`/** @typedef {import('x').A} B */`), the type name B. `export *` is followed."""
        key = (path, depth)
        if key in self._exp:
            return self._exp[key]
        self._exp[key] = {}
        ls, out = self.lines(path) or [], {}
        text = "\n".join(_code(l) for l in ls)
        for m in re.finditer(r"^export\s+\{([^}]*)\}\s*from\s*['\"]([^'\"]+)['\"]", text, re.M | re.S):
            line = text[:m.start()].count("\n")
            _, f = self.resolve(path, m.group(2))
            for part in m.group(1).split(","):
                a = re.match(r"^\s*([\w$]+)(?:\s+as\s+([\w$]+))?\s*$", part)
                if a:
                    out[a.group(2) or a.group(1)] = (f, a.group(1), line)
        for m in re.finditer(r"^export\s+\*\s+from\s*['\"]([^'\"]+)['\"]", text, re.M):
            _, f = self.resolve(path, m.group(1))
            if f and depth < 4:
                for k, v in self.exports(f, depth + 1).items():
                    out.setdefault(k, (v[0], v[1], text[:m.start()].count("\n")))
        imp = self.imports(path)
        for m in re.finditer(r"^export\s+\{([^}]*)\}\s*$", text, re.M | re.S):
            line = text[:m.start()].count("\n")
            for part in m.group(1).split(","):
                a = re.match(r"^\s*([\w$]+)(?:\s+as\s+([\w$]+))?\s*$", part)
                if a:
                    src = imp.get(a.group(1))
                    f = self.resolve(path, src[0])[1] if src else path
                    out[a.group(2) or a.group(1)] = (f, src[1] if src else a.group(1), line)
        for i, l in enumerate(ls):
            m = re.match(r"^export\s+(?:default\s+)?(?:abstract\s+)?(?:class|function\*?|async\s+function|const|let|var)\s+([\w$]+)", l)
            if m:
                out[m.group(1)] = (path, m.group(1), i)
            if re.match(r"^export\s+default\s+(?:class|function)", l):
                out["default"] = (path, m.group(1) if m else "default", i)
            m = re.match(r"^export\s+default\s+([\w$]+)\s*$", l.strip())
            if m:
                out["default"] = (path, m.group(1), i)
        for alias, (spec, name, line) in self.typedef_imports(path).items():
            _, f = self.resolve(path, spec)
            out.setdefault(alias, (f, name, line))
        self._exp[key] = out
        return out

    def type_exports(self, path):
        """Names a module exports as TYPES: its typedef aliases plus its own typedefs (an index.js exports both)."""
        return set(self.typedef_imports(path)) | set(self.local_typedefs(path))

    # ---------------------------------------------------------------- where a name comes from
    def origin_of_name(self, path, name, depth=0):
        """Where a name used in `path` is defined: ('local'|'package:<n>', file, name in that file) or None.
        Follows runtime imports, typedef imports and re-exports."""
        if depth > 6 or not path:
            return None
        ls = self.lines(path) or []
        if any(re.match(r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:class|function\*?|async\s+function)\s+" +
                        re.escape(name) + r"\b", l) for l in ls) or name in self.local_typedefs(path):
            return ("local", path, name)
        for table in (self.imports(path), self.typedef_imports(path)):
            if name in table:
                spec, real, _ = table[name]
                origin, f = self.resolve(path, spec)
                if not f:
                    return (origin, None, real) if origin != UNKNOWN else None
                if real == "*":
                    return (origin, f, "*")
                got = self.find_export(f, real, depth + 1)
                if not got:
                    return None
                o2, f2, n2 = got
                return (origin if origin != "local" else o2, f2, n2)
        return None

    def find_export(self, path, name, depth=0):
        """The definition behind export `name` of module `path`: (origin, file, name) (origin relative to `path`)."""
        if depth > 6:
            return None
        ls = self.lines(path) or []
        if name == "default":
            for l in ls:
                m = re.match(r"^export\s+default\s+(?:abstract\s+)?(?:class|function\*?|async\s+function)\s+([\w$]+)", l)
                if m:
                    return ("local", path, m.group(1))
                m = re.match(r"^export\s+default\s+([\w$]+)\s*$", l.strip())
                if m:
                    return self.origin_of_name(path, m.group(1), depth + 1)
        if any(re.match(r"^export\s+(?:default\s+)?(?:abstract\s+)?(?:class|function\*?|async\s+function|const|let|var)\s+" +
                        re.escape(name) + r"\b", l) for l in ls) or name in self.local_typedefs(path):
            return ("local", path, name)
        ex = self.exports(path).get(name)
        if ex and ex[0] and (ex[0] != path or ex[1] != name):
            got = self.find_export(ex[0], ex[1], depth + 1)
            if got:
                own = self._same_package(path, ex[0])
                return (got[0] if own else self._pkg_origin(ex[0]), got[1], got[2])
        if name in self.typedef_imports(path) or name in self.imports(path):
            return self.origin_of_name(path, name, depth + 1)
        return None

    def _same_package(self, a, b):
        return self.own_package(a)[0] == self.own_package(b)[0]

    def _pkg_origin(self, f):
        _, pj = self.own_package(f)
        return "package:" + (pj or {}).get("name", UNKNOWN)

    # ---------------------------------------------------------------- classes
    def class_at(self, path, name):
        """Line index of `class name` in a file, or None."""
        for i, l in enumerate(self.lines(path) or []):
            if re.match(r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+" + re.escape(name) + r"\b", l):
                return i
        return None

    def class_info(self, path, ci):
        ls = self.lines(path)
        m = re.match(r"^(?:export\s+)?(?:default\s+)?class\s+([\w$]+)(?:\s+extends\s+([\w$.]+))?", ls[ci])
        b = jsdoc_block_above(ls, ci)
        doc = "\n".join(ls[b[0]:b[1] + 1]) if b else ""
        return {"name": m.group(1), "extends": m.group(2), "implements": re.findall(r"@implements\s*\{([\w$]+)", doc),
                "tag": "interface" if "@interface" in doc else "abstract" if "@abstract" in doc else None}

    def find_class(self, path, name):
        """(file, class line) of the class `name` as seen from `path`, or None."""
        ci = self.class_at(path, name)
        if ci is not None:
            return path, ci
        o = self.origin_of_name(path, name) or self.find_export(path, name)   # an import, or a re-export (index.js)
        if o and o[1] and o[2] != "*":
            ci = self.class_at(o[1], o[2])
            if ci is not None:
                return o[1], ci
        return None

    def member_decl(self, path, ci, name):
        """Line index of member `name` (method, getter, static) in the class at ci, or None."""
        ls = self.lines(path)
        end = E.class_end(ls, ci)
        for j in range(ci + 1, end):
            if re.match(r"^  (?:static\s+)?(?:async\s+)?(?:get\s+|set\s+)?\*?" + re.escape(name) + r"\s*\(", ls[j]):
                return j
        return None

    def parent_def(self, path, ci, name):
        """The super-class definition of member `name` of the class at (path, ci): the nearest ancestor in the
        `extends` chain that defines it, else an `@implements` interface (and its `extends` chain).
        Returns {'cls', 'file', 'decl', 'doc' (lines), 'via'} / None (no ancestor defines it) / UNKNOWN (chain broken)."""
        info = self.class_info(path, ci)
        chain, cur, broken = [], (path, info), False
        for _ in range(8):
            f, inf = cur
            if not inf["extends"]:
                break
            got = self.find_class(f, inf["extends"])
            if not got:
                broken = True
                break
            cur = (got[0], self.class_info(got[0], got[1]))
            chain.append((got[0], got[1], cur[1]))
        for f, c, inf in chain:
            j = self.member_decl(f, c, name)
            if j is not None:
                return self._def(f, c, inf, j, "extends")
        if broken:
            return UNKNOWN
        # interfaces: the class's own @implements first, then its ancestors'
        for f, inf in [(path, info)] + [(f, inf) for f, _, inf in chain]:
            for iname in inf["implements"]:
                got = self.find_class(f, iname)
                if not got:
                    return UNKNOWN
                seen = 0
                while got and seen < 6:
                    seen += 1
                    ii = self.class_info(got[0], got[1])
                    j = self.member_decl(got[0], got[1], name)
                    if j is not None:
                        return self._def(got[0], got[1], ii, j, "implements")
                    if not ii["extends"]:
                        break
                    nxt = self.find_class(got[0], ii["extends"])
                    if not nxt:
                        return UNKNOWN
                    got = nxt
        return None

    def _def(self, f, c, inf, j, via):
        ls = self.lines(f)
        b = jsdoc_block_above(ls, j)
        return {"cls": inf["name"], "file": f, "decl": j, "doc": [l.strip() for l in ls[b[0]:b[1] + 1]] if b else [],
                "via": via, "tag": inf["tag"], "abstract": bool(b and "@abstract" in "\n".join(ls[b[0]:b[1] + 1]))}

    def error_chain(self, path, name):
        """[name, parent, ..., 'WdkError', 'Error'] of an error class as seen from `path`; None if unknown."""
        if name in BUILTIN_ERRORS:
            return [name] if name == "Error" else [name, "Error"]
        out, f, n = [name], path, name
        for _ in range(8):
            got = self.find_class(f, n)
            if not got:
                return None
            inf = self.class_info(got[0], got[1])
            if not inf["extends"]:
                return None
            out.append(inf["extends"])
            if inf["extends"] in BUILTIN_ERRORS:
                return out
            f, n = got[0], inf["extends"]
        return None

    # ---------------------------------------------------------------- .d.ts
    def dts_names(self, path, depth=0):
        """{name: (file, line)} of what a .d.ts file exports (interfaces, types, classes, re-exports; `export *` followed)."""
        key = (path, depth)
        if key in self._dts:
            return self._dts[key]
        self._dts[key] = {}
        ls, out = self.lines(path) or [], {}
        text = "\n".join(ls)
        for i, l in enumerate(ls):
            m = re.match(r"^\s*export\s+(?:declare\s+)?(?:default\s+)?(?:abstract\s+)?(?:interface|type|class|enum|const|function|namespace)\s+([\w$]+)", l)
            if m:
                out.setdefault(m.group(1), (path, i))
        for m in re.finditer(r"^\s*export\s+(?:type\s+)?\{([^}]*)\}(?:\s*from\s*['\"]([^'\"]+)['\"])?", text, re.M | re.S):
            line = text[:m.start()].count("\n")
            for part in m.group(1).split(","):
                a = re.match(r"^\s*(?:type\s+)?([\w$]+)(?:\s+as\s+([\w$]+))?\s*$", part)
                if a:
                    out.setdefault(a.group(2) or a.group(1), (path, line))
        for m in re.finditer(r"^\s*export\s+\*\s+from\s*['\"]([^'\"]+)['\"]", text, re.M):
            spec = m.group(1)
            base = os.path.join(os.path.dirname(path), spec) if spec.startswith(".") else None
            if base and depth < 6:
                base = re.sub(r"\.(m|c)?js$", "", base)
                for c in (base + ".d.ts", os.path.join(base, "index.d.ts"), base):
                    if os.path.isfile(c) and c.endswith(".d.ts"):
                        for k, v in self.dts_names(os.path.normpath(c), depth + 1).items():
                            out.setdefault(k, v)
                        break
        self._dts[key] = out
        return out

    def types_index(self):
        """Names the repo's public .d.ts entry points export (types/index.d.ts + package.json "exports" types), or None
        when types/index.d.ts is missing."""
        p = os.path.join(self.root, "types", "index.d.ts")
        if not (os.path.isfile(p) or p in self._files):
            return None
        out = set()
        for f in entry_points(self, types=True):
            out |= set(self.dts_names(f))
        return out

    def sdk_type(self, from_path, spec, name):
        """(file, kind, [field names]) of type `name` that package `spec` exports in its .d.ts, or None / UNKNOWN."""
        k = (spec, name, self.own_package(from_path)[0])
        if k in self._sdk:
            return self._sdk[k]
        origin, f = self.resolve(from_path, spec, types=True)
        if not f or not f.endswith(".d.ts"):
            self._sdk[k] = UNKNOWN
            return UNKNOWN
        got = self.dts_names(f).get(name)
        res = None
        if got:
            res = self._dts_fields(got[0], name)
        self._sdk[k] = res
        return res

    def _dts_fields(self, path, name):
        """(file, kind, fields) of an interface / object type alias / class in a .d.ts file (fields of `extends` not)."""
        ls = self.lines(path) or []
        for i, l in enumerate(ls):
            m = re.match(r"^\s*export\s+(?:declare\s+)?(?:abstract\s+)?(interface|type|class)\s+" + re.escape(name) + r"\b(.*)$", l)
            if not m:
                continue
            kind, rest = m.group(1), m.group(2)
            if kind == "type" and not re.search(r"=\s*\{\s*$", rest):
                return (path, "type", None)                     # a union / alias: no field list
            fields, depth = [], 0
            for n in ls[i:]:
                depth += n.count("{") - n.count("}")
                f = re.match(r"^\s*(?:readonly\s+)?([\w$]+)\??\s*[:(]", n)
                if f and depth == 1 and n is not ls[i]:
                    fields.append(f.group(1))
                if depth <= 0 and n is not ls[i]:
                    break
            return (path, kind, fields)
        return (path, "re-export", None)

    # ---------------------------------------------------------------- call graph: does WDK code touch I/O?
    IO_MARKERS = (r"\bfetch\s*\(", r"\bhttps?\.(?:request|get)\b", r"\bnew\s+WebSocket\b", r"\bnet\.(?:connect|createConnection)\b",
                  r"\btls\.connect\b", r"\bfs\.\w+", r"\bXMLHttpRequest\b", r"\.rpc\b", r"\bthis\._(?:provider|client|rpc|api|"
                  r"connection|electrum|socket|transport|sdk|indexer|bundler|paymaster|tonClient|tronWeb|aptos|spark\w*)\b",
                  r"\b(?:provider|client|rpc|connection|socket|transport)\.\w+\s*\(", r"\.send\s*\(", r"\.request\s*\(")
    IO_PACKAGES = {"http", "https", "net", "tls", "fs", "ws", "dgram", "dns", "child_process", "node-fetch", "axios",
                   "undici", "bare-fetch", "cross-fetch", "isomorphic-fetch"}
    PURE_GLOBALS = {"Math", "Number", "BigInt", "String", "Array", "Object", "JSON", "Buffer", "Uint8Array", "Boolean",
                    "TextEncoder", "TextDecoder", "Date", "Symbol", "Map", "Set", "parseInt", "parseFloat", "isNaN",
                    "Promise", "Error", "RegExp", "encodeURIComponent", "decodeURIComponent", "structuredClone"}

    def _function_body(self, path, name):
        """[lines] of a top-level function / exported const arrow / class `name` of a file, or None."""
        ls = self.lines(path) or []
        for i, l in enumerate(ls):
            if re.match(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+" + re.escape(name) + r"\b|class\s+" +
                        re.escape(name) + r"\b|(?:const|let)\s+" + re.escape(name) + r"\s*=)", l):
                if not re.search(r"[{(]\s*$|=>\s*$", _code(l).rstrip()) and not l.rstrip().endswith("{"):
                    return [l]                                   # a one-line declaration
                for k in range(i + 1, len(ls)):
                    if re.match(r"^[}\)]", ls[k]):
                        return ls[i:k + 1]
                return ls[i:]
        return None

    def touches_io(self, path, name, depth=0, seen=None):
        """'yes' / 'no' / UNKNOWN: whether export `name` of a WDK module `path` reaches I/O. 'yes' = a direct I/O
        marker or an I/O module, in it or in a WDK callee; 'no' = only built-ins and WDK code that is 'no' itself;
        any call into a package (whose effects we can't read) = UNKNOWN."""
        seen = seen or set()
        key = (path, name)
        if key in self._io:
            return self._io[key]
        if key in seen or depth > 5:
            return UNKNOWN
        seen.add(key)
        ls = self.lines(path)
        if ls is None:
            return UNKNOWN
        target = self.find_export(path, name) if name != "*" else ("local", path, "*")
        if not target or not target[1]:
            return UNKNOWN
        if target[0] != "local" or not self._same_package(path, target[1]):
            return UNKNOWN
        f, real = target[1], target[2]
        body = (self.lines(f) or []) if real == "*" else self._function_body(f, real)
        if body is None:
            return UNKNOWN
        code = "\n".join(_code(l) for l in body)
        imp = self.imports(f)
        verdict = "no"
        if any(re.search(m, code) for m in self.IO_MARKERS):
            verdict = "yes"
        else:
            for local, (spec, imported, _) in imp.items():
                if not re.search(r"(?<![\w$.])" + re.escape(local) + r"\b", code):
                    continue
                origin, g = self.resolve(f, spec)
                pkg = origin.split(":", 1)[1] if origin.startswith("package:") else None
                if pkg in self.IO_PACKAGES:
                    verdict = "yes"
                    break
                if origin != "local" or not g:
                    verdict = UNKNOWN
                    continue
                sub = self.touches_io(g, imported if imported != "default" else "default", depth + 1, seen)
                if sub == "yes":
                    verdict = "yes"
                    break
                if sub == UNKNOWN:
                    verdict = UNKNOWN
            if verdict == "no":
                # calls to same-file functions
                for m in set(re.findall(r"(?<![\w$.])([a-z_$][\w$]*)\s*\(", code)):
                    if m in ("if", "for", "while", "switch", "catch", "function", "return", "typeof", "await", "new",
                             real, "super", "require") or m in self.PURE_GLOBALS:
                        continue
                    if self._function_body(f, m):
                        sub = self.touches_io(f, m, depth + 1, seen) if m in self.exports(f) else self._local_io(f, m, depth, seen)
                        if sub == "yes":
                            verdict = "yes"
                            break
                        if sub == UNKNOWN:
                            verdict = UNKNOWN
                # globals that do I/O, or calls on unknown objects that may be clients
                if verdict == "no" and re.search(r"\b(?:globalThis|window|process)\.", code):
                    verdict = UNKNOWN
        self._io[key] = verdict
        return verdict

    def _local_io(self, f, name, depth, seen):
        body = self._function_body(f, name)
        if body is None:
            return UNKNOWN
        code = "\n".join(_code(l) for l in body)
        if any(re.search(m, code) for m in self.IO_MARKERS):
            return "yes"
        for local, (spec, imported, _) in self.imports(f).items():
            if re.search(r"(?<![\w$.])" + re.escape(local) + r"\b", code):
                return UNKNOWN
        return "no"

    # ---------------------------------------------------------------- virtual edits (plants edit other files too)
    def override(self, path, lines):
        """A copy of these facts in which `path` has other content (a plant that edits a fact source)."""
        g = Facts(self.root, self.fallback)
        g._files = dict(self._files)
        g._pkg = self._pkg
        g._files[path] = lines
        for name in ("_exp", "_cls", "_io", "_dts", "_sdk"):
            setattr(g, name, {k: v for k, v in getattr(self, name).items() if path not in (k if isinstance(k, tuple) else (k,))})
        return g

    def error_chain_any(self, paths, name):
        """error_chain from the first of several scopes that knows the name (the file, the super-class's file, the
        parent package's index)."""
        for p in paths:
            if p:
                ch = self.error_chain(p, name)
                if ch:
                    return ch
        for f in sorted(glob.glob(os.path.join(self.root, "src", "**", "*.js"), recursive=True)):   # the repo's own errors
            if self.class_at(f, name) is not None:
                return self.error_chain(f, name)
        return None


# ==================================================================== rendering (every phase-3 kind)
MAX_CHARS = 5500                      # as engine.PACK_MAX_CHARS: longer packs are left out / not reviewed


def render(p, disp):
    """FILE / LINES, the FACTS (unnumbered, written by this script), then the numbered code ('…' marks a gap)."""
    head = [f"FILE: {disp}", f"LINES: {p['nums'][0]}-{p['nums'][-1]}", "FACTS:"]
    head += [f"     | {l}" for l in p["facts"]]
    head.append("CODE:")
    body, prev = [], None
    for n, l in zip(p["nums"], p["lines"]):
        if prev is not None and n != prev + 1:
            body.append("   … |")
        body.append(f"{n:>4} | {l}")
        prev = n
    return "\n".join(head + body)


def _pack(kind, path, ls, idx, facts, **extra):
    idx = sorted(set(idx))
    p = {"kind": kind, "file": path, "nums": [i + 1 for i in idx], "lines": [ls[i] for i in idx], "facts": facts,
         "file_lines": ls, **extra}
    return p if len(render(p, path)) <= MAX_CHARS else None


def _dedent(doc):
    return [l.strip() if not l.strip().startswith("*") else " " + l.strip() for l in doc]


# ==================================================================== kind "contract": jsdoc R8, errors E1 E2 E4
# One class member (its JSDoc + declaration + body) with, as facts, the definition of the same member in its
# SUPER-CLASS (the nearest ancestor in the `extends` chain, else an `@implements` interface: errors skill, "Error
# contract") and the class chain of every error the code names. Members that no super-class defines get
# "SUPER-CLASS DEFINITION: none" (their own @throws are their contract; only E1's non-WdkError form and E2 apply).
# Members of a class whose chain can't be followed (a package that isn't installed) get no pack.
THROW_NEW = re.compile(r"\bthrow\s+new\s+([A-Z][\w$]*)\s*\(")


def _member_end(ls, j, ce):
    if re.search(r"\{\s*\}\s*$", ls[j]):
        return j
    return next((k for k in range(j + 1, ce) if re.match(r"^  \}\s*$", ls[k])), None)


def _doc_names(doc, tag):
    out = []
    for t, _ in tag_types("\n".join(doc), tag):
        out += [n.strip() for n in t.split("|") if re.match(r"^\s*[A-Z][\w$]*\s*$", n)]
    return out


def _full_block(doc):
    return len(doc) >= 3 or bool(doc and re.search(r"@(?:param|returns|throws)\b", doc[0]) and "*/" in doc[0] and len(doc[0]) > 40)


def contract_pack(fx, path, rel, ci, j):
    ls = fx.lines(path)
    m = E.MEMBER_DECL.match(ls[j])
    if not m or m.group(2) in ("constructor",) or m.group(2).startswith("#"):
        return None
    name, ce = m.group(2), E.class_end(ls, ci)
    end = _member_end(ls, j, ce)
    if end is None:
        return None
    b = jsdoc_block_above(ls, j)
    own = [l.strip() for l in ls[b[0]:b[1] + 1]] if b else []
    pd = fx.parent_def(path, ci, name)
    if pd == UNKNOWN:
        return None
    private = name.startswith("_") and not re.search(r"@protected\b", "\n".join(own + (pd["doc"] if pd else [])))
    if private or re.search(r"@private\b", "\n".join(own)):
        return None
    if pd is None and (m.group(1) or not own):
        return None                                   # a new getter / an undocumented new member: nothing to check
    facts = []
    if pd:
        facts.append(f"SUPER-CLASS DEFINITION: {pd['cls']}.{name} ({fx.rel(pd['file'])}, via {pd['via']})")
        facts += [f"  {l}" for l in _dedent(pd["doc"])] + ["  " + (fx.lines(pd["file"])[pd["decl"]].strip())]
    else:
        facts.append(f"SUPER-CLASS DEFINITION: none (no super-class defines `{name}`: its own @throws are its contract)")
    body = range(j + 1, end)
    names = []
    for k in body:
        names += THROW_NEW.findall(ls[k])
    names += _doc_names(own, "throws") + (_doc_names(pd["doc"], "throws") if pd else [])
    scopes = [path, pd["file"] if pd else None, fx.resolve(path, "@tetherto/wdk-wallet")[1]]
    chains = {}
    for n in dict.fromkeys(names):
        chains[n] = fx.error_chain_any(scopes, n)
    if chains:
        facts.append("ERROR CLASSES:")
        for n, ch in chains.items():
            if ch is None:
                facts.append(f"  {n}: unknown")
            elif "WdkError" in ch:
                facts.append(f"  {' extends '.join(ch[:ch.index('WdkError') + 1])}")
            else:
                facts.append(f"  {' extends '.join(ch)} (not a WdkError)")
    idx = [ci] + (list(range(b[0], b[1] + 1)) if b else []) + list(range(j, end + 1))
    return _pack("contract", rel, ls, idx, facts, ci=ci, decl=j, end=end, name=name, getter=bool(m.group(1)), doc=b,
                 parent=pd, chains=chains, own=own)


def contract_packs(fx, path, rel):
    ls, out = fx.lines(path) or [], []
    for ci, l in enumerate(ls):
        if not re.match(E.CLASS_DECL, l):
            continue
        for j in range(ci + 1, E.class_end(ls, ci)):
            if E.MEMBER_DECL.match(ls[j]):
                p = contract_pack(fx, path, rel, ci, j)
                if p:
                    out.append(p)
    return out


def _nested_lines(ls, j, end):
    """{line: True} for body lines inside a nested function (callbacks, arrow functions)."""
    q = {"file_lines": ls, "decl": j, "end": end}
    return E._nested(q)


def _try_lines(ls, j, end):
    """{line: 'try' | 'catch' | 'finally'}: the innermost try / catch / finally block a body line sits in."""
    out, stack = {}, []
    for k in range(j + 1, end):
        s = ls[k].strip()
        ind = len(E.indent(ls[k]))
        if s.startswith("}") and stack and ind == stack[-1][1]:
            stack.pop()
            if re.match(r"^\}\s*catch\b.*\{\s*$", s):
                stack.append(("catch", ind))
            elif re.match(r"^\}\s*finally\s*\{\s*$", s):
                stack.append(("finally", ind))
        if stack:
            out[k] = stack[-1][0]
        if re.match(r"^try\s*\{\s*$", s):
            stack.append(("try", ind))
    return out


def _catch_blocks(ls, j, end):
    """[(catch line, [statement lines], var)] of the body's catch blocks."""
    out = []
    for k in range(j + 1, end):
        m = re.match(r"^(\s*)\}\s*catch\s*(?:\(\s*([\w$]+)\s*\))?\s*\{\s*$", ls[k])
        if not m:
            continue
        ind = m.group(1)
        e = next((x for x in range(k + 1, end) if re.match(re.escape(ind) + r"\}", ls[x])), None)
        if e is None:
            continue
        out.append((k, list(range(k + 1, e)), m.group(2)))
    return out


def _contract_errors(p):
    return _doc_names(p["parent"]["doc"], "throws") if p["parent"] else []


def _in_contract(ch, contract):
    return any(x in contract for x in ch)


def contract_detect(p):
    """[(rule, line_1based, suggestion)], [undecidable reasons]."""
    ls, j, end, out, why = p["file_lines"], p["decl"], p["end"], [], []
    pd, own, chains = p["parent"], p["own"], p["chains"]
    nested, tries = _nested_lines(ls, j, end), _try_lines(ls, j, end)
    contract = _contract_errors(p)
    own_lines = list(range(p["doc"][0], p["doc"][1] + 1)) if p["doc"] else []
    throws = [(k, n) for k in range(j + 1, end) for n in THROW_NEW.findall(ls[k]) if not nested.get(k)]
    # ---- E1: only throw / declare errors of the super-class contract (exempt: NotImplementedError, AssertionError)
    if pd and contract:
        for k, n in throws:
            if n in SPECIAL_ERRORS:
                continue
            ch = chains.get(n)
            if ch is None:
                why.append(f"E1: the class chain of {n} is unknown")
                continue
            if not _in_contract(ch, contract):
                if tries.get(k) == "try":
                    why.append(f"E1: {n} is thrown inside a try block (its catch may translate it)")
                    continue
                out.append(("E1", k, ""))
        for k in own_lines:
            for t, _ in tag_types(ls[k], "throws"):
                for n in [x.strip() for x in t.split("|")]:
                    if n in SPECIAL_ERRORS or not re.match(r"^[A-Z][\w$]*$", n):
                        continue
                    ch = chains.get(n)
                    if ch is None:
                        why.append(f"E1: the class chain of {n} is unknown")
                    elif not _in_contract(ch, contract):
                        out.append(("E1", k, ""))
    else:
        if pd and not contract and any(n not in SPECIAL_ERRORS and n not in BUILTIN_ERRORS for _, n in throws):
            why.append("E1: the super-class definition declares no @throws (undocumented contract)")
        for k, n in throws:                                   # a non-WdkError is never a contract error
            if n in BUILTIN_ERRORS and tries.get(k) != "try":
                out.append(("E1", k, ""))
            elif n in BUILTIN_ERRORS:
                why.append(f"E1: {n} is thrown inside a try block")
        for k in own_lines:
            for t, _ in tag_types(ls[k], "throws"):
                if any(x.strip() in BUILTIN_ERRORS for x in t.split("|")):
                    out.append(("E1", k, ""))
    # ---- E4: an error the body throws, in the contract, missing from the member's own @throws
    if pd and contract and own and _full_block(own) and not re.search(r"@inheritdoc|@override", "\n".join(own)):
        own_t = set(_doc_names(own, "throws"))
        seen = set()
        for k, n in throws:
            ch = chains.get(n)
            if n in SPECIAL_ERRORS or ch is None or not _in_contract(ch, contract) or n in seen:
                continue
            if tries.get(k) == "try":
                continue
            if not any(x in own_t for x in ch):
                seen.add(n)
                sugg = next((l.strip() for l in pd["doc"] if re.search(r"@throws\s*\{[^}]*\b" + re.escape(n) + r"\b", l)), "")
                if not sugg:
                    anc = next((x for x in ch if x in contract), n)
                    sugg = next((l.strip() for l in pd["doc"] if re.search(r"@throws\s*\{[^}]*\b" + re.escape(anc) + r"\b", l)), "")
                out.append(("E4", k, sugg.replace("{" + next((x for x in ch if x in contract), n) + "}", "{" + n + "}", 1)))
    # ---- E2: a blanket catch around an awaited call turns every failure into one declared error
    for k, stmts, var in _catch_blocks(ls, j, end):
        if nested.get(k):
            continue
        code = [s for s in stmts if ls[s].strip() and not ls[s].strip().startswith("//")]
        if not code:
            continue
        first = ls[code[0]].strip()
        m = THROW_NEW.match(first)
        rest = "\n".join(ls[x] for x in code)
        if not m or any(re.match(r"^\s*(?:if|throw|return|const|let|var|await|for|while|switch|else)\b", ls[x]) for x in code[1:]) \
                or re.search(r"instanceof|isError|\.code\b|\.name\b|\.reason\b", rest):
            continue
        ch = chains.get(m.group(1))
        if ch is None or "WdkError" not in ch:
            continue
        tstart = next((x for x in range(k - 1, j, -1) if re.match(r"^\s*try\s*\{\s*$", ls[x])), None)
        if tstart is None or not any("await " in ls[x] for x in range(tstart + 1, k)):
            continue
        out.append(("E2", code[0], ""))
    # ---- R8: full JSDoc on overridden members (forms: no block, an @inheritdoc / @override one-liner, a tag of the
    #      super-class definition missing: @returns, or fewer @param than the member's own parameters)
    if pd and _full_block(pd["doc"]) and not p["getter"]:
        sig = len(E._params(ls[j]) or [])
        pp = re.findall(r"@param\s*" + TYPE_EXPR + r"\s*\[?([\w$]+)(?![.\w$])", "\n".join(pd["doc"]))
        op = re.findall(r"@param\s*" + TYPE_EXPR + r"\s*\[?([\w$]+)(?![.\w$])", "\n".join(own))
        if not own or len(own) == 1 and re.search(r"^/\*\*\s*@(?:inheritdoc|override)\b", own[0]):
            out.append(("R8", j, ""))
        elif len(own) == 1:
            why.append("R8: a one-line block that is not @inheritdoc")
        elif "@returns" in "\n".join(pd["doc"]) and "@returns" not in "\n".join(own):
            out.append(("R8", j, ""))
        elif len(op) < sig and len(pp) >= sig:
            out.append(("R8", j, ""))
    seen, uniq = set(), []
    for r, k, s in sorted(out, key=lambda f: (f[1], f[0])):
        if (k, r) not in seen and k not in {x[1] for x in uniq}:
            seen.add((k, r))
            uniq.append((r, k + 1, s))
    return uniq, why


# ---- contract plants: (new file lines, class line, member line, planted line (0-based), form); the pack is cut again
WDK_ERRORS = ("TimeoutError", "ProviderError", "TransactionError", "UnsupportedOperationError", "NoSuchElementError",
              "InvalidTokenError", "ValueError", "DisposalError", "ProviderRequiredError", "MaximumFeeExceededError")
ERROR_WHEN = {"TimeoutError": "If the operation times out.", "ProviderError": "If the provider fails to respond.",
              "TransactionError": "If the transaction fails with an error.",
              "UnsupportedOperationError": "If the operation is not supported.",
              "NoSuchElementError": "If no element has been found.", "InvalidTokenError": "If the token is not valid.",
              "ValueError": "If the options are not valid.", "DisposalError": "If the object has been disposed.",
              "ProviderRequiredError": "If the method requires a provider.",
              "MaximumFeeExceededError": "If the cost exceeds the maximum fee.", "Error": "If the request fails."}


def _shift(new, old_ci, old_j, at, n):
    """Class/member line after inserting n lines (negative: deleting) at index `at`."""
    return (old_ci + n if old_ci >= at else old_ci), (old_j + n if old_j >= at else old_j)


def _throws_tag_range(ls, k, end_doc):
    """[k, e]: a @throws (or any) tag line and its continuation lines."""
    e = k
    while e + 1 < end_doc and re.match(r"^\s*\*\s+(?!@)\S", ls[e + 1]) and not ls[e + 1].strip().startswith("*/"):
        e += 1
    return k, e


def _wdk_import(ls, names):
    """The file with `names` added to its `import { ... } from '@tetherto/wdk-wallet'` line (None: no such line)."""
    for i, l in enumerate(ls):
        m = re.match(r"^import\s*\{([^}]*)\}\s*from\s*'@tetherto/wdk-wallet(?:/protocols)?'\s*$", l)
        if m:
            have = [x.strip() for x in m.group(1).split(",") if x.strip()]
            add = [n for n in names if n not in have]
            if not add:
                return list(ls)
            new = list(ls)
            new[i] = l.replace("{" + m.group(1) + "}", "{ " + ", ".join(sorted(have + add)) + " }")
            return new
    return None


def contract_plants(p, salt="", allow_real=False):
    ls, ci, j, end, out = p["file_lines"], p["ci"], p["decl"], p["end"], []
    pd, own = p["parent"], p["own"]
    fs, why = contract_detect(p)
    if why or fs and not allow_real:
        return out                                           # plant only into clean (held-out: decidable) members
    contract = _contract_errors(p)
    nested, tries = _nested_lines(ls, j, end), _try_lines(ls, j, end)
    doc = p["doc"]
    # R8: an override's full JSDoc dropped / replaced by @inheritdoc / its @returns dropped
    if pd and _full_block(pd["doc"]) and not p["getter"] and doc and _full_block(own) and not p["name"].startswith("_"):
        ind = E.indent(ls[j])
        new = ls[:doc[0]] + ls[doc[1] + 1:]
        n = doc[1] - doc[0] + 1
        out.append((new, ci, j - n, j - n, "R8", "drop-doc"))
        new = ls[:doc[0]] + [ind + "/** @inheritdoc */"] + ls[doc[1] + 1:]
        out.append((new, ci, j - n + 1, j - n + 1, "R8", "inheritdoc"))
        r = next((k for k in range(doc[0], doc[1]) if re.match(r"^\s*\* @returns\b", ls[k])), None)
        if r is not None and "@returns" in "\n".join(pd["doc"]):
            a, b = _throws_tag_range(ls, r, doc[1])
            new = ls[:a] + ls[b + 1:]
            out.append((new, ci, j - (b - a + 1), j - (b - a + 1), "R8", "drop-returns"))
    if not (pd and contract) or "Error" in contract:
        return out                                           # (a contract that declares `Error` admits every error)
    own_ops = [x for x in contract if x in _doc_names(own, "throws")]
    # E1: a declared error thrown as a generic Error / as a WDK error outside the contract; a @throws tag widened
    direct = [(k, n) for k in range(j + 1, end) for n in THROW_NEW.findall(ls[k])
              if not nested.get(k) and tries.get(k) != "try" and n not in SPECIAL_ERRORS]
    if direct:
        k, n = direct[0]
        out.append((E.replace(ls, k, re.sub(r"\bthrow\s+new\s+" + n + r"\b", "throw new Error", ls[k], 1)), ci, j, k, "E1",
                    "generic-error"))
        others = [x for x in WDK_ERRORS if x not in contract and x not in p["chains"]
                  and not _in_contract(p["chains"].get(n) or [n], [x])]
        if others:
            y = E.choose([ls[k]], others, "e1y" + salt)
            new = _wdk_import(ls, [y])
            if new:
                new[k] = re.sub(r"\bthrow\s+new\s+" + n + r"\b", "throw new " + y, new[k], 1)
                out.append((new, ci, j, k, "E1", "undeclared-wdk-error"))
    if doc and _full_block(own):
        cands = [x for x in WDK_ERRORS if x not in contract and x not in p["chains"]] + ["Error"]
        y = E.choose([ls[j]], cands, "e1t" + salt)
        last = max([k for k in range(doc[0], doc[1]) if re.match(r"^\s*\* @(?:throws|returns|param)\b", ls[k])] or [None],
                   key=lambda x: -1 if x is None else x)
        if last is not None:
            a, b = _throws_tag_range(ls, last, doc[1])
            star = re.match(r"^(\s*\*)", ls[last]).group(1)
            new = ls[:b + 1] + [f"{star} @throws {{{y}}} {ERROR_WHEN[y]}"] + ls[b + 1:]
            if y != "Error":
                new = _wdk_import(new, [y])
            if new:
                d = len(new) - len(ls)
                out.append((new, ci + (d - 1 if ci > b else 0), j + d, b + 1 + (d - 1), "E1", "widen-tag"))
        # E4: the @throws tag of an error the body throws (in the contract) dropped
        for k, n in direct:
            ch = p["chains"].get(n)
            if not ch or not _in_contract(ch, contract):
                continue
            tags = [x for x in range(doc[0], doc[1]) if re.search(r"@throws\s*\{[^}]*\b" + re.escape(n) + r"\b", ls[x])]
            if len(tags) != 1:
                continue
            a, b = _throws_tag_range(ls, tags[0], doc[1])
            new = ls[:a] + ls[b + 1:]
            d = b - a + 1
            out.append((new, ci, j - d, k - d, "E4", "drop-throws"))
            break
    # E2: an awaited single-line statement wrapped in a blanket catch that converts every failure into a contract error
    ops = [x for x in own_ops if x in ("ProviderError", "TransactionError", "TransferError", "SwapError", "BridgeError",
                                        "SupplyError", "WithdrawError", "BorrowError", "RepayError", "SwidgeError",
                                        "SdaError", "BuyError", "SellError")]
    if ops:
        for k in range(j + 1, end):
            l = ls[k]
            if nested.get(k) or tries.get(k) or len(E.indent(l)) != len(E.indent(ls[j])) + 2:
                continue
            if re.match(r"^\s*(?:return\s+await|const\s+[\w$]+\s*=\s*await|await)\s+[\w$.]+\(.*\)\s*$", l) and l.count("(") == l.count(")"):
                ind = E.indent(l)
                x = E.choose([l], ops, "e2" + salt)
                var = E.choose([l], ["error", "err", "error"], "e2v" + salt)
                form = E.choose([l], ["message", "cause"], "e2f" + salt)
                thr = f"throw new {x}({var}.message)" if form == "message" else \
                    f"throw new {x}('The request failed.', {{ cause: {var} }})"
                body = [ind + "try {", ind + "  " + l.strip(), ind + f"}} catch ({var}) {{", ind + "  " + thr, ind + "}"]
                if l.strip().startswith("const"):
                    vname = re.match(r"^\s*const\s+([\w$]+)", l).group(1)
                    body = [ind + f"let {vname}", ind + "try {", ind + "  " + l.strip().replace("const ", "", 1),
                            ind + f"}} catch ({var}) {{", ind + "  " + thr, ind + "}"]
                new = ls[:k] + body + ls[k + 1:]
                out.append((new, ci, j, k + len(body) - 2, "E2", "blanket-catch"))
                break
    return out


def contract_negatives(p, salt=""):
    """Clean look-alikes: (new lines, ci, j, form, rule)."""
    ls, ci, j, end, out = p["file_lines"], p["ci"], p["decl"], p["end"], []
    pd, own, doc = p["parent"], p["own"], p["doc"]
    fs, why = contract_detect(p)
    if fs or why or not pd:
        return out
    contract = _contract_errors(p)
    nested, tries = _nested_lines(ls, j, end), _try_lines(ls, j, end)
    # R8: the member's block replaced by a copy of the super-class block, its description extended
    if _full_block(pd["doc"]) and doc and not p["getter"] and not p["name"].startswith("_") and pd["doc"][0] == "/**":
        star = " " * (len(E.indent(ls[j]))) + " *"
        copied = [E.indent(ls[j]) + "/**"]
        added = False
        for l in pd["doc"][1:]:
            t = l.strip()
            if t == "*/":
                copied.append(star[:-1] + "*/")
                continue
            line = star + t[1:] if t.startswith("*") else star + " " + t
            if not added and t.strip("* ").strip() and not t.lstrip("* ").startswith("@"):
                line = line.rstrip() + " " + E.choose([ls[j]], ["This implementation works on its own blockchain.",
                                                                 "This implementation is specific to the module.",
                                                                 "The result follows the module's own conventions."], "r8n" + salt)
                added = True
            copied.append(line)
        if len(copied) >= 3:
            new = ls[:doc[0]] + copied + ls[doc[1] + 1:]
            d = len(copied) - (doc[1] - doc[0] + 1)
            out.append((new, ci, j + d, "copied-parent-doc", "R8"))
    if contract:
        # E1: a declared error replaced by AssertionError (exempt: signals a bug, never part of a contract)
        direct = [(k, n) for k in range(j + 1, end) for n in THROW_NEW.findall(ls[k])
                  if not nested.get(k) and tries.get(k) != "try" and n not in SPECIAL_ERRORS]
        # E2: the same wrapped call, with a selective catch that re-throws what it doesn't match
        ops = [x for x in contract if x in _doc_names(own, "throws") and x in ("ProviderError", "TransactionError",
                                                                                "TransferError", "SwapError")]
        for k in range(j + 1, end):
            l = ls[k]
            if not ops or nested.get(k) or tries.get(k) or len(E.indent(l)) != len(E.indent(ls[j])) + 2:
                continue
            if re.match(r"^\s*(?:return\s+await|await)\s+[\w$.]+\(.*\)\s*$", l) and l.count("(") == l.count(")"):
                ind = E.indent(l)
                x = E.choose([l], ops, "e2" + salt)
                body = [ind + "try {", ind + "  " + l.strip(), ind + "} catch (error) {",
                        ind + "  if (error.code === 'TIMEOUT') {",
                        ind + f"    throw new {x}('The request timed out.', {{ cause: error }})", ind + "  }", "",
                        ind + "  throw error", ind + "}"]
                if x in ("ProviderError", "TransactionError", "TransferError", "SwapError"):
                    body[4] = ind + f"    throw new {x}('The request timed out.', {{ reason: 'REQUEST_TIMEOUT', cause: error }})"
                out.append((ls[:k] + body + ls[k + 1:], ci, j, "selective-catch", "E2"))
                break
    return out


# ==================================================================== kind "imports": jsdoc R10, R24
# The import header of a src/ file (runtime `import` statements and one-line `@typedef {import(...)}` aliases,
# numbered) with one fact line per name: where it really comes from, how often the rest of the file uses it, and which
# other files of the repo import it from this file. index.js files are re-export modules and get no pack.
IMPORTS_PER_PACK = 12


def _uses(ls, name, skip):
    pat = re.compile(r"(?<![\w$.'\"/-])" + re.escape(name) + r"(?![\w$])")
    code = doc = 0
    for i, l in enumerate(ls):
        if i in skip or not pat.search(l):
            continue
        s = l.strip()
        if s.startswith(("*", "/**", "//")):
            doc += 1
        else:
            code += 1
    return code, doc


def _doc_type_uses(ls, name, skip):
    pat = re.compile(r"\{[^{}]*(?<![\w$.])" + re.escape(name) + r"(?![\w$])[^{}]*\}")
    return sum(1 for i, l in enumerate(ls) if i not in skip and l.strip().startswith(("*", "/**")) and pat.search(l))


def _relspec(from_path, to_path):
    r = os.path.relpath(to_path, os.path.dirname(from_path))
    return r if r.startswith(".") else "./" + r


def importers(fx, path, name):
    """Files of the repo (src/**, index.js) that import `name` from `path` (typedef alias or runtime import)."""
    out = []
    files = sorted(glob.glob(os.path.join(fx.root, "src", "**", "*.js"), recursive=True)) + [os.path.join(fx.root, "index.js")]
    for g in files:
        if os.path.normpath(g) == os.path.normpath(path) or not os.path.isfile(g) and g not in fx._files:
            continue
        for table in (fx.typedef_imports(g), fx.imports(g)):
            for spec, n, _ in table.values():
                if n == name and spec.startswith((".", "#")) and fx.resolve(g, spec)[1] == os.path.normpath(path):
                    out.append(fx.rel(g))
    return sorted(set(out))


def import_entries(fx, path):
    """[(first line, last line, kind, local name, spec, imported name)] of the file's import header."""
    ls, out = fx.lines(path) or [], []
    ti = fx.typedef_imports(path)
    for alias, (spec, name, i) in ti.items():
        if ls[i].strip().startswith("/**") and ls[i].strip().endswith("*/"):
            out.append((i, i, "typedef", alias, spec, name))
    k = 0
    while k < len(ls):
        if re.match(r"^import\s", ls[k]):
            e = k
            while e < len(ls) and not re.search(r"from\s*['\"][^'\"]+['\"]|^import\s+['\"]", ls[e]):
                e += 1
            if e >= len(ls):
                break
            for local, (spec, imp, line) in fx.imports(path).items():
                if k <= line <= e or line == k:
                    out.append((k, e, "import", local, spec, imp))
            k = e + 1
        else:
            k += 1
    return sorted(out)


def _origin_fact(fx, path, spec, name):
    """(text, resolved): where a name imported from `spec` really comes from."""
    origin, f = fx.resolve(path, spec)
    if origin.startswith("package:"):
        return f"package {origin.split(':', 1)[1]}", True
    if not f:
        return "unknown", False
    tf = fx.rel(f)
    if name in fx.local_typedefs(f) or fx.class_at(f, name) is not None or \
            any(re.match(r"^export\s+(?:default\s+)?(?:const|let|function|async\s+function|class)\s+" + re.escape(name) + r"\b", l)
                for l in fx.lines(f) or []):
        txt = f"{tf} defines it"
        if os.path.basename(f) != "index.js":
            idx = os.path.join(os.path.dirname(f), "index.js")
            if os.path.isfile(idx) or idx in fx._files:
                has = name in fx.exports(idx) or name in fx.type_exports(idx) or \
                    any(v[0] == f and v[1] == name for v in fx.exports(idx).values())
                txt += f"; its folder's index {fx.rel(idx)} " + ("exports it" if has else "does not export it")
        return txt, True
    if name == "default":
        got = fx.find_export(f, "default")
        return (f"{tf} defines it (default export)", True) if got else ("unknown", False)
    t2 = fx.typedef_imports(f).get(name)
    if t2:
        o2, f2 = fx.resolve(f, t2[0])
        if o2.startswith("package:"):
            return f"{tf} only re-exports it from package {o2.split(':', 1)[1]} ('{t2[0]}', as {t2[1]})", True
        if f2:
            return f"{tf} re-exports it from {fx.rel(f2)}", True
        return "unknown", False
    ex = fx.exports(f).get(name)
    if ex and ex[0]:
        o2 = "local" if fx._same_package(f, ex[0]) else fx._pkg_origin(ex[0])
        if o2.startswith("package:"):
            return f"{tf} only re-exports it from package {o2.split(':', 1)[1]}", True
        return f"{tf} re-exports it from {fx.rel(ex[0])}", True
    return "unknown", False


def imports_packs(fx, path, rel):
    ls = fx.lines(path) or []
    if os.path.basename(path) == "index.js":
        return []
    ents = import_entries(fx, path)
    if not ents:
        return []
    header = {i for a, b, *_ in ents for i in range(a, b + 1)}
    groups, cur = [], []
    for e in ents:
        if cur and (len(cur) >= IMPORTS_PER_PACK and e[0] != cur[-1][0]):
            groups.append(cur)
            cur = []
        cur.append(e)
    groups.append(cur)
    out = []
    for g in groups:
        facts, info, idx = [], [], set()
        for a, b, kind, local, spec, imp in g:
            idx |= set(range(a, b + 1))
            if a > 0 and ls[a - 1].strip().startswith("// eslint-disable"):
                idx.add(a - 1)
            code, doc = _uses(ls, local, header)
            if kind == "typedef":
                src, ok = _origin_fact(fx, path, spec, imp)
                imps = importers(fx, path, local)
                facts.append(f"{local} (@typedef import from '{spec}'): {src}; used on {code + doc} other line(s) of this file; "
                             f"imported from this file by: {', '.join(imps) if imps else 'no other file'}")
                info.append({"line": a, "kind": kind, "local": local, "spec": spec, "name": imp, "src": src, "resolved": ok,
                             "uses": code + doc, "importers": imps})
            else:
                dt = _doc_type_uses(ls, local, header)
                src, ok = _origin_fact(fx, path, spec, imp)
                facts.append(f"{local} (runtime import from '{spec}'): {src}; used on {code} code line(s), "
                             f"in {dt} JSDoc type(s)")
                info.append({"line": a, "last": b, "kind": kind, "local": local, "spec": spec, "name": imp, "src": src,
                             "resolved": ok, "code": code, "doctypes": dt})
        p = _pack("imports", rel, ls, idx, facts, info=info, abspath=path, rel=rel)
        if p:
            out.append(p)
    return out


def imports_detect(p):
    ls, out, why = p["file_lines"], [], []
    for e in p["info"]:
        k = e["line"]
        if e["kind"] == "typedef":
            if e["uses"] == 0 and not e["importers"]:
                out.append(("R24", k, ""))
                continue
            if not e["spec"].startswith((".", "#")):
                continue
            if not e["resolved"]:
                why.append(f"R10: where {e['local']} comes from is unknown")
                continue
            m = re.match(r"^(.*?) only re-exports it from package (\S+) \('([^']+)', as ([\w$]+)\)", e["src"])
            if m:
                out.append(("R10", k, re.sub(r"import\((['\"])" + re.escape(e["spec"]) + r"\1\)\." + re.escape(e["name"]) + r"\b",
                                             f"import('{m.group(3)}').{m.group(4)}", ls[k], 1)))
                continue
            m = re.match(r"^(\S+) defines it; its folder's index (\S+) exports it$", e["src"])
            if m and os.path.dirname(m.group(1)) != os.path.dirname(p["rel"]):
                # (a file inside that folder may import its sibling directly)
                spec_new = _relspec(os.path.join("/r", p["rel"]), os.path.join("/r", m.group(2)))
                out.append(("R10", k, re.sub(r"import\((['\"])" + re.escape(e["spec"]) + r"\1\)", lambda q: f"import({q.group(1)}{spec_new}{q.group(1)})", ls[k], 1)))
        else:
            if e["code"] == 0 and e["doctypes"] > 0 and e["spec"].startswith((".", "#")) and e["resolved"]:
                n = "default" if e["name"] == "default" else e["name"]
                out.append(("R10", k, f"/** @typedef {{import('{e['spec']}').{n}}} {e['local']} */"))
    seen, uniq = set(), []
    for r, k, s in sorted(out, key=lambda f: f[1]):
        if k not in seen:
            seen.add(k)
            uniq.append((r, k + 1, s))
    return uniq, why


def _repo_files(fx):
    return sorted(glob.glob(os.path.join(fx.root, "src", "**", "*.js"), recursive=True))


def imports_plants(fx, path, salt=""):
    """[(facts with the edited file(s), planted line (0-based), rule, form)]: R24 an unused alias added; R10 a local type
    imported from its defining file instead of its folder index, an SDK type imported through a local re-exporting
    file, a type-only runtime import."""
    ls, out = fx.lines(path), []
    ti = fx.typedef_imports(path)
    header = {i for a, b, *_ in import_entries(fx, path) for i in range(a, b + 1)}
    last = max([i for _, _, i in ti.values()] or [None], key=lambda x: -1 if x is None else x)
    # R24: a typedef import (copied from a file of the same folder, so the path stays valid) the file never uses
    if last is not None:
        cands = []
        for g in _repo_files(fx):
            if os.path.dirname(g) != os.path.dirname(path) or g == path or os.path.basename(g) == "index.js":
                continue
            for alias, (spec, name, i) in fx.typedef_imports(g).items():
                if alias not in ti and _uses(ls, alias, set())[0] + _uses(ls, alias, set())[1] == 0 \
                        and fx.lines(g)[i].strip().startswith("/**") and fx.lines(g)[i].strip().endswith("*/") \
                        and fx.resolve(path, spec)[0] != UNKNOWN:
                    cands.append(fx.lines(g)[i].strip())
        if cands:
            line = E.choose([ls[last]], sorted(set(cands)), "r24" + salt)
            new = ls[:last + 1] + [line] + ls[last + 1:]
            out.append((fx.override(path, new), last + 1, "R24", "add-unused"))
    for alias, (spec, name, i) in ti.items():
        if i not in header or _uses(ls, alias, header) == (0, 0):
            continue
        origin, f = fx.resolve(path, spec)
        # R10: a folder-index import pointed at the defining file
        if origin == "local" and f and os.path.basename(f) == "index.js" and os.path.dirname(f) != os.path.dirname(path):
            got = fx.find_export(f, name)
            if got and got[0] == "local" and got[1] and got[1] != f and os.path.dirname(got[1]) == os.path.dirname(f):
                new = E.replace(ls, i, re.sub(r"import\((['\"])" + re.escape(spec) + r"\1\)",
                                              lambda q: f"import({q.group(1)}{_relspec(path, got[1])}{q.group(1)})", ls[i], 1))
                out.append((fx.override(path, new), i, "R10", "index-to-file"))
        # R10: an SDK type imported through a local file that re-exports the same alias from the same package
        if origin.startswith("package:"):
            for g in _repo_files(fx):
                if g == path or os.path.basename(g) == "index.js":
                    continue
                t2 = fx.typedef_imports(g).get(alias)
                if t2 and t2[0] == spec and t2[1] == name:
                    new = E.replace(ls, i, re.sub(r"import\((['\"])" + re.escape(spec) + r"\1\)\." + re.escape(name) + r"\b",
                                                  lambda q: f"import({q.group(1)}{_relspec(path, g)}{q.group(1)}).{alias}", ls[i], 1))
                    out.append((fx.override(path, new), i, "R10", "sdk-via-local"))
                    break
        # R10: a type-only runtime import of a local class
        if origin == "local" and f and _uses(ls, alias, header)[0] == 0:
            got = fx.find_export(f, name)
            if got and got[1] and fx.class_at(got[1], got[2]) is not None:
                if name == "default":
                    imp = f"import {alias} from '{spec}'"
                elif name == alias:
                    imp = f"import {{ {alias} }} from '{spec}'"
                else:
                    imp = f"import {{ {name} as {alias} }} from '{spec}'"
                first_imp = next((k for k in range(len(ls)) if re.match(r"^import\s", ls[k])), None)
                if first_imp is None:
                    continue
                new = ls[:i] + ls[i + 1:]
                new = new[:first_imp] + ["// eslint-disable-next-line no-unused-vars", imp] + new[first_imp:]
                out.append((fx.override(path, new), first_imp + 1, "R10", "runtime-import"))
    return out


def imports_negatives(fx, path, salt=""):
    """R24 look-alike: an alias the file never uses, but another file (index.js) imports it from this file."""
    ls, out = fx.lines(path), []
    ti = fx.typedef_imports(path)
    idx = os.path.join(fx.root, "index.js")
    if not ti or not os.path.isfile(idx) or os.path.basename(path) == "index.js":
        return out
    for got in imports_plants(fx, path, salt):
        g, line, rule, form = got
        if rule != "R24":
            continue
        new_ls = g.lines(path)
        m = re.search(r"@typedef\s*\{import\((['\"])([^'\"]+)\1\)\.([\w$]+)\}\s*([\w$]+)", new_ls[line])
        if not m:
            continue
        il = list(g.lines(idx))
        k = max([n for n, l in enumerate(il) if "@typedef" in l and "import(" in l] or [0])
        spec = _relspec(idx, path)
        il = il[:k + 1] + [f"/** @typedef {{import('{spec}').{m.group(4)}}} {m.group(4)} */"] + il[k + 1:]
        out.append((g.override(idx, il), line, "R24", "re-exported-by-index"))
    return out


# ==================================================================== kind "dtspair": jsdoc R23 (.d.ts matches the runtime types)
# One member declaration of a hand-maintained .d.ts (types/src/<path>.d.ts, numbered, with its class line) and, as
# facts, the JSDoc type tags + declaration of the JS member it declares (src/<path>.js). The JSDoc of the JS source is
# the runtime contract. Exact: the primitive types (number, bigint, string, boolean, null, undefined) of a parameter
# or the return type differ, or the parameter count differs. Types that differ in another way (a renamed typedef, an
# inline type) are undecidable; types equal after normalisation are clean.
DTS_MEMBER = re.compile(r"^(\s+)(?:(?:public|protected|private)\s+)?(static\s+)?(?:readonly\s+)?(get\s+)?([\w$]+)(\??)\((.*)\)(?::\s*(.+?))?;\s*$")
DTS_CLASS = re.compile(r"^export\s+(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:class|interface)\s+([\w$]+)")
PRIMS = ("number", "bigint", "string", "boolean", "null", "undefined")


def _split_top(s, sep=","):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<({[":
            depth += 1
        elif ch in ">)}]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


def ts_norm(t):
    """A type expression normalised for comparison (JSDoc and TypeScript spellings made equal)."""
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t).replace("'", '"')
    t = re.sub(r"\bimport\(\"[^\"]+\"\)\.", "", t)
    t = re.sub(r"\bArray<([\w$.]+)>", r"\1[]", t)
    t = re.sub(r"^\*$|^Object$", "any", t)
    t = re.sub(r"\bfunction\b", "Function", t)
    parts = _split_top(t, "|")
    if len(parts) > 1:
        t = " | ".join(sorted(ts_norm(p) for p in parts))
    m = re.match(r"^(Promise|Partial|Readonly|Omit|Pick|Record)<(.*)>$", t)
    if m:
        t = f"{m.group(1)}<{', '.join(ts_norm(x) for x in _split_top(m.group(2)))}>"
    return t.replace("( ", "(").replace(" )", ")")


def prims(t):
    return {p for p in PRIMS if re.search(r"(?<![\w$.\"])" + p + r"(?![\w$\"])", t or "")}


def _dts_source(fx, dpath):
    """The JS file a types/src/**.d.ts file declares."""
    r = os.path.relpath(dpath, os.path.join(fx.root, "types"))
    js = os.path.join(fx.root, re.sub(r"\.d\.ts$", ".js", r))
    return js if os.path.isfile(js) or js in fx._files else None


def _js_member(fx, js, cls, name, static, getter):
    ci = fx.class_at(js, cls)
    if ci is None:
        return None
    ls = fx.lines(js)
    hits = [j for j in range(ci + 1, E.class_end(ls, ci))
            if re.match(r"^  " + ("static\\s+" if static else "(?!static\\s)") + r"(?:async\s+)?" + ("get\\s+" if getter else "(?!get\\s)") +
                        r"\*?" + re.escape(name) + r"\s*\(", ls[j])]
    return hits[0] if len(hits) == 1 else None


def dtspair_packs(fx, dpath, rel):
    ls = fx.lines(dpath) or []
    js = _dts_source(fx, dpath)
    if not js:
        return []
    out, cls, ci = [], None, None
    counts = collections_counter([(m.group(2) or "", m.group(3) or "", m.group(4)) for m in (DTS_MEMBER.match(l) for l in ls) if m])
    for i, l in enumerate(ls):
        m = DTS_CLASS.match(l)
        if m:
            cls, ci = m.group(1), i
            continue
        m = DTS_MEMBER.match(l)
        if not m or cls is None or m.group(1) != "    " or m.group(4) == "constructor":
            continue
        static, getter, name = bool(m.group(2)), bool(m.group(3)), m.group(4)
        if counts[(m.group(2) or "", m.group(3) or "", name)] > 1:
            continue                                         # overloads: not paired
        j = _js_member(fx, js, cls, name, static, getter)
        if j is None:
            continue
        jl = fx.lines(js)
        b = jsdoc_block_above(jl, j)
        if not b:
            continue
        doc = jl[b[0]:b[1] + 1]
        if any("@overload" in x for x in jl[max(0, b[0] - 40):b[1] + 1]):
            continue                                         # overloaded JS members: not paired
        tags = [x.strip().lstrip("/").lstrip("*").strip().rstrip("*/").strip() for x in doc
                if re.search(r"@(?:param|returns|type)\s*\{", x)]
        facts = [f"JS SOURCE: {fx.rel(js)}:{j + 1} (the runtime types)"] + [f"  {t[:220]}" for t in tags] + [f"  {jl[j].strip()}"]
        p = _pack("dtspair", rel, ls, [ci, i], facts, decl=i, js=js, js_decl=j, doc=doc, name=name, getter=getter,
                  static=static, js_line=jl[j])
        if p:
            out.append(p)
    return out


def collections_counter(items):
    import collections as _c
    return _c.Counter(items)


def _dts_sig(line):
    m = DTS_MEMBER.match(line)
    params = []
    for x in _split_top(m.group(6)):
        pm = re.match(r"^(\.\.\.)?([\w$]+|\{.*\}|\[.*\])(\?)?(?::\s*(.*))?$", x)
        if not pm:
            return None
        params.append((pm.group(2), bool(pm.group(3)), pm.group(4) or "any"))
    return params, (m.group(7) or "").strip()


def _js_sig(doc, getter):
    text = "\n".join(doc)
    ps = [(m.group(3), bool(m.group(2)), m.group(1)[1:-1].strip())
          for m in re.finditer(r"@param\s*(" + TYPE_EXPR + r")\s*(\[)?([\w$]+)(?![.\w$])", text)]
    r = re.search(r"@(?:returns|type)\s*(" + TYPE_EXPR + ")", text)
    return ps, (r.group(1)[1:-1].strip() if r else None)


def dtspair_detect(p):
    ls, out, why = p["file_lines"], [], []
    sig = _dts_sig(ls[p["decl"]])
    if not sig:
        return [], ["R23: the declaration's parameters can't be read"]
    dparams, dret = sig
    jparams, jret = _js_sig(p["doc"], p["getter"])
    n_js = len(E._params(p["js_line"]) or [])
    if len(dparams) != n_js:
        return [("R23", p["decl"] + 1, "")], why                 # the runtime signature has other parameters
    if len(jparams) != n_js:
        return [], ["R23: the JS member documents fewer parameters than it takes"]
    diff, odd = False, False
    for (dn, dopt, dt), (jn, jopt, jt) in zip(dparams, jparams):
        if ts_norm(dt) == ts_norm(jt):
            continue
        if prims(dt) != prims(jt):
            diff = True
        else:
            odd = True
    if jret is not None and dret:
        jr = jret
        if p["getter"] or ts_norm(dret) == ts_norm(jr):
            pass
        if ts_norm(dret) != ts_norm(jr):
            if prims(dret) != prims(jr):
                diff = True
            else:
                odd = True
    elif jret is None and dret and dret not in ("void", "Promise<void>") and not p["getter"]:
        odd = True
    if diff:
        return [("R23", p["decl"] + 1, "")], why
    if odd:
        why.append("R23: the types differ in a way the facts can't decide (names / inline types)")
    return [], why


def _swap_prim(t, salt):
    """A type with one primitive changed (the plant of R23), or None."""
    ps = prims(t)
    if "bigint" in ps and "number" in ps:
        return re.sub(r"\s*\|\s*bigint\b|\bbigint\s*\|\s*", "", t, 1)
    if "bigint" in ps:
        return re.sub(r"\bbigint\b", "number", t, 1)
    if "number" in ps:
        return re.sub(r"\bnumber\b", E.choose([t], ["bigint", "string"], "r23n" + salt), t, 1)
    if "null" in ps:
        return re.sub(r"\s*\|\s*null\b|\bnull\s*\|\s*", "", t, 1)
    if re.search(r"\bstring\b", t):
        return re.sub(r"\bstring\b", "number", t, 1)
    if re.search(r"\bboolean\b", t):
        return re.sub(r"\bboolean\b", "string", t, 1)
    return None


def dtspair_plants(p, salt=""):
    """[(new d.ts lines, decl line, form)]: a primitive of the return type / a parameter changed; a parameter dropped."""
    ls, i, out = p["file_lines"], p["decl"], []
    fs, why = dtspair_detect(p)
    if fs or why:
        return out
    sig = _dts_sig(ls[i])
    params, ret = sig
    l = ls[i]
    if ret and _swap_prim(ret, salt):
        new_ret = _swap_prim(ret, salt)
        out.append((E.replace(ls, i, l[:l.rindex(ret)] + new_ret + l[l.rindex(ret) + len(ret):]), i, "return-type"))
    for n, opt, t in params:
        nt = _swap_prim(t, salt)
        if nt and t in l:
            out.append((E.replace(ls, i, l.replace(f"{n}{'?' if opt else ''}: {t}", f"{n}{'?' if opt else ''}: {nt}", 1)), i, "param-type"))
            break
    if params and params[-1][1]:
        m = DTS_MEMBER.match(l)
        parts = _split_top(m.group(6))
        new_args = ", ".join(parts[:-1])
        out.append((E.replace(ls, i, l.replace("(" + m.group(6) + ")", "(" + new_args + ")", 1)), i, "param-dropped"))
    return out


def dtspair_negatives(p, salt=""):
    """Clean look-alike: the same declaration with its union members reordered / Array<X> spelt X[] (same types)."""
    ls, i = p["file_lines"], p["decl"]
    fs, why = dtspair_detect(p)
    if fs or why:
        return []
    l = ls[i]
    m = re.search(r"\b(number|string|bigint|boolean|null|undefined|[A-Z][\w$]*)\s*\|\s*(number|string|bigint|boolean|null|undefined|[A-Z][\w$]*)\b", l)
    if m:
        return [(E.replace(ls, i, l[:m.start()] + f"{m.group(2)} | {m.group(1)}" + l[m.end():]), i, "union-reordered")]
    return []


def repack_dtspair(fx, p, new):
    g = fx.override(os.path.join(fx.root, p["file"]), new)
    for q in dtspair_packs(g, os.path.join(fx.root, p["file"]), p["file"]):
        if q["decl"] == p["decl"]:
            return q
    return None


# ==================================================================== kind "exports": dts TD3 TD4 TD5 (+ TD6, public API -> internal)
# One public or protected member of a class the root index.js exports (its JSDoc block + declaration, numbered) and,
# per type its tags reference (one level), where the type comes from and whether index.js and types/index.d.ts export it.
def _index(fx):
    p = os.path.join(fx.root, "index.js")
    return p if os.path.isfile(p) or p in fx._files else None


def entry_points(fx, types=False):
    """The module's public entry files: index.js plus every package.json "exports" subpath (e.g. "./signers"), or their
    .d.ts counterparts."""
    pj = fx.package_json(fx.root) or {}
    exp = pj.get("exports")
    out = []
    if isinstance(exp, dict) and any(k.startswith(".") for k in exp):
        for k, v in exp.items():
            if k == "./package" or k.endswith(".json"):
                continue
            t = Facts._cond(v, types)
            f = os.path.normpath(os.path.join(fx.root, t)) if t else None
            if f and (os.path.isfile(f) or f in fx._files) and (f.endswith(".d.ts") if types else f.endswith(".js")):
                out.append(f)
    idx = os.path.join(fx.root, "types", "index.d.ts") if types else _index(fx)
    if idx and (os.path.isfile(idx) or idx in fx._files) and idx not in out:
        out.insert(0, idx)
    return out


def index_names(fx):
    """Every name the module's public entry points export (default exports also under their class name)."""
    if not _index(fx):
        return None
    names = set()
    for f in entry_points(fx):
        names |= set(fx.exports(f)) | fx.type_exports(f)
        for n, (g, real, _) in fx.exports(f).items():
            got = fx.find_export(g, real) if g else None
            if got:
                names.add(got[2])
    return names


def exported_classes(fx):
    """[(file, class line)] of the local classes the root index.js exports."""
    idx, out = _index(fx), []
    if not idx:
        return out
    for name, (f, real, _) in fx.exports(idx).items():
        if not f or not fx._same_package(idx, f):
            continue
        got = fx.find_export(f, real)
        if got and got[1] and fx._same_package(idx, got[1]):
            ci = fx.class_at(got[1], got[2])
            if ci is not None and (got[1], ci) not in out:
                out.append((got[1], ci))
    return sorted(out)


def _is_internal(fx, f, name):
    if not f:
        return False
    r = fx.rel(f)
    if "/internal/" in "/" + r or os.path.basename(f).startswith("_"):
        return True
    ls = fx.lines(f) or []
    for i, l in enumerate(ls):
        if re.match(r"^(?:export\s+)?(?:default\s+)?(?:class|function|const|async\s+function)\s+" + re.escape(name) + r"\b", l) \
                or re.search(r"@typedef\s*" + TYPE_EXPR + r"\s*" + re.escape(name) + r"\s*$", l):
            k = i
            if "@typedef" in l:
                while k > 0 and not ls[k].strip().startswith("/**"):
                    k -= 1
                e = i
                while e < len(ls) and not ls[e].strip().endswith("*/"):
                    e += 1
                return "@internal" in "\n".join(ls[k:e + 1])
            b = jsdoc_block_above(ls, i)
            return bool(b and "@internal" in "\n".join(ls[b[0]:b[1] + 1]))
    return False


def exports_packs(fx, path, rel):
    names = index_names(fx)
    if names is None:
        return []
    dts = fx.types_index()
    out = []
    for f, ci in exported_classes(fx):
        if os.path.normpath(f) != os.path.normpath(path):
            continue
        ls = fx.lines(f)
        cdoc = jsdoc_block_above(ls, ci)
        templ = set(re.findall(r"@template\s*(?:\{[^}]*\})?\s*([\w$]+)", "\n".join(ls[cdoc[0]:cdoc[1] + 1]))) if cdoc else set()
        for j in range(ci + 1, E.class_end(ls, ci)):
            m = E.MEMBER_DECL.match(ls[j]) or re.match(r"^  (?:static\s+)?(?:async\s+)?\*?([\w$]+)\s*\(", ls[j]) and None
            if not m:
                continue
            b = jsdoc_block_above(ls, j)
            if not b:
                continue
            doc = ls[b[0]:b[1] + 1]
            text = "\n".join(doc)
            name = m.group(2)
            if name.startswith("#") or re.search(r"@private\b|@internal\b", text) or \
                    (name.startswith("_") and "@protected" not in text):
                continue
            t2 = templ | set(re.findall(r"@template\s*(?:\{[^}]*\})?\s*([\w$]+)", text))
            refs = []                                    # (doc line index, tag, name)
            for k in range(b[0], b[1] + 1):
                for tag in ("param", "returns", "type", "throws"):
                    for t, _ in tag_types(ls[k], tag):
                        for n in type_names(t):
                            if n not in t2 and (k, tag, n) not in refs:
                                refs.append((k, tag, n))
            if not refs:
                continue
            facts, info = [], []
            for k, tag, n in refs:
                if any(x["name"] == n for x in info):
                    continue
                o = fx.origin_of_name(f, n)
                if o is None and n in WDK_ERRORS + tuple(BUILTIN_ERRORS):
                    o = ("builtin", None, n) if n in BUILTIN_ERRORS else None
                where = "unknown" if o is None else "a JavaScript built-in" if o[0] == "builtin" else \
                    f"defined in {fx.rel(o[1])}" if o[0] == "local" and o[1] else f"from package {o[0].split(':', 1)[1]}" \
                    if o[0].startswith("package:") else "unknown"
                internal = bool(o and o[0] == "local" and _is_internal(fx, o[1], o[2]))
                ix = n in names
                dx = None if dts is None else n in dts
                facts.append(f"{n} ({'@throws error' if tag == 'throws' else '@' + tag}): {where}{'; marked @internal' if internal else ''}"
                             f"; index.js exports it: {'yes' if ix else 'no'}; types/index.d.ts exports it: "
                             f"{'unknown' if dx is None else 'yes' if dx else 'no'}")
                info.append({"line": k, "tag": tag, "name": n, "origin": o[0] if o else None, "internal": internal,
                             "index": ix, "dts": dx})
            p = _pack("exports", rel, ls, [ci] + list(range(b[0], b[1] + 1)) + [j], facts, info=info, decl=j, doc=b, ci=ci,
                      abs=f)
            if p:
                out.append(p)
    return out


def exports_detect(p):
    ls, out, why = p["file_lines"], [], []
    for e in p["info"]:
        k = next((x for x in range(p["doc"][0], p["doc"][1] + 1) if re.search(r"@" + e["tag"] + r"\s*\{[^}]*(?<![\w$.])" + re.escape(e["name"]) + r"(?![\w$])", ls[x])), e["line"])
        if e["tag"] != "throws" and e["origin"] is None:
            why.append(f"TD3: where {e['name']} comes from is unknown")
            continue
        if e["origin"] == "builtin" or e["name"] in BUILTIN_ERRORS:
            continue
        if e["tag"] == "throws":
            if e["name"] in SPECIAL_ERRORS:
                continue
            if e["dts"] is None:
                why.append("TD5: types/index.d.ts is missing")
            elif not e["index"] or not e["dts"]:
                out.append(("TD5", k, ""))
            continue
        if e["internal"]:
            out.append(("TD6", k, ""))
        elif not e["index"]:
            if e["origin"].startswith("package:@tetherto/"):
                out.append(("TD4", k, ""))
            elif e["origin"] == "local":
                out.append(("TD3", k, ""))
            else:
                why.append(f"TD3: {e['name']} is a third-party SDK type that is not re-exported (not judged)")
    seen, uniq = set(), []
    for r, k, s in sorted(out, key=lambda f: f[1]):
        if k not in seen:
            seen.add(k)
            uniq.append((r, k + 1, s))
    return uniq, why


def exports_plants(fx, path, rel, salt=""):
    """[(facts with edited file(s), planted line (0-based) in `path`, rule, form)]: an exported name dropped from
    index.js (TD3 local type / TD4 parent-package type / TD5 error), an error's declaration dropped from
    types/index.d.ts (TD5), a referenced local typedef marked @internal (TD6)."""
    out, idx = [], _index(fx)
    dts = os.path.join(fx.root, "types", "index.d.ts")
    if not idx:
        return out
    il = fx.lines(idx)
    for p in exports_packs(fx, path, rel):
        fs, why = exports_detect(p)
        if why:
            continue
        flagged = {n - 1 for r, n, s in fs}
        for e in p["info"]:
            if e["origin"] in (None, "builtin") or e["name"] in SPECIAL_ERRORS or e["name"] in BUILTIN_ERRORS:
                continue
            k = next((x for x in range(p["doc"][0], p["doc"][1] + 1)
                      if re.search(r"@" + e["tag"] + r"\s*\{[^}]*(?<![\w$.])" + re.escape(e["name"]) + r"(?![\w$])", p["file_lines"][x])), None)
            if k is None or k in flagged:
                continue
            rule = "TD5" if e["tag"] == "throws" else "TD4" if e["origin"].startswith("package:@tetherto/") else \
                "TD3" if e["origin"] == "local" else None
            if not rule:
                continue
            # drop the name from index.js: a typedef alias line, or one name of an `export { ... }` list
            hits = [i for i, l in enumerate(il) if re.search(r"@typedef\s*\{import\([^)]*\)\.[\w$]+\}\s*" + re.escape(e["name"]) + r"\s*\*/", l)]
            new = None
            if len(hits) == 1:
                new = il[:hits[0]] + il[hits[0] + 1:]
            else:
                hits = [i for i, l in enumerate(il) if re.match(r"^export\s*\{", l) and re.search(r"(?<![\w$])" + re.escape(e["name"]) + r"(?![\w$])", l)]
                if len(hits) == 1:
                    l = il[hits[0]]
                    m = re.match(r"^(export\s*\{)([^}]*)(\}.*)$", l)
                    parts = [x.strip() for x in m.group(2).split(",") if x.strip()]
                    keep = [x for x in parts if not re.search(r"(?:^|\s)" + re.escape(e["name"]) + r"$", x)]
                    if keep and len(keep) == len(parts) - 1:
                        new = list(il)
                        new[hits[0]] = f"{m.group(1)} {', '.join(keep)} {m.group(3)}"
            if new is not None:
                g = fx.override(idx, new)
                if e["name"] not in (index_names(g) or set()):
                    out.append((g, k, rule, "dropped-from-index"))
            if rule == "TD5" and e["dts"]:
                dl = fx.lines(dts) or []
                hits = [i for i, l in enumerate(dl) if re.search(r"(?<![\w$])" + re.escape(e["name"]) + r"(?![\w$])", l)
                        and re.match(r"^export\b", l)]
                if len(hits) == 1 and "{" not in dl[hits[0]]:
                    g = fx.override(dts, dl[:hits[0]] + dl[hits[0] + 1:])
                    if e["name"] not in (g.types_index() or set()):
                        out.append((g, k, "TD5", "dropped-from-dts"))
            if rule == "TD3" and e["origin"] == "local":
                o = fx.origin_of_name(p["abs"], e["name"])
                if o and o[1]:
                    tl = fx.lines(o[1])
                    t = next((i for i, l in enumerate(tl) if re.search(r"@typedef\s*" + TYPE_EXPR + r"\s*" + re.escape(e["name"]) + r"\s*$", l)), None)
                    if t is not None and tl[t].strip().startswith("*"):
                        star = re.match(r"^(\s*\*)", tl[t]).group(1)
                        g = fx.override(o[1], tl[:t] + [f"{star} @internal"] + tl[t:])
                        out.append((g, k, "TD6", "referenced-internal"))
    per, keep = {}, []
    for x in out:                                         # at most 3 plants per (rule, form) and file
        per[(x[2], x[3])] = per.get((x[2], x[3]), 0) + 1
        if per[(x[2], x[3])] <= 3:
            keep.append(x)
    return keep


# ==================================================================== kind "typesindex": dts TD2
# The `@typedef` re-export lines of the root index.js (numbered) and, per alias, whether types/index.d.ts declares it.
TYPESINDEX_PER_PACK = 16


def typesindex_packs(fx, path, rel):
    if os.path.normpath(path) != os.path.normpath(os.path.join(fx.root, "index.js")):
        return []
    dts = fx.types_index()
    ls = fx.lines(path) or []
    ents = [(i, alias) for alias, (spec, name, i) in fx.typedef_imports(path).items()
            if ls[i].strip().startswith("/**") and ls[i].strip().endswith("*/")]
    ents += [(i, name) for name, (i, typ, props) in fx.local_typedefs(path).items()]
    ents.sort()
    if not ents or dts is None:
        return []
    out = []
    for k in range(0, len(ents), TYPESINDEX_PER_PACK):
        g = ents[k:k + TYPESINDEX_PER_PACK]
        facts = [f"{n}: types/index.d.ts declares it: {'yes' if n in dts else 'no'}" for _, n in g]
        p = _pack("typesindex", rel, ls, [i for i, _ in g], facts, info=[(i, n, n in dts) for i, n in g])
        if p:
            out.append(p)
    return out


def typesindex_detect(p):
    return [("TD2", i + 1, "") for i, n, ok in p["info"] if not ok], []


def typesindex_plants(fx, salt=""):
    """[(facts, planted line, rule, form)]: an alias's declaration dropped from types/index.d.ts; a src typedef the
    index doesn't re-export yet added to index.js only (a new public type without its declaration)."""
    out = []
    idx, dts = _index(fx), os.path.join(fx.root, "types", "index.d.ts")
    if not idx or not os.path.isfile(dts):
        return out
    il, dl = fx.lines(idx), fx.lines(dts)
    for alias, (spec, name, i) in sorted(fx.typedef_imports(idx).items(), key=lambda x: x[1][2]):
        hits = [k for k, l in enumerate(dl) if re.match(r"^export\s+type\s+" + re.escape(alias) + r"\b", l)]
        if len(hits) == 1:
            out.append((fx.override(dts, dl[:hits[0]] + dl[hits[0] + 1:]), i, "TD2", "dropped-from-dts"))
    have = set(fx.typedef_imports(idx))
    last = max([i for _, _, i in fx.typedef_imports(idx).values()] or [None], key=lambda x: -1 if x is None else x)
    if last is not None:
        cands = []
        for f in _repo_files(fx):
            if os.path.basename(f) == "index.js":
                continue
            for n, (k, typ, props) in fx.local_typedefs(f).items():
                if n not in have and typ != "callback" and not _is_internal(fx, f, n) and n not in (fx.types_index() or ()):
                    cands.append((fx.rel(f), n))
        for r, n in sorted(cands)[:6]:
            new = il[:last + 1] + [f"/** @typedef {{import('./{r}').{n}}} {n} */"] + il[last + 1:]
            out.append((fx.override(idx, new), last + 1, "TD2", "new-typedef"))
    return out


def typesindex_negatives(fx, salt=""):
    """Clean look-alike: the same new typedef added to index.js AND declared in types/index.d.ts."""
    out = []
    dts = os.path.join(fx.root, "types", "index.d.ts")
    for g, line, rule, form in typesindex_plants(fx, salt):
        if form != "new-typedef":
            continue
        il = g.lines(_index(g))
        m = re.search(r"import\('([^']+)'\)\.([\w$]+)\}\s*([\w$]+)", il[line])
        dl = g.lines(dts)
        k = max([i for i, l in enumerate(dl) if re.match(r"^export\s+type\b", l)] or [len(dl) - 1])
        new = dl[:k + 1] + [f'export type {m.group(3)} = import("{m.group(1)}").{m.group(2)};'] + dl[k + 1:]
        out.append((g.override(dts, new), line, "TD2", "declared-in-dts"))
    return out


# ==================================================================== kind "dtsfile": dts TD6 (no internal types in types/)
# The top-level declarations of one types/src/**.d.ts file (numbered) and, per declaration, whether the JS component it
# declares is internal (`@internal`, src/internal/, a `_`-prefixed module).
DTS_TOP = re.compile(r"^export\s+(?:declare\s+)?(?:default\s+)?(?:abstract\s+)?(?:class|interface|function|type|const)\s+([\w$]+)")


def dtsfile_packs(fx, dpath, rel):
    ls = fx.lines(dpath) or []
    js = _dts_source(fx, dpath)
    if not js:
        return []
    ents = [(i, DTS_TOP.match(l).group(1)) for i, l in enumerate(ls) if DTS_TOP.match(l)]
    ents = [(i, n) for i, n in ents if not re.match(r"^export\s+type\s+[\w$]+\s*=\s*import\(", ls[i])]
    if not ents:
        return []
    facts, info = [], []
    jr = fx.rel(js)
    for i, n in ents:
        defined = fx.class_at(js, n) is not None or n in fx.local_typedefs(js) or \
            any(re.match(r"^export\s+(?:default\s+)?(?:async\s+)?(?:function|const|let)\s+" + re.escape(n) + r"\b", l) for l in fx.lines(js) or [])
        if not defined:
            facts.append(f"{n}: not found in {jr}")
            info.append((i, n, None))
            continue
        internal = _is_internal(fx, js, n)
        why = "marked @internal" if internal and "@internal" in "\n".join(fx.lines(js)) else "an internal module" if internal else "public"
        facts.append(f"{n}: {jr} declares it; {why}")
        info.append((i, n, internal))
    p = _pack("dtsfile", rel, ls, [i for i, _ in ents], [f"JS SOURCE: {jr}"] + facts, info=info, js=js)
    return [p] if p else []


def dtsfile_detect(p):
    if any(x is None for _, _, x in p["info"]):
        return [], ["TD6: a declaration whose JS component can't be found"]
    return [("TD6", i + 1, "") for i, n, internal in p["info"] if internal], []


def dtsfile_plants(fx, dpath, rel, salt=""):
    """The JS component of one declaration marked @internal (TD6)."""
    out = []
    for p in dtsfile_packs(fx, dpath, rel):
        fs, why = dtsfile_detect(p)
        if fs or why:
            continue
        js, jl = p["js"], fx.lines(p["js"])
        for i, n, _ in p["info"][:2]:
            ci = fx.class_at(js, n)
            if ci is None:
                continue
            b = jsdoc_block_above(jl, ci)
            if b and b[1] > b[0]:
                new = jl[:b[1]] + [" * @internal"] + jl[b[1]:]
            elif not b:
                new = jl[:ci] + ["/** @internal */"] + jl[ci:]
            else:
                continue
            out.append((fx.override(js, new), i, "TD6", "js-marked-internal"))
    return out


# ==================================================================== kind "mocks": tests R9 (only mock external dependencies)
# The imports and module mocks of a unit-test file (numbered) and, per mocked module, what it is: a library (never
# judged: user decision 2026-12-10) or WDK code of the repo (a relative path / #alias), with, for each export the mock
# replaces, whether it touches I/O (call graph). A WDK export without I/O that is replaced = R9; unknown = silent.
MOCK_CALL = re.compile(r"^\s*(?:await\s+)?jest\.(unstable_mockModule|mock)\(\s*(['\"])([^'\"]+)\2")


def _balanced_end(ls, i):
    depth = 0
    for k in range(i, len(ls)):
        depth += ls[k].count("(") - ls[k].count(")")
        if depth <= 0 and k >= i:
            return k
    return None


def _factory_keys(ls, a, b):
    """[(line, key)] of the top-level keys of the object literal a mock factory returns (spreads skipped)."""
    out, depth, started = [], 0, False
    for k in range(a, b + 1):
        l = ls[k]
        for m in re.finditer(r"[{}()\[\]]|(?:^\s*|[,{]\s*)([\w$]+)\s*(?=[:,}]|$)|\.\.\.[\w$.]+", l):
            t = m.group(0)
            if t in ("{", "(", "["):
                depth += 1
                continue
            if t in ("}", ")", "]"):
                depth -= 1
                continue
            if m.group(1):
                if t.lstrip().startswith("{"):
                    depth += 1
                if depth == 3:
                    out.append((k, m.group(1)))
    return out


def mocks_packs(fx, tpath, rel):
    ls = fx.lines(tpath) or []
    mocks = []
    for i, l in enumerate(ls):
        m = MOCK_CALL.match(l)
        if m and not l.startswith(" "):
            e = _balanced_end(ls, i)
            if e is not None:
                mocks.append((i, e, m.group(3)))
    if not mocks:
        return []
    idx = set()
    for k, l in enumerate(ls):
        if re.match(r"^import\s", l):
            e = k
            while e < len(ls) and not re.search(r"from\s*['\"]|^import\s+['\"]", ls[e]):
                e += 1
            idx |= set(range(k, min(e, len(ls) - 1) + 1))
    facts, info = [], []
    for a, b, spec in mocks:
        idx |= set(range(a, b + 1))
        origin, f = fx.resolve(tpath, spec)
        if origin != "local" or not f or "node_modules" in f:
            facts.append(f"'{spec}': a library ({origin.split(':', 1)[1] if origin.startswith('package:') else spec}): "
                         "mocks of library functions are not judged")
            info.append({"start": a, "end": b, "spec": spec, "wdk": False})
            continue
        keys = _factory_keys(ls, a, b)
        parts = []
        for k, key in keys:
            name = key
            got = fx.find_export(f, name)
            if not got:
                parts.append((k, key, UNKNOWN, "not an export of the module"))
                continue
            tag = None
            if got[1]:
                ci = fx.class_at(got[1], got[2])
                if ci is not None:
                    tag = fx.class_info(got[1], ci)["tag"]
            v = fx.touches_io(f, name)
            parts.append((k, key, v if not tag else UNKNOWN, f"an @{tag} class" if tag else None))
        desc = "; ".join(f"{key}: " + (x if x else f"touches I/O: {v}") for k, key, v, x in parts) or "no replaced export found"
        facts.append(f"'{spec}': WDK code of this repo ({fx.rel(f)}); replaced exports: {desc}")
        info.append({"start": a, "end": b, "spec": spec, "wdk": True, "keys": parts})
    p = _pack("mocks", rel, ls, sorted(idx), facts, info=info)
    return [p] if p else []


def mocks_detect(p):
    out, why = [], []
    for e in p["info"]:
        if not e["wdk"]:
            continue
        if not e["keys"]:
            why.append("R9: the replaced exports can't be read")
        for k, key, v, x in e["keys"]:
            if v == "no":
                out.append(("R9", k + 1, ""))
            elif v == UNKNOWN:
                why.append(f"R9: whether {key} touches I/O is unknown")
    return sorted(set(out), key=lambda f: f[1]), why


def pure_exports(fx):
    """[(file, export name)] of WDK functions of the repo that touch no I/O (plant material for R9)."""
    out = []
    for f in _repo_files(fx):
        for name, (g, real, _) in fx.exports(f).items():
            if g != f:
                continue
            fn = any(re.match(r"^export\s+(?:async\s+)?function\s+" + re.escape(name) + r"\b|^export\s+const\s+" +
                              re.escape(name) + r"\s*=\s*(?:async\s*)?\(", l) for l in fx.lines(f))
            v = fx.touches_io(f, name)
            if fn and v in ("no", "yes"):
                out.append((f, name, v))
            elif not fn and v == "yes" and fx.class_at(f, real) is not None:
                out.append((f, name, v))                   # an I/O client class (clean look-alike material)
    return out


def mocks_plants(fx, tpath, rel, cands, salt="", want="no"):
    """[(facts, planted line, rule, form)]: a WDK export mocked with a spread of the real module (R9 when it touches no
    I/O; with want='yes' the clean look-alike: an export that does I/O)."""
    ls, out = fx.lines(tpath), []
    pool = [(f, n) for f, n, v in cands if v == want]
    if not pool:
        return out
    last_imp = max([i for i, l in enumerate(ls) if re.match(r"^import\s", l)] or [None], key=lambda x: -1 if x is None else x)
    if last_imp is None:
        return out
    f, n = E.choose([tpath], sorted(pool), "r9" + want + salt)
    if os.path.dirname(os.path.relpath(f, fx.root)).split(os.sep)[0] != "src":
        return out
    spec = _relspec(tpath, f)
    alias = re.sub(r"\W", "", os.path.basename(f).split(".")[0].title().replace("-", "")) or "Real"
    alias = alias[0].lower() + alias[1:] + "Module"
    existing = [i for i, l in enumerate(ls) if MOCK_CALL.match(l) and not l.startswith(" ")]
    at = (_balanced_end(ls, existing[-1]) + 1) if existing else last_imp + 1
    mock = ["", f"jest.unstable_mockModule('{spec}', () => ({{", f"  ...{alias},", f"  {n}: jest.fn()", "}))"]
    new = ls[:last_imp + 1] + [f"import * as {alias} from '{spec}'"] + ls[last_imp + 1:at] + mock + ls[at:]
    key_line = at + 1 + 3
    out.append((fx.override(tpath, new), key_line, "R9" if want == "no" else None, "wdk-pure-mocked" if want == "no" else "wdk-io-mocked"))
    return out


# ==================================================================== one entry point for training and CI
KINDS = ("contract", "imports", "exports", "typesindex", "dtspair", "dtsfile", "mocks")
DETECT = {"contract": contract_detect, "imports": imports_detect, "exports": exports_detect,
          "typesindex": typesindex_detect, "dtspair": dtspair_detect, "dtsfile": dtsfile_detect, "mocks": mocks_detect}


def kinds_of(rel):
    """The fact-pack kinds a repo file gets (rel = path relative to the repo root)."""
    if re.match(r"^types/src/.*\.d\.ts$", rel):
        return ("dtspair", "dtsfile")
    if rel == "index.js":
        return ("typesindex",)
    if rel.startswith("src/") and rel.endswith(".js"):
        return ("contract", "imports", "exports")
    if re.match(r"^test[^/]*/", rel) and rel.endswith(".test.js") and "/integration/" not in rel and \
            "/testnet/" not in rel and not rel.endswith(".integration.test.js"):
        return ("mocks",)
    return ()


def file_packs(fx, rel):
    """Every fact pack of one repo file (undecidable ones included: see `undecidable`)."""
    path = os.path.join(fx.root, rel)
    out = []
    for k in kinds_of(rel):
        if k == "contract":
            out += contract_packs(fx, path, rel)
        elif k == "imports":
            out += imports_packs(fx, path, rel)
        elif k == "exports":
            out += exports_packs(fx, path, rel)
        elif k == "typesindex":
            out += typesindex_packs(fx, path, rel)
        elif k == "dtspair":
            out += dtspair_packs(fx, path, rel)
        elif k == "dtsfile":
            out += dtsfile_packs(fx, path, rel)
        elif k == "mocks":
            out += mocks_packs(fx, path, rel)
    return out


def detect(p):
    """[(rule, line_1based, suggestion)], [undecidable reasons] of a fact pack."""
    return DETECT[p["kind"]](p)


def undecidable(p):
    why = detect(p)[1]
    return why[0] if why else None
