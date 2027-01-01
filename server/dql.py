"""DQL, the Data Querying Language: plain sentences joined by logic.

A DQL program is a list of statements:

    DERIVE topic AS CATEGORY("the main topic of {text}", ["science", "politics", "other"])
    DERIVE summary AS TEXT("a one-sentence English summary of {text}")
    FILTER ("{text} is written in Spanish" OR "{text} is written in Romanian")
           AND NOT "{text} contains personal data"
           AND {stars} >= 4 AND FACTUAL({text})
    DROP url, timestamp

Sentences are the leaves of the tree. Each one is a claim about a row, and names the columns it is
about in braces. The parser turns a program into an abstract syntax tree of plain dicts, which the
engine runs and the website draws.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

KEYWORDS = {"DERIVE", "AS", "FILTER", "DROP", "KEEP", "DEDUP", "ABOVE", "AND", "OR", "NOT", "IN", "TRUE", "FALSE"}
MODEL_KINDS = {"BOOLEAN", "NUMBER", "CATEGORY", "TEXT"}
FUNCTIONS = {"FACTUAL", "SUPPORTED", "LENGTH", "WORDS", "RESIZE", "GRAYSCALE", "WIDTH", "HEIGHT"}
COMPARE_OPS = {"=", "!=", "<", "<=", ">", ">=", "CONTAINS", "IN"}

HELP = r"""
DQL, the Data Querying Language
================================

DQL describes how to filter and transform a dataset. Its building blocks are plain sentences:
claims about a row, which a model judges true or false. Logic joins them.

Columns
  Write a column's name in braces: {text}, {title}, {image}. Every sentence must name at least
  one column. A sentence may name several: "{answer} correctly answers {question}".
  Columns can hold text, numbers, images, audio or video: "{audio} contains speech",
  "{video} shows a person cooking", "{image} is a photo of a cat".

Statements (one or more, in any order)
  FILTER <condition>                     keep only the rows where the condition holds
  DERIVE <name> AS <value>               add a new column
  DROP <column>, <column>                remove columns from the output
  KEEP <column>, <column>                output only these columns
  DEDUP <column> [ABOVE <similarity>]    keep one row of each group of rows whose column means
                                         nearly the same (default ABOVE 0.95, from 0.5 to 1)

Conditions
  "<sentence>"                           true when the sentence holds for the row
  FACTUAL({column})                      no claim in the column is contradicted by the
                                         Agent Knowledge Protocol
  SUPPORTED({column})                    the column's main claims are proved by the
                                         Agent Knowledge Protocol
                                         (text columns only; slow, so only rows that state
                                         checkable facts are checked. Powered by AKP)
  <value> <op> <value>                   compare: =  !=  <  <=  >  >=  CONTAINS  IN
  NOT <condition>
  <condition> AND <condition>
  <condition> OR <condition>
  ( <condition> )                        AND binds tighter than OR; use brackets to be clear

Values
  {column}                               a column, or a column made by DERIVE
  42, 3.5, 'science', ['es', 'ro']       numbers, strings in single quotes, lists
  LENGTH({column})                       number of characters
  WORDS({column})                        number of words
  WIDTH({image}), HEIGHT({image})        image size in pixels

New columns (DERIVE)
  BOOLEAN("<sentence>")                  true or false
  NUMBER("<description>")                a number, e.g. NUMBER("number of people in {image}")
  CATEGORY("<description>", ['a', 'b'])  one label from the list
  TEXT("<description>")                  free text, e.g. TEXT("an English translation of {text}")
  LENGTH(...), WORDS(...), WIDTH(...), HEIGHT(...)
  RESIZE({image}, 256)                   the image scaled so its longer side is 256 pixels
  GRAYSCALE({image})                     the image in grayscale

Comments start with -- and run to the end of the line.

Example
  -- Spanish or Romanian reviews of at least four stars, without personal data
  DERIVE sentiment AS CATEGORY("the sentiment of {review}", ['positive', 'neutral', 'negative'])
  FILTER ("{review} is written in Spanish" OR "{review} is written in Romanian")
         AND {stars} >= 4
         AND NOT "{review} contains personal data such as a phone number or an address"
  DROP user_id

  -- English how-to pages, with near-duplicate pages removed
  FILTER "{text} is a how-to guide" AND WORDS({text}) >= 50
  DEDUP {text} ABOVE 0.95
""".strip()


class DQLError(ValueError):
    def __init__(self, message: str, line: int | None = None, col: int | None = None):
        self.line, self.col = line, col
        super().__init__(f"line {line}, column {col}: {message}" if line else message)


@dataclass
class Token:
    kind: str  # SENT, STR, NUM, COL, IDENT, OP, PUNCT, EOF
    value: str
    line: int
    col: int
    raw: str = ""   # the text as written (IDENT values of DQL words are upper-cased)


TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r]+) |
    (?P<nl>\n) |
    (?P<comment>--[^\n]*) |
    (?P<sent>"(?:[^"\\]|\\.)*") |
    (?P<str>'(?:[^'\\]|\\.)*') |
    (?P<num>-?\d+(?:\.\d+)?) |
    (?P<col>\{[^{}\n]+\}) |
    (?P<op><=|>=|!=|==|=|<|>) |
    (?P<punct>[(),\[\]]) |
    (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)


def tokenize(src: str) -> list[Token]:
    out, pos, line, line_start = [], 0, 1, 0
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise DQLError(f"unexpected character {src[pos]!r}", line, pos - line_start + 1)
        kind, text = m.lastgroup, m.group()
        col = pos - line_start + 1
        if kind == "nl":
            line, line_start = line + 1, m.end()
        elif kind == "sent":
            out.append(Token("SENT", text[1:-1].replace('\\"', '"').replace("\\\\", "\\"), line, col))
        elif kind == "str":
            out.append(Token("STR", text[1:-1].replace("\\'", "'"), line, col))
        elif kind == "num":
            out.append(Token("NUM", text, line, col))
        elif kind == "col":
            out.append(Token("COL", text[1:-1].strip(), line, col))
        elif kind == "op":
            out.append(Token("OP", "=" if text == "==" else text, line, col))
        elif kind == "punct":
            out.append(Token("PUNCT", text, line, col))
        elif kind == "ident":
            up = text.upper()
            out.append(Token("IDENT", up if up in KEYWORDS | MODEL_KINDS | FUNCTIONS else text, line, col, text))
        pos = m.end()
    out.append(Token("EOF", "", line, pos - line_start + 1))
    return out


SENT_COL_RE = re.compile(r"\{([^{}]+)\}")


def sentence_columns(text: str) -> list[str]:
    seen = []
    for c in SENT_COL_RE.findall(text):
        c = c.strip()
        if c not in seen:
            seen.append(c)
    return seen


def concept_template(text: str) -> str:
    """The sentence with its columns replaced by numbered slots, so that "{body} is in Romanian" and
    "{review} is in Romanian" share one decision model."""
    cols = sentence_columns(text)
    t = SENT_COL_RE.sub(lambda m: "{%d}" % cols.index(m.group(1).strip()), text)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".").strip()
    return t[:1].lower() + t[1:] if t else t


def concept_key(kind: str, template: str, slot_types: list[str], labels: list[str] | None = None) -> str:
    raw = "|".join([kind, ",".join(slot_types), template.lower(), ",".join(labels or [])])
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


@dataclass
class Program:
    filter: dict | None = None
    derives: list[dict] = field(default_factory=list)
    drop: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)
    dedup: dict | None = None   # {"column": name, "above": similarity}: near-duplicates of a kept row are dropped

    def to_json(self) -> dict:
        return {"filter": self.filter, "derives": self.derives, "drop": self.drop, "keep": self.keep, "dedup": self.dedup}


class Parser:
    def __init__(self, src: str):
        self.toks = tokenize(src)
        self.i = 0
        self.ids = 0

    def nid(self) -> str:
        self.ids += 1
        return f"n{self.ids}"

    @property
    def t(self) -> Token:
        return self.toks[self.i]

    def take(self) -> Token:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def err(self, msg: str, tok: Token | None = None):
        tok = tok or self.t
        raise DQLError(msg, tok.line, tok.col)

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.t
        if tok.kind != kind or (value is not None and tok.value != value):
            want = value or {"SENT": "a sentence in double quotes", "COL": "a {column}", "IDENT": "a name",
                             "STR": "a string in single quotes", "NUM": "a number"}.get(kind, kind)
            got = tok.value or "the end of the program"
            self.err(f"expected {want}, found {got!r}")
        return self.take()

    def is_(self, kind: str, value: str | None = None) -> bool:
        return self.t.kind == kind and (value is None or self.t.value == value)

    def program(self) -> Program:
        p = Program()
        if self.is_("EOF"):
            self.err("the program is empty: write a FILTER, DERIVE, DROP, KEEP or DEDUP statement")
        while not self.is_("EOF"):
            tok = self.t
            if self.is_("IDENT", "FILTER"):
                self.take()
                if p.filter is not None:
                    self.err("only one FILTER statement is allowed; join conditions with AND", tok)
                p.filter = self.or_()
            elif self.is_("IDENT", "DERIVE"):
                self.take()
                name = self.expect("IDENT").value
                if name.upper() in KEYWORDS | MODEL_KINDS | FUNCTIONS:
                    self.err(f"{name} is a DQL word and cannot name a column", tok)
                self.expect("IDENT", "AS")
                p.derives.append({"name": name, "value": self.derive_value(), "line": tok.line})
            elif self.is_("IDENT", "DROP") or self.is_("IDENT", "KEEP"):
                which = self.take().value
                names = [self.column_name()]
                while self.is_("PUNCT", ","):
                    self.take()
                    names.append(self.column_name())
                (p.drop if which == "DROP" else p.keep).extend(names)
            elif self.is_("IDENT", "DEDUP"):
                self.take()
                if p.dedup is not None:
                    self.err("only one DEDUP statement is allowed", tok)
                col = self.column_name()
                above = 0.95
                if self.is_("IDENT", "ABOVE"):
                    self.take()
                    num = self.expect("NUM")
                    above = float(num.value)
                    if not 0.5 <= above <= 1:
                        self.err("DEDUP ... ABOVE takes a similarity from 0.5 to 1, e.g. 0.95", num)
                p.dedup = {"column": col, "above": above, "line": tok.line}
            else:
                self.err(f"expected FILTER, DERIVE, DROP, KEEP or DEDUP, found {tok.value!r}")
        return p

    def column_name(self) -> str:
        if self.is_("COL"):
            return self.take().value
        tok = self.expect("IDENT")
        if tok.value in KEYWORDS:
            self.err(f"{tok.raw or tok.value} is a DQL word: write the column in braces, {{{tok.raw or tok.value}}}", tok)
        return tok.raw or tok.value

    def derive_value(self) -> dict:
        tok = self.t
        if tok.kind == "IDENT" and tok.value in MODEL_KINDS:
            kind = self.take().value
            self.expect("PUNCT", "(")
            s = self.expect("SENT")
            node = {"id": self.nid(), "type": "model", "kind": kind.lower(), "text": s.value,
                    "columns": sentence_columns(s.value)}
            if not node["columns"]:
                self.err("name the column(s) this description is about, e.g. {text}", s)
            if kind == "CATEGORY":
                self.expect("PUNCT", ",")
                node["labels"] = self.str_list()
                if len(node["labels"]) < 2:
                    self.err("a CATEGORY needs at least two labels", tok)
            self.expect("PUNCT", ")")
            return node
        if tok.kind == "IDENT" and tok.value in {"RESIZE", "GRAYSCALE"}:
            fn = self.take().value
            self.expect("PUNCT", "(")
            col = self.expect("COL").value
            node = {"id": self.nid(), "type": "image_op", "op": fn.lower(), "column": col}
            if fn == "RESIZE":
                self.expect("PUNCT", ",")
                node["size"] = int(float(self.expect("NUM").value))
            self.expect("PUNCT", ")")
            return node
        if tok.kind == "IDENT" and tok.value in {"FACTUAL", "SUPPORTED"}:
            return self.atom()
        return self.value()

    def str_list(self) -> list[str]:
        self.expect("PUNCT", "[")
        items = [self.expect("STR").value]
        while self.is_("PUNCT", ","):
            self.take()
            items.append(self.expect("STR").value)
        self.expect("PUNCT", "]")
        return items

    def or_(self) -> dict:
        left = self.and_()
        kids = [left]
        while self.is_("IDENT", "OR"):
            self.take()
            kids.append(self.and_())
        return kids[0] if len(kids) == 1 else {"id": self.nid(), "type": "or", "children": kids}

    def and_(self) -> dict:
        kids = [self.not_()]
        while self.is_("IDENT", "AND"):
            self.take()
            kids.append(self.not_())
        return kids[0] if len(kids) == 1 else {"id": self.nid(), "type": "and", "children": kids}

    def not_(self) -> dict:
        if self.is_("IDENT", "NOT"):
            self.take()
            return {"id": self.nid(), "type": "not", "child": self.not_()}
        return self.atom()

    def atom(self) -> dict:
        tok = self.t
        if self.is_("PUNCT", "("):
            self.take()
            node = self.or_()
            self.expect("PUNCT", ")")
            return node
        if tok.kind == "SENT":
            self.take()
            cols = sentence_columns(tok.value)
            if not cols:
                self.err("name the column(s) this sentence is about, e.g. \"{text} is written in Spanish\"", tok)
            return {"id": self.nid(), "type": "sentence", "text": tok.value, "columns": cols}
        if tok.kind == "IDENT" and tok.value in {"FACTUAL", "SUPPORTED"}:
            self.take()
            self.expect("PUNCT", "(")
            col = self.expect("COL").value
            self.expect("PUNCT", ")")
            return {"id": self.nid(), "type": "factual", "mode": tok.value.lower(), "column": col, "columns": [col]}
        if tok.kind == "IDENT" and tok.value in {"TRUE", "FALSE"}:
            self.take()
            return {"id": self.nid(), "type": "const", "value": tok.value == "TRUE"}
        left = self.value()
        if self.is_("OP") or self.is_("IDENT", "CONTAINS") or self.is_("IDENT", "IN"):
            op = self.take().value
            right = self.str_list_value() if op == "IN" else self.value()
            return {"id": self.nid(), "type": "compare", "op": op, "left": left, "right": right}
        if left["type"] == "column":
            # a bare boolean column, e.g. a DERIVE ... AS BOOLEAN(...)
            return {"id": self.nid(), "type": "compare", "op": "=", "left": left,
                    "right": {"type": "literal", "value": True}}
        self.err("expected a sentence, FACTUAL(...), or a comparison", tok)

    def str_list_value(self) -> dict:
        self.expect("PUNCT", "[")
        vals = [self.literal()]
        while self.is_("PUNCT", ","):
            self.take()
            vals.append(self.literal())
        self.expect("PUNCT", "]")
        return {"type": "literal", "value": vals}

    def literal(self):
        tok = self.take()
        if tok.kind == "STR":
            return tok.value
        if tok.kind == "NUM":
            return float(tok.value) if "." in tok.value else int(tok.value)
        self.err("expected a string or a number", tok)

    def value(self) -> dict:
        tok = self.t
        if tok.kind == "COL":
            self.take()
            return {"type": "column", "name": tok.value}
        if tok.kind in {"STR", "NUM"}:
            return {"type": "literal", "value": self.literal()}
        if tok.kind == "IDENT" and tok.value in {"TRUE", "FALSE"}:
            self.take()
            return {"type": "literal", "value": tok.value == "TRUE"}
        if tok.kind == "IDENT" and tok.value in {"LENGTH", "WORDS", "WIDTH", "HEIGHT"}:
            fn = self.take().value
            self.expect("PUNCT", "(")
            col = self.expect("COL").value
            self.expect("PUNCT", ")")
            return {"type": "func", "fn": fn.lower(), "column": col}
        if tok.kind == "PUNCT" and tok.value == "[":
            return self.str_list_value()
        self.err(f"expected a value such as {{column}}, a number or 'text', found {tok.value or 'the end'!r}")


def parse(src: str) -> Program:
    p = Parser(src)
    prog = p.program()
    return prog


def walk(node: dict):
    if not node:
        return
    yield node
    for k in node.get("children", []):
        yield from walk(k)
    if "child" in node:
        yield from walk(node["child"])


def referenced_columns(node: dict) -> set[str]:
    cols = set()
    for n in walk(node):
        cols.update(n.get("columns", []))
        for side in ("left", "right"):
            v = n.get(side)
            if isinstance(v, dict) and v.get("column"):
                cols.add(v["column"])
            if isinstance(v, dict) and v.get("type") == "column":
                cols.add(v["name"])
    return cols


def validate(prog: Program, schema: dict[str, str]) -> list[str]:
    """Check column names and types against the dataset's schema: {name: text|number|image|audio|video|other}.
    Returns the list of problems, empty when the program can run."""
    problems = []
    types = dict(schema)
    for d in prog.derives:
        v = d["value"]
        if d["name"] in types:
            problems.append(f"DERIVE {d['name']}: a column with this name already exists")
        for c in value_columns(v):
            if c not in types:
                problems.append(f"DERIVE {d['name']}: unknown column {{{c}}}")
        if v["type"] == "factual" and types.get(v["column"]) not in (None, "text"):
            problems.append(f"DERIVE {d['name']}: {v['mode'].upper()} needs a text column, {{{v['column']}}} is {types[v['column']]}")
        if v["type"] == "image_op" and types.get(v["column"]) not in (None, "image"):
            problems.append(f"DERIVE {d['name']}: {v['op'].upper()} needs an image column, {{{v['column']}}} is {types[v['column']]}")
        types[d["name"]] = derive_type(v, types)
    if prog.filter:
        for c in sorted(referenced_columns(prog.filter)):
            if c not in types:
                problems.append(f"FILTER: unknown column {{{c}}}")
        for n in walk(prog.filter):
            if n["type"] == "factual" and types.get(n["column"]) not in (None, "text"):
                problems.append(f"{n['mode'].upper()}({{{n['column']}}}) needs a text column")
    if prog.dedup:
        c = prog.dedup["column"]
        if c not in types:
            problems.append(f"DEDUP: unknown column {{{c}}}")
        elif types[c] not in ("text", "image", "audio", "video"):
            problems.append(f"DEDUP needs a text, image, audio or video column, {{{c}}} is {types[c]}")
    for c in prog.drop + prog.keep:
        if c not in types:
            problems.append(f"unknown column {c} in {'DROP' if c in prog.drop else 'KEEP'}")
    return problems


def value_columns(v: dict) -> list[str]:
    if v.get("columns"):
        return list(v["columns"])
    if v.get("column"):
        return [v["column"]]
    if v.get("type") == "column":
        return [v["name"]]
    return []


def derive_type(v: dict, types: dict[str, str]) -> str:
    t = v["type"]
    if t == "model":
        return {"boolean": "boolean", "number": "number", "category": "text", "text": "text"}[v["kind"]]
    if t == "image_op":
        return "image"
    if t == "func":
        return "number"
    if t == "factual":
        return "boolean"
    if t == "column":
        return types.get(v["name"], "other")
    return "other"


def format_value(v: dict) -> str:
    t = v["type"]
    if t == "column":
        return "{%s}" % v["name"]
    if t == "literal":
        x = v["value"]
        if isinstance(x, list):
            return "[" + ", ".join(fmt_lit(i) for i in x) + "]"
        return fmt_lit(x)
    if t == "func":
        return f"{v['fn'].upper()}({{{v['column']}}})"
    return "?"


def fmt_lit(x) -> str:
    if isinstance(x, bool):
        return "TRUE" if x else "FALSE"
    if isinstance(x, str):
        return "'" + x.replace("'", "\\'") + "'"
    return str(x)
