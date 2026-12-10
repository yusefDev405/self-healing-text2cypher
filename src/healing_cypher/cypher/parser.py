"""Strict Cypher subset tokenizer and recursive-descent parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


class CypherSyntaxException(Exception):
    """Raised when a Cypher query fails lexical or grammatical validation."""

    def __init__(self, message: str, subtype: str = "syntax_error", position: int | None = None):
        super().__init__(message)
        self.message = message
        self.subtype = subtype
        self.position = position


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    pos: int
    raw: str = ""


# ----------------------------- AST Nodes -----------------------------


@dataclass
class Expr:
    pass


@dataclass
class LiteralExpr(Expr):
    value: Any


@dataclass
class ListExpr(Expr):
    items: list[Expr]


@dataclass
class VarExpr(Expr):
    name: str


@dataclass
class PropExpr(Expr):
    var: str
    prop: str


@dataclass
class FuncExpr(Expr):
    name: str
    arg: Expr | None  # None represents '*' for COUNT(*)
    distinct: bool = False


@dataclass
class UnaryExpr(Expr):
    op: str  # NOT, IS_NULL, IS_NOT_NULL
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str  # OR, AND, =, <>, <, >, <=, >=, IN, CONTAINS, STARTS_WITH, ENDS_WITH
    left: Expr
    right: Expr


@dataclass
class NodePattern:
    var: str | None
    label: str | None
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelPattern:
    var: str | None
    rel_types: list[str]
    direction: Literal["OUT", "IN", "BOTH"]
    properties: dict[str, Any] = field(default_factory=dict)
    min_hops: int = 1
    max_hops: int = 1


@dataclass
class PathPattern:
    nodes: list[NodePattern]
    rels: list[RelPattern]


@dataclass
class ReturnItem:
    expr: Expr
    alias: str | None = None
    raw_label: str = ""


@dataclass
class OrderItem:
    expr: Expr
    descending: bool = False


@dataclass
class CypherQueryAST:
    patterns: list[PathPattern]
    where: Expr | None
    distinct: bool
    return_items: list[ReturnItem]
    order_by: list[OrderItem]
    limit: int | None


# ----------------------------- Tokenizer -----------------------------

_KEYWORDS = {
    "MATCH",
    "WHERE",
    "RETURN",
    "ORDER",
    "BY",
    "ASC",
    "DESC",
    "LIMIT",
    "DISTINCT",
    "AS",
    "AND",
    "OR",
    "NOT",
    "IN",
    "CONTAINS",
    "STARTS",
    "ENDS",
    "WITH",
    "IS",
    "NULL",
    "TRUE",
    "FALSE",
    "COUNT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "COLLECT",
    "SELECT",
    "FROM",
    "GROUP",
    "HAVING",
    "JOIN",
}


def tokenize_cypher(text: str) -> list[Token]:
    """Tokenize a Cypher query string into typed tokens."""
    stripped = text.strip()
    if not stripped:
        raise CypherSyntaxException("Empty Cypher query.", subtype="empty_query", position=0)
    if "```" in stripped:
        raise CypherSyntaxException(
            "Markdown code fence found inside Cypher query.",
            subtype="markdown_fence",
            position=stripped.find("```"),
        )

    tokens: list[Token] = []
    i = 0
    n = len(stripped)

    while i < n:
        ch = stripped[i]
        if ch.isspace():
            i += 1
            continue

        # String literal ('...' or "...")
        if ch in ("'", '"'):
            quote = ch
            start = i
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                cur = stripped[i]
                if cur == "\\" and i + 1 < n:
                    buf.append(stripped[i + 1])
                    i += 2
                    continue
                if cur == quote:
                    closed = True
                    i += 1
                    break
                buf.append(cur)
                i += 1
            if not closed:
                raise CypherSyntaxException(
                    f"Unclosed string literal starting at position {start}.",
                    subtype="unclosed_string",
                    position=start,
                )
            tokens.append(Token("STRING", "".join(buf), start))
            continue

        # Two-character symbols
        two = stripped[i : i + 2]
        if two in ("<-", "->", "<>", "<=", ">=", "!=", "==", "..", "--"):
            if two == "==":
                raise CypherSyntaxException(
                    "Invalid equality operator '=='; Cypher uses '='.",
                    subtype="sql_operator",
                    position=i,
                )
            if two == "!=":
                raise CypherSyntaxException(
                    "Invalid inequality operator '!='; Cypher uses '<>'.",
                    subtype="sql_operator",
                    position=i,
                )
            tokens.append(Token("OP", two, i))
            i += 2
            continue

        # Negative number when '-' is followed immediately by digit AND preceded by operator/delim/keyword
        if ch == "-" and i + 1 < n and stripped[i + 1].isdigit():
            prev_kind = tokens[-1].kind if tokens else "START"
            prev_val = tokens[-1].value if tokens else ""
            if prev_kind in ("START", "OP", "KW", "COMMA", "LPAREN", "LBRACK", "LBRACE", "COLON"):
                start = i
                i += 1
                while i < n and stripped[i].isdigit():
                    i += 1
                if i < n and stripped[i] == "." and i + 1 < n and stripped[i + 1].isdigit():
                    i += 1
                    while i < n and stripped[i].isdigit():
                        i += 1
                    tokens.append(Token("NUMBER", float(stripped[start:i]), start))
                else:
                    tokens.append(Token("NUMBER", int(stripped[start:i]), start))
                continue

        # Positive number
        if ch.isdigit():
            start = i
            while i < n and stripped[i].isdigit():
                i += 1
            if i < n and stripped[i] == "." and i + 1 < n and stripped[i + 1].isdigit():
                i += 1
                while i < n and stripped[i].isdigit():
                    i += 1
                tokens.append(Token("NUMBER", float(stripped[start:i]), start))
            else:
                tokens.append(Token("NUMBER", int(stripped[start:i]), start))
            continue

        # Single-char delimiters & operators
        single_map = {
            "(": "LPAREN",
            ")": "RPAREN",
            "[": "LBRACK",
            "]": "RBRACK",
            "{": "LBRACE",
            "}": "RBRACE",
            ":": "COLON",
            ".": "DOT",
            ",": "COMMA",
            ";": "SEMI",
            "*": "STAR",
            "|": "PIPE",
            "-": "DASH",
            "=": "OP",
            "<": "OP",
            ">": "OP",
        }
        if ch in single_map:
            tokens.append(Token(single_map[ch], ch, i))
            i += 1
            continue

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (stripped[i].isalnum() or stripped[i] == "_"):
                i += 1
            word = stripped[start:i]
            upper = word.upper()
            if upper in _KEYWORDS:
                if upper == "TRUE":
                    tokens.append(Token("BOOL", True, start, word))
                elif upper == "FALSE":
                    tokens.append(Token("BOOL", False, start, word))
                elif upper == "NULL":
                    tokens.append(Token("NULL", None, start, word))
                else:
                    tokens.append(Token("KW", upper, start, word))
            else:
                tokens.append(Token("IDENT", word, start, word))
            continue

        raise CypherSyntaxException(
            f"Unexpected character '{ch}' at position {i}.",
            subtype="unexpected_char",
            position=i,
        )

    return tokens


# ----------------------------- Parser -----------------------------


class CypherParser:
    """Recursive-descent parser for a strict subset of openCypher."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token | None:
        idx = self.pos + offset
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return None

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def match_kw(self, kw: str) -> bool:
        tok = self.peek()
        if tok and tok.kind == "KW" and tok.value == kw:
            self.pos += 1
            return True
        return False

    def match_kind(self, kind: str, value: Any = None) -> Token | None:
        tok = self.peek()
        if tok and tok.kind == kind and (value is None or tok.value == value):
            self.pos += 1
            return tok
        return None

    def expect_ident_like(self, err_msg: str) -> str:
        tok = self.peek()
        if tok and tok.kind == "IDENT":
            self.pos += 1
            return str(tok.value)
        if tok and tok.kind == "KW" and tok.value in {
            "COUNT",
            "SUM",
            "AVG",
            "MIN",
            "MAX",
            "COLLECT",
            "START",
            "ENDS",
            "WITH",
            "BY",
            "IN",
            "IS",
        }:
            self.pos += 1
            return tok.raw or str(tok.value).lower()
        pos = tok.pos if tok else (self.tokens[-1].pos if self.tokens else 0)
        raise CypherSyntaxException(err_msg, subtype="unexpected_token", position=pos)

    def expect_kind(self, kind: str, value: Any = None, err_msg: str | None = None) -> Token:
        tok = self.peek()
        if not tok or tok.kind != kind or (value is not None and tok.value != value):
            pos = tok.pos if tok else (self.tokens[-1].pos if self.tokens else 0)
            got = f"'{tok.value}'" if tok else "end of query"
            msg = err_msg or f"Expected {value or kind}, got {got} at position {pos}."
            raise CypherSyntaxException(msg, subtype="unexpected_token", position=pos)
        self.pos += 1
        return tok

    def parse(self) -> CypherQueryAST:
        tok = self.peek()
        if tok and tok.kind == "KW" and tok.value == "SELECT":
            raise CypherSyntaxException(
                "SQL syntax 'SELECT' detected; Cypher requires 'MATCH ... RETURN ...'.",
                subtype="sql_leakage",
                position=tok.pos,
            )
        if not self.match_kw("MATCH"):
            pos = tok.pos if tok else 0
            raise CypherSyntaxException(
                "Cypher query must start with 'MATCH'.",
                subtype="missing_match",
                position=pos,
            )

        patterns = self._parse_pattern_list()

        where_expr: Expr | None = None
        if self.match_kw("WHERE"):
            where_expr = self._parse_or()

        if self.match_kw("GROUP"):
            raise CypherSyntaxException(
                "Cypher does not support 'GROUP BY'; grouping is implicit in RETURN.",
                subtype="sql_leakage",
                position=self.tokens[self.pos - 1].pos,
            )

        if not self.match_kw("RETURN"):
            cur = self.peek()
            pos = cur.pos if cur else (self.tokens[-1].pos if self.tokens else 0)
            raise CypherSyntaxException(
                "Expected 'RETURN' clause in Cypher query.",
                subtype="missing_return",
                position=pos,
            )

        distinct = self.match_kw("DISTINCT")
        return_items = self._parse_return_items()

        if self.match_kw("GROUP"):
            raise CypherSyntaxException(
                "Cypher does not support 'GROUP BY'; grouping is implicit in RETURN.",
                subtype="sql_leakage",
                position=self.tokens[self.pos - 1].pos,
            )

        order_by: list[OrderItem] = []
        if self.match_kw("ORDER"):
            if not self.match_kw("BY"):
                cur = self.peek()
                raise CypherSyntaxException(
                    "Expected 'BY' after 'ORDER'.",
                    subtype="malformed_order_by",
                    position=cur.pos if cur else 0,
                )
            order_by = self._parse_order_by()

        limit: int | None = None
        if self.match_kw("LIMIT"):
            num_tok = self.expect_kind(
                "NUMBER", err_msg="Expected non-negative integer after 'LIMIT'."
            )
            if not isinstance(num_tok.value, int) or num_tok.value < 0:
                raise CypherSyntaxException(
                    "LIMIT requires a non-negative integer.",
                    subtype="invalid_limit",
                    position=num_tok.pos,
                )
            limit = num_tok.value

        # Allow optional single trailing semicolon
        self.match_kind("SEMI")

        if self.peek() is not None:
            leftover = self.peek()
            assert leftover is not None
            raise CypherSyntaxException(
                f"Unexpected trailing token '{leftover.value}' at position {leftover.pos}.",
                subtype="trailing_tokens",
                position=leftover.pos,
            )

        return CypherQueryAST(
            patterns=patterns,
            where=where_expr,
            distinct=distinct,
            return_items=return_items,
            order_by=order_by,
            limit=limit,
        )

    def _parse_pattern_list(self) -> list[PathPattern]:
        patterns = [self._parse_path_pattern()]
        while self.match_kind("COMMA"):
            patterns.append(self._parse_path_pattern())
        return patterns

    def _parse_path_pattern(self) -> PathPattern:
        nodes = [self._parse_node_pattern()]
        rels: list[RelPattern] = []
        while self._starts_rel():
            rels.append(self._parse_rel_pattern())
            nodes.append(self._parse_node_pattern())
        return PathPattern(nodes=nodes, rels=rels)

    def _starts_rel(self) -> bool:
        tok = self.peek()
        if not tok:
            return False
        return (tok.kind == "DASH") or (tok.kind == "OP" and tok.value in ("<-", "--"))

    def _parse_node_pattern(self) -> NodePattern:
        self.expect_kind("LPAREN", err_msg="Expected '(' to start node pattern.")
        var: str | None = None
        label: str | None = None
        properties: dict[str, Any] = {}

        tok = self.peek()
        if tok and tok.kind == "IDENT":
            var = self.advance().value

        if self.match_kind("COLON"):
            lbl_tok = self.expect_kind("IDENT", err_msg="Expected node label after ':'.")
            label = lbl_tok.value

        if self.match_kind("LBRACE"):
            properties = self._parse_prop_map()

        if not self.match_kind("RPAREN"):
            cur = self.peek()
            pos = cur.pos if cur else (self.tokens[-1].pos if self.tokens else 0)
            raise CypherSyntaxException(
                f"Unclosed node pattern '(' missing ')' near position {pos}.",
                subtype="unbalanced_paren",
                position=pos,
            )
        return NodePattern(var=var, label=label, properties=properties)

    def _parse_prop_map(self) -> dict[str, Any]:
        props: dict[str, Any] = {}
        if self.match_kind("RBRACE"):
            return props
        while True:
            key_tok = self.expect_kind(
                "IDENT", err_msg="Expected property key identifier inside '{...}'."
            )
            self.expect_kind("COLON", err_msg="Expected ':' after property key inside '{...}'.")
            val_expr = self._parse_atom()
            if not isinstance(val_expr, LiteralExpr):
                raise CypherSyntaxException(
                    "Inline property map values must be literals.",
                    subtype="invalid_inline_property",
                    position=key_tok.pos,
                )
            props[key_tok.value] = val_expr.value
            if self.match_kind("COMMA"):
                continue
            if self.match_kind("RBRACE"):
                break
            cur = self.peek()
            pos = cur.pos if cur else 0
            raise CypherSyntaxException(
                f"Expected ',' or '}}' in property map at position {pos}.",
                subtype="unbalanced_brace",
                position=pos,
            )
        return props

    def _parse_rel_pattern(self) -> RelPattern:
        tok = self.peek()
        assert tok is not None

        # Shorthand edges without brackets: -->, <--, --
        if tok.kind == "OP" and tok.value == "--":
            self.advance()
            if self.match_kind("OP", ">"):
                return RelPattern(var=None, rel_types=[], direction="OUT")
            return RelPattern(var=None, rel_types=[], direction="BOTH")

        if tok.kind == "OP" and tok.value == "<-":
            self.advance()
            if self.match_kind("DASH"):
                return RelPattern(var=None, rel_types=[], direction="IN")
            if self.match_kind("LBRACK"):
                var, rel_types, props, min_h, max_h = self._parse_rel_bracket_body()
                if self.match_kind("OP", "->"):
                    raise CypherSyntaxException(
                        "Bidirectional relationship '<-[...]->' is not valid Cypher.",
                        subtype="malformed_arrow",
                        position=tok.pos,
                    )
                if not self.match_kind("DASH"):
                    cur = self.peek()
                    raise CypherSyntaxException(
                        "Expected '-' after '<-[...]' in incoming relationship.",
                        subtype="malformed_arrow",
                        position=cur.pos if cur else tok.pos,
                    )
                return RelPattern(
                    var=var,
                    rel_types=rel_types,
                    direction="IN",
                    properties=props,
                    min_hops=min_h,
                    max_hops=max_h,
                )
            raise CypherSyntaxException(
                "Malformed incoming relationship arrow '<-'.",
                subtype="malformed_arrow",
                position=tok.pos,
            )

        if tok.kind == "DASH":
            self.advance()
            if self.match_kind("OP", ">"):
                raise CypherSyntaxException(
                    "Invalid arrow '->'; Cypher relationships require '-->' or '-[:TYPE]->'.",
                    subtype="malformed_arrow",
                    position=tok.pos,
                )
            if self.match_kind("LBRACK"):
                var, rel_types, props, min_h, max_h = self._parse_rel_bracket_body()
                if self.match_kind("OP", "->"):
                    return RelPattern(
                        var=var,
                        rel_types=rel_types,
                        direction="OUT",
                        properties=props,
                        min_hops=min_h,
                        max_hops=max_h,
                    )
                if self.match_kind("DASH"):
                    return RelPattern(
                        var=var,
                        rel_types=rel_types,
                        direction="BOTH",
                        properties=props,
                        min_hops=min_h,
                        max_hops=max_h,
                    )
                cur = self.peek()
                raise CypherSyntaxException(
                    "Relationship bracket '-[...]' must end with '->' or '-'.",
                    subtype="malformed_arrow",
                    position=cur.pos if cur else tok.pos,
                )
            raise CypherSyntaxException(
                "Expected '[' or '-' after '-' in relationship pattern.",
                subtype="malformed_arrow",
                position=tok.pos,
            )

        raise CypherSyntaxException(
            f"Unexpected relationship token '{tok.value}' at position {tok.pos}.",
            subtype="malformed_arrow",
            position=tok.pos,
        )

    def _parse_rel_bracket_body(
        self,
    ) -> tuple[str | None, list[str], dict[str, Any], int, int]:
        var: str | None = None
        rel_types: list[str] = []
        props: dict[str, Any] = {}
        min_h = 1
        max_h = 1

        tok = self.peek()
        if tok and tok.kind == "IDENT":
            # Check for missing colon like -[AUTHORED]-> vs -[r:AUTHORED]->
            nxt = self.peek(1)
            if nxt and nxt.kind == "RBRACK" and tok.value.isupper():
                raise CypherSyntaxException(
                    f"Missing ':' before relationship type '{tok.value}'; use '[:{tok.value}]'.",
                    subtype="missing_rel_colon",
                    position=tok.pos,
                )
            var = self.advance().value

        if self.match_kind("COLON"):
            rt_tok = self.expect_kind("IDENT", err_msg="Expected relationship type after ':'.")
            rel_types.append(rt_tok.value)
            while self.match_kind("PIPE"):
                self.match_kind("COLON")
                extra_tok = self.expect_kind("IDENT", err_msg="Expected relationship type after '|'.")
                rel_types.append(extra_tok.value)

        if self.match_kind("STAR"):
            min_h, max_h = self._parse_var_length()

        if self.match_kind("LBRACE"):
            props = self._parse_prop_map()

        if not self.match_kind("RBRACK"):
            cur = self.peek()
            pos = cur.pos if cur else 0
            raise CypherSyntaxException(
                f"Unclosed relationship bracket '[' missing ']' near position {pos}.",
                subtype="unbalanced_bracket",
                position=pos,
            )
        return var, rel_types, props, min_h, max_h

    def _parse_var_length(self) -> tuple[int, int]:
        tok = self.peek()
        if tok and tok.kind == "NUMBER" and isinstance(tok.value, int):
            self.advance()
            if self.match_kind("OP", ".."):
                end_tok = self.peek()
                if end_tok and end_tok.kind == "NUMBER" and isinstance(end_tok.value, int):
                    self.advance()
                    return tok.value, end_tok.value
                return tok.value, 5
            return tok.value, tok.value
        if self.match_kind("OP", ".."):
            end_tok = self.expect_kind("NUMBER", err_msg="Expected integer upper bound after '..'.")
            return 1, int(end_tok.value)
        return 1, 5

    # ----------------------------- Expressions -----------------------------

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.match_kw("OR"):
            right = self._parse_and()
            left = BinaryExpr("OR", left, right)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_not()
        while self.match_kw("AND"):
            right = self._parse_not()
            left = BinaryExpr("AND", left, right)
        return left

    def _parse_not(self) -> Expr:
        if self.match_kw("NOT"):
            return UnaryExpr("NOT", self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> Expr:
        left = self._parse_atom()

        if self.match_kw("IS"):
            if self.match_kw("NOT"):
                self.expect_kind("NULL", err_msg="Expected 'NULL' after 'IS NOT'.")
                return UnaryExpr("IS_NOT_NULL", left)
            self.expect_kind("NULL", err_msg="Expected 'NULL' after 'IS'.")
            return UnaryExpr("IS_NULL", left)

        if self.match_kw("CONTAINS"):
            return BinaryExpr("CONTAINS", left, self._parse_atom())

        if self.match_kw("STARTS"):
            if not self.match_kw("WITH"):
                raise CypherSyntaxException("Expected 'WITH' after 'STARTS'.", subtype="syntax_error")
            return BinaryExpr("STARTS_WITH", left, self._parse_atom())

        if self.match_kw("ENDS"):
            if not self.match_kw("WITH"):
                raise CypherSyntaxException("Expected 'WITH' after 'ENDS'.", subtype="syntax_error")
            return BinaryExpr("ENDS_WITH", left, self._parse_atom())

        if self.match_kw("IN"):
            return BinaryExpr("IN", left, self._parse_atom())

        tok = self.peek()
        if tok and tok.kind == "OP" and tok.value in ("=", "<>", "<", ">", "<=", ">="):
            op = self.advance().value
            right = self._parse_atom()
            return BinaryExpr(op, left, right)

        return left

    def _parse_atom(self) -> Expr:
        tok = self.peek()
        if tok is None:
            raise CypherSyntaxException(
                "Unexpected end of query while parsing expression.",
                subtype="unexpected_eof",
                position=self.tokens[-1].pos if self.tokens else 0,
            )

        if tok.kind in ("STRING", "NUMBER", "BOOL", "NULL"):
            self.advance()
            return LiteralExpr(tok.value)

        if tok.kind == "LBRACK":
            self.advance()
            items: list[Expr] = []
            if not self.match_kind("RBRACK"):
                while True:
                    items.append(self._parse_atom())
                    if self.match_kind("COMMA"):
                        continue
                    self.expect_kind("RBRACK", err_msg="Expected ']' to close list literal.")
                    break
            return ListExpr(items)

        if tok.kind == "LPAREN":
            self.advance()
            expr = self._parse_or()
            self.expect_kind("RPAREN", err_msg="Expected ')' to close parenthesized expression.")
            return expr

        if tok.kind == "KW" and tok.value in ("COUNT", "SUM", "AVG", "MIN", "MAX", "COLLECT"):
            nxt = self.peek(1)
            if nxt and nxt.kind == "LPAREN":
                fn_name = self.advance().value
                self.expect_kind("LPAREN", err_msg=f"Expected '(' after function {fn_name}.")
                distinct = self.match_kw("DISTINCT")
                if fn_name == "COUNT" and self.match_kind("STAR"):
                    self.expect_kind("RPAREN", err_msg="Expected ')' after COUNT(*).")
                    return FuncExpr(fn_name, None, distinct=distinct)
                arg = self._parse_atom()
                self.expect_kind("RPAREN", err_msg=f"Expected ')' to close {fn_name}(...).")
                return FuncExpr(fn_name, arg, distinct=distinct)
            self.advance()
            return VarExpr(tok.raw or str(tok.value).lower())

        if tok.kind == "IDENT":
            ident = self.advance().value
            if self.match_kind("DOT"):
                prop_name = self.expect_ident_like(
                    f"Expected property name after '{ident}.'."
                )
                return PropExpr(ident, prop_name)
            return VarExpr(ident)

        raise CypherSyntaxException(
            f"Unexpected token '{tok.value}' in expression at position {tok.pos}.",
            subtype="unexpected_token",
            position=tok.pos,
        )

    def _parse_return_items(self) -> list[ReturnItem]:
        items: list[ReturnItem] = []
        while True:
            expr = self._parse_atom()
            alias: str | None = None
            if self.match_kw("AS"):
                alias = self.expect_ident_like("Expected alias identifier after 'AS'.")
            items.append(ReturnItem(expr=expr, alias=alias, raw_label=format_expr(expr)))
            if not self.match_kind("COMMA"):
                break
        return items

    def _parse_order_by(self) -> list[OrderItem]:
        items: list[OrderItem] = []
        while True:
            expr = self._parse_atom()
            descending = False
            if self.match_kw("DESC"):
                descending = True
            elif self.match_kw("ASC"):
                descending = False
            items.append(OrderItem(expr=expr, descending=descending))
            if not self.match_kind("COMMA"):
                break
        return items


def format_expr(expr: Expr) -> str:
    """Format an AST expression back to canonical Cypher display text."""
    if isinstance(expr, LiteralExpr):
        return repr(expr.value)
    if isinstance(expr, VarExpr):
        return expr.name
    if isinstance(expr, PropExpr):
        return f"{expr.var}.{expr.prop}"
    if isinstance(expr, FuncExpr):
        if expr.arg is None:
            return f"{expr.name}(*)"
        prefix = "DISTINCT " if expr.distinct else ""
        return f"{expr.name}({prefix}{format_expr(expr.arg)})"
    if isinstance(expr, ListExpr):
        return "[" + ", ".join(format_expr(x) for x in expr.items) + "]"
    if isinstance(expr, UnaryExpr):
        return f"{expr.op}({format_expr(expr.operand)})"
    if isinstance(expr, BinaryExpr):
        return f"({format_expr(expr.left)} {expr.op} {format_expr(expr.right)})"
    return str(expr)


def parse_cypher(query: str) -> CypherQueryAST:
    """Tokenize and parse a Cypher query into a CypherQueryAST."""
    tokens = tokenize_cypher(query)
    return CypherParser(tokens).parse()
