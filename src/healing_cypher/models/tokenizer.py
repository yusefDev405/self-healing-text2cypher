"""Cypher-aware word/symbol tokenizer with pointer-copy vocabulary support."""

from __future__ import annotations

import re
from collections import Counter

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

# Match multi-char Cypher arrows/operators, alphanumeric_underscore words, floats, or single symbols
_TOKEN_RE = re.compile(
    r"<-|->|<>|<=|>=|\.\.|"
    r"\d+\.\d+|"
    r"[A-Za-z_][A-Za-z0-9_]*|"
    r"\d+|"
    r"[()\[\]{}:.,'\"=<>\-*|/]"
)

_CYPHER_KEYWORDS = {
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
}


def tokenize_cypher_text(text: str) -> list[str]:
    """Tokenize natural-language questions, schemas, or Cypher queries cleanly."""
    return _TOKEN_RE.findall(text)


def detokenize_cypher(tokens: list[str]) -> str:
    """Reconstruct readable, parser-valid Cypher from a list of Cypher tokens."""
    out: list[str] = []
    in_quote: str | None = None
    in_brace = False
    in_rel_bracket = False
    n = len(tokens)

    for i, tok in enumerate(tokens):
        if tok in SPECIAL_TOKENS:
            continue
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < n else ""

        if tok in ("'", '"'):
            if in_quote is None:
                # Opening quote
                if out and prev not in ("(", "[", "{", " ", "'", '"'):
                    if prev in (":", "=", "<>", "<", ">", "<=", ">=", ","):
                        out.append(" ")
                    elif prev.upper() in _CYPHER_KEYWORDS:
                        out.append(" ")
                out.append(tok)
                in_quote = tok
            elif in_quote == tok:
                # Closing quote
                out.append(tok)
                in_quote = None
            else:
                out.append(tok)
            continue

        if in_quote is not None:
            # Inside string literal: join words with spaces, but keep '-' inside hyphenated words
            if not out or out[-1] == in_quote:
                out.append(tok)
            elif tok == "-" or prev == "-":
                out.append(tok)
            else:
                out.append(" " + tok)
            continue

        # Track brace/bracket context
        if tok == "{":
            in_brace = True
            if out and prev not in ("(", " "):
                out.append(" ")
            out.append(tok)
            continue
        if tok == "}":
            in_brace = False
            out.append(tok)
            continue
        if tok == "[":
            in_rel_bracket = True
            out.append(tok)
            continue
        if tok == "]":
            in_rel_bracket = False
            out.append(tok)
            continue

        upper = tok.upper()
        prev_upper = prev.upper() if prev else ""

        if not out:
            out.append(tok)
            continue

        # No space immediately after opening wrappers or dot or unary dash
        if prev in ("(", "[", "{", ".", "<-", "->"):
            out.append(tok)
            continue

        # Inside {key: val}: space after ':' and ','
        if in_brace and prev == ":":
            out.append(" " + tok)
            continue

        if tok in (".", ")", "]", ",", ":", "<-", "->"):
            if tok == ":" and prev_upper in _CYPHER_KEYWORDS:
                out.append(" " + tok)
            else:
                out.append(tok)
            continue

        if tok == "-":
            # Relationship dash vs hyphen
            if prev in (")", "]"):
                out.append(tok)
            else:
                out.append(" " + tok)
            continue

        if prev == "-":
            if tok == "[":
                out.append(tok)
            elif in_rel_bracket:
                out.append(tok)
            elif prev_upper in _CYPHER_KEYWORDS:
                out.append(tok)
            else:
                out.append(tok)
            continue

        if prev == ":":
            out.append(tok)
            continue

        if prev == ",":
            out.append(" " + tok)
            continue

        if tok == "(" and prev_upper in ("COUNT", "SUM", "AVG", "MIN", "MAX", "COLLECT"):
            out.append(tok)
            continue

        if tok in ("=", "<>", "<", ">", "<=", ">="):
            out.append(" " + tok)
            continue

        if prev in ("=", "<>", "<", ">", "<=", ">="):
            out.append(" " + tok)
            continue

        if upper in _CYPHER_KEYWORDS or prev_upper in _CYPHER_KEYWORDS:
            out.append(" " + tok)
            continue

        if prev in (")", "}", "]"):
            out.append(" " + tok)
            continue

        out.append(" " + tok)

    text = "".join(out).strip()
    # Clean up common spacing around arrows: ) -[:REL]-> ( -> )-[:REL]->(
    text = re.sub(r"\)\s*-\[", ")-[", text)
    text = re.sub(r"\]->\s*\(", "]->(", text)
    text = re.sub(r"\)\s*<-\[", ")<-[", text)
    text = re.sub(r"\]-\s*\(", "]-(", text)
    text = re.sub(r"\)\s*-\s*\(", ")-(", text)
    return text


class CypherVocabulary:
    """Bidirectional token vocabulary with dynamic OOV copy indexing."""

    def __init__(self, token_to_id: dict[str, int] | None = None) -> None:
        if token_to_id is None:
            self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        else:
            self.token_to_id = dict(token_to_id)
        self.id_to_token: list[str] = [""] * len(self.token_to_id)
        for tok, idx in self.token_to_id.items():
            self.id_to_token[idx] = tok

    def __len__(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def build(cls, sequences: list[list[str]], min_freq: int = 1) -> CypherVocabulary:
        counts: Counter[str] = Counter()
        for seq in sequences:
            counts.update(seq)
        token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for tok, cnt in sorted(counts.items()):
            if cnt >= min_freq and tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)
        return cls(token_to_id)

    def encode_source(self, tokens: list[str], max_len: int) -> tuple[list[int], list[int], list[str]]:
        """Encode source tokens returning (base_ids, extended_ids, oov_tokens)."""
        trimmed = tokens[:max_len]
        base_ids: list[int] = []
        ext_ids: list[int] = []
        oov_tokens: list[str] = []
        oov_map: dict[str, int] = {}
        vocab_size = len(self)

        for tok in trimmed:
            if tok in self.token_to_id:
                tid = self.token_to_id[tok]
                base_ids.append(tid)
                ext_ids.append(tid)
            else:
                base_ids.append(UNK_ID)
                if tok not in oov_map:
                    oov_map[tok] = vocab_size + len(oov_tokens)
                    oov_tokens.append(tok)
                ext_ids.append(oov_map[tok])
        return base_ids, ext_ids, oov_tokens

    def encode_target(
        self, tokens: list[str], oov_tokens: list[str], max_len: int
    ) -> tuple[list[int], list[int]]:
        """Encode target tokens returning (dec_input_base_ids, target_ext_ids)."""
        trimmed = tokens[: max_len - 1]
        oov_lookup = {tok: len(self) + idx for idx, tok in enumerate(oov_tokens)}

        dec_in: list[int] = [BOS_ID]
        tgt_out: list[int] = []
        for tok in trimmed:
            if tok in self.token_to_id:
                tid = self.token_to_id[tok]
                dec_in.append(tid)
                tgt_out.append(tid)
            elif tok in oov_lookup:
                dec_in.append(UNK_ID)
                tgt_out.append(oov_lookup[tok])
            else:
                dec_in.append(UNK_ID)
                tgt_out.append(UNK_ID)
        tgt_out.append(EOS_ID)
        return dec_in, tgt_out

    def decode_ids(self, ids: list[int], oov_tokens: list[str]) -> list[str]:
        vocab_size = len(self)
        words: list[str] = []
        for idx in ids:
            if idx == EOS_ID:
                break
            if idx in (PAD_ID, BOS_ID):
                continue
            if idx < vocab_size:
                words.append(self.id_to_token[idx])
            else:
                oov_idx = idx - vocab_size
                if 0 <= oov_idx < len(oov_tokens):
                    words.append(oov_tokens[oov_idx])
                else:
                    words.append(UNK_TOKEN)
        return words

    def state_dict(self) -> dict[str, int]:
        return dict(self.token_to_id)

    @classmethod
    def from_state_dict(cls, state: dict[str, int]) -> CypherVocabulary:
        return cls(state)
