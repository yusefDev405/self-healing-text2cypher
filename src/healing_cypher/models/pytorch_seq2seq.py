"""Fast vectorized PyTorch BiGRU + Luong Attention + Pointer-Generator Copy Seq2Seq for Text-to-Cypher."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from healing_cypher.models.tokenizer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    CypherVocabulary,
    detokenize_cypher,
    tokenize_cypher_text,
)


def extract_entity_links(
    question: str, entity_values: dict[str, dict[str, list[Any]]] | None
) -> list[str]:
    """Perform schema-grounded string linking between question mentions and graph entity index."""
    if not entity_values:
        return []
    matches: list[tuple[int, str]] = []
    q_lower = question.lower()
    for label, props in entity_values.items():
        for prop, vals in props.items():
            for v in vals:
                if isinstance(v, str) and len(v) >= 3 and v.lower() in q_lower:
                    matches.append((len(v), f"{label}.{prop}='{v}'"))
    matches.sort(key=lambda x: x[0], reverse=True)
    selected: list[str] = []
    seen_vals: list[str] = []
    for _, expr in matches:
        val_part = expr.split("=", 1)[1].strip("'")
        if any(
            val_part.lower() in sv.lower() and val_part.lower() != sv.lower()
            for sv in seen_vals
        ):
            continue
        if expr not in selected:
            selected.append(expr)
            seen_vals.append(val_part)
        if len(selected) >= 4:
            break
    return selected


def format_seq2seq_input(
    domain: str,
    compact_schema: str,
    question: str,
    entity_values: dict[str, dict[str, list[Any]]] | None = None,
) -> list[str]:
    """Build tokenized encoder input placing QUESTION and entity links before DOMAIN/SCHEMA."""
    links = extract_entity_links(question, entity_values)
    link_part = f" LINKS {' ; '.join(links)}" if links else ""
    text = f"QUESTION {question}{link_part} DOMAIN {domain} SCHEMA {compact_schema}"
    return tokenize_cypher_text(text)


class PyTorchCypherSeq2Seq(nn.Module):
    """Vectorized BiGRU + Luong Attention + Pointer-Generator Copy Seq2Seq."""

    def __init__(
        self,
        vocab: CypherVocabulary,
        embedding_dim: int = 96,
        hidden_dim: int = 192,
        num_layers: int = 1,
        dropout: float = 0.15,
        use_copy_gate: bool = True,
        max_src_len: int = 192,
        max_tgt_len: int = 64,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_copy_gate = use_copy_gate
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.nhead = nhead

        self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.drop = nn.Dropout(dropout)

        enc_h = hidden_dim // 2
        self.encoder = nn.GRU(
            embedding_dim,
            enc_h,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.decoder_gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctx_combine = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.vocab_out = nn.Linear(hidden_dim, self.vocab_size)
        self.copy_gate = nn.Linear(hidden_dim * 2 + embedding_dim, 1)

    def encode(
        self, src_base_ids: torch.Tensor, src_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.drop(self.embedding(src_base_ids))
        enc_out, h_n = self.encoder(emb)
        enc_out = enc_out * src_mask.unsqueeze(-1).float()
        layer_states = []
        for l_idx in range(self.num_layers):
            fwd = h_n[2 * l_idx]
            bwd = h_n[2 * l_idx + 1]
            layer_states.append(torch.tanh(self.init_proj(torch.cat([fwd, bwd], dim=-1))))
        dec_init = torch.stack(layer_states, dim=0)
        return enc_out, dec_init

    def _compute_distributions(
        self,
        dec_out: torch.Tensor,
        tgt_emb: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor,
        src_ext_ids: torch.Tensor,
        max_oov_count: int,
    ) -> torch.Tensor:
        # Vectorized Luong bilinear attention across all [B, T, S] in one batched op
        keys = self.attn_proj(dec_out)  # [B, T, H]
        scores = torch.bmm(keys, enc_out.transpose(1, 2))  # [B, T, S]
        scores = scores.masked_fill(~src_mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(scores, dim=-1)  # [B, T, S]
        context = torch.bmm(attn_weights, enc_out)  # [B, T, H]

        attentional_state = self.ctx_combine(torch.cat([dec_out, context], dim=-1))
        vocab_dist = F.softmax(self.vocab_out(attentional_state), dim=-1)  # [B, T, V]

        batch_size, tgt_len, _ = dec_out.shape
        if not self.use_copy_gate:
            if max_oov_count > 0:
                extra = vocab_dist.new_zeros((batch_size, tgt_len, max_oov_count))
                return torch.cat([vocab_dist, extra], dim=-1).clamp(min=1e-12)
            return vocab_dist.clamp(min=1e-12)

        p_gen = torch.sigmoid(self.copy_gate(torch.cat([dec_out, context, tgt_emb], dim=-1)))
        vocab_weighted = p_gen * vocab_dist
        if max_oov_count > 0:
            extra = vocab_weighted.new_zeros((batch_size, tgt_len, max_oov_count))
            extended_dist = torch.cat([vocab_weighted, extra], dim=-1)
        else:
            extended_dist = vocab_weighted

        copy_weighted = (1.0 - p_gen) * attn_weights
        src_index = src_ext_ids.unsqueeze(1).expand(batch_size, tgt_len, -1)
        final_dist = extended_dist.scatter_add(2, src_index, copy_weighted)
        return final_dist.clamp(min=1e-12)

    def forward(
        self,
        src_base_ids: torch.Tensor,
        src_ext_ids: torch.Tensor,
        src_mask: torch.Tensor,
        dec_in_ids: torch.Tensor,
        max_oov_count: int,
        teacher_forcing_ratio: float = 1.0,
    ) -> torch.Tensor:
        """Compute parallel vectorized step distributions [B, T, V + max_oov]."""
        del teacher_forcing_ratio
        enc_out, dec_init = self.encode(src_base_ids, src_mask)
        tgt_emb = self.drop(self.embedding(dec_in_ids))
        dec_out, _ = self.decoder_gru(tgt_emb, dec_init)
        return self._compute_distributions(
            dec_out, tgt_emb, enc_out, src_mask, src_ext_ids, max_oov_count
        )

    @torch.no_grad()
    def generate_cypher(
        self,
        domain: str,
        compact_schema: str,
        question: str,
        device: torch.device | str | None = None,
        entity_values: dict[str, dict[str, list[Any]]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Greedy-decode a Cypher query for one input example and measure latency."""
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        t0 = time.perf_counter()

        src_tokens = format_seq2seq_input(
            domain, compact_schema, question, entity_values=entity_values
        )
        base_ids, ext_ids, oov_tokens = self.vocab.encode_source(src_tokens, self.max_src_len)

        src_base_t = torch.tensor([base_ids], dtype=torch.long, device=dev)
        src_ext_t = torch.tensor([ext_ids], dtype=torch.long, device=dev)
        src_mask_t = torch.ones_like(src_base_t, dtype=torch.bool, device=dev)

        enc_out, dec_hidden = self.encode(src_base_t, src_mask_t)
        cur_in = torch.tensor([[BOS_ID]], dtype=torch.long, device=dev)
        decoded_ids: list[int] = []

        for _ in range(self.max_tgt_len):
            tgt_emb = self.embedding(cur_in)
            dec_out, dec_hidden = self.decoder_gru(tgt_emb, dec_hidden)
            dist = self._compute_distributions(
                dec_out, tgt_emb, enc_out, src_mask_t, src_ext_t, len(oov_tokens)
            )
            next_id = int(dist[0, 0].argmax(dim=-1).item())
            if next_id == EOS_ID:
                break
            decoded_ids.append(next_id)
            next_base = next_id if next_id < self.vocab_size else UNK_ID
            cur_in = torch.tensor([[next_base]], dtype=torch.long, device=dev)

        toks = self.vocab.decode_ids(decoded_ids, oov_tokens)
        cypher = detokenize_cypher(toks)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "prompt_tokens": len(src_tokens),
            "completion_tokens": len(toks),
            "latency_ms": latency_ms,
        }
        return cypher, meta

    def save_checkpoint(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab.state_dict(),
            "hparams": {
                "embedding_dim": self.embedding_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "use_copy_gate": self.use_copy_gate,
                "max_src_len": self.max_src_len,
                "max_tgt_len": self.max_tgt_len,
                "nhead": self.nhead,
            },
            "state_dict": self.state_dict(),
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: torch.device | str = "cpu"
    ) -> PyTorchCypherSeq2Seq:
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        vocab = CypherVocabulary.from_state_dict(payload["vocab"])
        hp = payload["hparams"]
        model = cls(
            vocab=vocab,
            embedding_dim=hp["embedding_dim"],
            hidden_dim=hp["hidden_dim"],
            num_layers=hp["num_layers"],
            use_copy_gate=hp["use_copy_gate"],
            max_src_len=hp["max_src_len"],
            max_tgt_len=hp["max_tgt_len"],
            nhead=hp.get("nhead", 4),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        return model
