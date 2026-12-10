"""Training loop for PyTorchCypherSeq2Seq with scheduled teacher forcing and pointer-copy loss."""

from __future__ import annotations

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from healing_cypher.config import ProjectConfig
from healing_cypher.data.dataset import Text2CypherExample
from healing_cypher.models.pytorch_seq2seq import PyTorchCypherSeq2Seq, format_seq2seq_input
from healing_cypher.models.tokenizer import (
    PAD_ID,
    UNK_ID,
    CypherVocabulary,
    tokenize_cypher_text,
)


@dataclass
class EpochMetrics:
    epoch: int
    loss: float
    token_accuracy: float
    teacher_forcing_ratio: float
    elapsed_seconds: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_training_vocabulary(
    examples: list[Text2CypherExample],
    entity_values_by_domain: dict[str, dict[str, dict[str, list[Any]]]] | None = None,
) -> CypherVocabulary:
    """Build CypherVocabulary keeping structural/question tokens while leaving rare quoted entities OOV for copy."""
    from collections import Counter

    counts: Counter[str] = Counter()
    always_keep: set[str] = set()

    for ex in examples:
        ev = entity_values_by_domain.get(ex.domain) if entity_values_by_domain else None
        src_toks = format_seq2seq_input(ex.domain, ex.compact_schema, ex.question, entity_values=ev)
        # Keep structural schema/question tokens (except quoted string literal contents)
        in_q = False
        for tok in src_toks:
            if tok == "'":
                in_q = not in_q
                always_keep.add(tok)
            elif not in_q:
                always_keep.add(tok)
        c_toks = tokenize_cypher_text(ex.gold_cypher)

        # Tokens outside single quotes in Cypher are structural/schema/keywords -> always keep,
        # except numeric literals which should also pass through copy counts when rare
        in_quote = False
        for tok in c_toks:
            if tok == "'":
                in_quote = not in_quote
                always_keep.add(tok)
            elif in_quote or tok.replace(".", "", 1).isdigit():
                counts[tok] += 1
            else:
                always_keep.add(tok)

    # Always keep Cypher syntax & structural keywords
    cypher_core = {
        "MATCH", "WHERE", "RETURN", "ORDER", "BY", "ASC", "DESC", "LIMIT",
        "DISTINCT", "AS", "AND", "OR", "NOT", "IN", "CONTAINS", "TRUE", "FALSE",
        "COUNT", "SUM", "AVG", "MIN", "MAX", "COLLECT", "LINKS",
        "(", ")", "[", "]", "{", "}", ":", ".", ",", "'", '"', ";",
        "=", "<>", "<", ">", "<=", ">=", "-", "->", "<-",
        "a", "c", "d", "e", "g", "m", "p", "r", "s", "t", "v",
        "a1", "a2", "e1", "e2", "m1", "m2", "p1", "p2", "v1", "v2", "vp",
    }
    always_keep.update(cypher_core)

    from healing_cypher.models.tokenizer import SPECIAL_TOKENS

    token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for tok in sorted(always_keep):
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    for tok, cnt in sorted(counts.items()):
        if cnt >= 2 and tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    return CypherVocabulary(token_to_id)


def _preencode_examples(
    examples: list[Text2CypherExample],
    vocab: CypherVocabulary,
    max_src_len: int,
    max_tgt_len: int,
    entity_values_by_domain: dict[str, dict[str, dict[str, list[Any]]]] | None = None,
) -> list[tuple[list[int], list[int], list[int], list[int], int]]:
    encoded = []
    for ex in examples:
        ev = entity_values_by_domain.get(ex.domain) if entity_values_by_domain else None
        src_toks = format_seq2seq_input(ex.domain, ex.compact_schema, ex.question, entity_values=ev)
        tgt_toks = tokenize_cypher_text(ex.gold_cypher)
        src_base, src_ext, oov = vocab.encode_source(src_toks, max_src_len)
        dec_in, tgt_out = vocab.encode_target(tgt_toks, oov, max_tgt_len)
        encoded.append((src_base, src_ext, dec_in, tgt_out, len(oov)))
    return encoded


def _collate_encoded_batch(
    encoded: list[tuple[list[int], list[int], list[int], list[int], int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    b_size = len(encoded)
    s_len = max(len(x[0]) for x in encoded)
    t_len = max(len(x[2]) for x in encoded)
    max_oov = max(x[4] for x in encoded)

    src_base_rows = [sb + [PAD_ID] * (s_len - len(sb)) for sb, _, _, _, _ in encoded]
    src_ext_rows = [se + [PAD_ID] * (s_len - len(se)) for _, se, _, _, _ in encoded]
    src_mask_rows = [[True] * len(sb) + [False] * (s_len - len(sb)) for sb, _, _, _, _ in encoded]
    # Mild decoder-input UNK dropout (15%) on non-special tokens helps copy multi-word unseen entities
    dec_in_rows = []
    for _, _, di, _, _ in encoded:
        row = [
            (UNK_ID if (i > 0 and tok > 3 and random.random() < 0.12) else tok)
            for i, tok in enumerate(di)
        ]
        dec_in_rows.append(row + [PAD_ID] * (t_len - len(di)))
    tgt_out_rows = [to + [PAD_ID] * (t_len - len(to)) for _, _, _, to, _ in encoded]

    return (
        torch.tensor(src_base_rows, dtype=torch.long, device=device),
        torch.tensor(src_ext_rows, dtype=torch.long, device=device),
        torch.tensor(src_mask_rows, dtype=torch.bool, device=device),
        torch.tensor(dec_in_rows, dtype=torch.long, device=device),
        torch.tensor(tgt_out_rows, dtype=torch.long, device=device),
        max_oov,
    )


def train_pytorch_seq2seq(
    train_examples: list[Text2CypherExample],
    cfg: ProjectConfig,
    device: str | torch.device | None = None,
    history_csv_path: str | Path | None = None,
    entity_values_by_domain: dict[str, dict[str, dict[str, list[Any]]]] | None = None,
) -> tuple[PyTorchCypherSeq2Seq, list[EpochMetrics]]:
    """Train PyTorchCypherSeq2Seq on train_examples and return (model, epoch_history)."""
    set_seed(cfg.seed)
    dev = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    vocab = build_training_vocabulary(train_examples, entity_values_by_domain=entity_values_by_domain)
    model = PyTorchCypherSeq2Seq(
        vocab=vocab,
        embedding_dim=cfg.model.embedding_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        use_copy_gate=cfg.model.use_copy_gate,
        max_src_len=cfg.model.max_src_len,
        max_tgt_len=cfg.model.max_tgt_len,
    ).to(dev)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.training.epochs), eta_min=1e-4
    )

    history: list[EpochMetrics] = []
    preencoded = _preencode_examples(
        train_examples,
        vocab,
        cfg.model.max_src_len,
        cfg.model.max_tgt_len,
        entity_values_by_domain=entity_values_by_domain,
    )
    indices = list(range(len(preencoded)))
    epochs = cfg.training.epochs
    batch_size = cfg.training.batch_size

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        random.shuffle(indices)

        if epochs > 1:
            frac = (epoch - 1) / (epochs - 1)
        else:
            frac = 1.0
        tf_ratio = (
            cfg.training.teacher_forcing_start
            + frac * (cfg.training.teacher_forcing_end - cfg.training.teacher_forcing_start)
        )

        total_loss = 0.0
        total_tokens = 0
        correct_tokens = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [preencoded[i] for i in batch_idx]
            src_base, src_ext, src_mask, dec_in, tgt_out, max_oov = _collate_encoded_batch(
                batch, dev
            )

            optimizer.zero_grad()
            probs = model(
                src_base,
                src_ext,
                src_mask,
                dec_in,
                max_oov_count=max_oov,
                teacher_forcing_ratio=tf_ratio,
            )  # [B, T, V_ext]

            log_probs = torch.log(probs.clamp(min=1e-12))
            flat_log_probs = log_probs.view(-1, log_probs.size(-1))
            flat_targets = tgt_out.view(-1)
            mask = flat_targets != PAD_ID

            nll = nn.functional.nll_loss(
                flat_log_probs, flat_targets, ignore_index=PAD_ID, reduction="sum"
            )
            smooth = cfg.training.label_smoothing
            if smooth > 0.0 and mask.any():
                uniform_loss = -flat_log_probs[mask].mean(dim=-1).sum()
                loss = ((1.0 - smooth) * nll + smooth * uniform_loss) / mask.sum()
            else:
                loss = nll / mask.sum().clamp(min=1)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()

            with torch.no_grad():
                n_tok = int(mask.sum().item())
                total_loss += float(nll.item())
                total_tokens += n_tok
                preds = flat_log_probs.argmax(dim=-1)
                correct_tokens += int(((preds == flat_targets) & mask).sum().item())

        scheduler.step()
        elapsed = time.perf_counter() - t0
        avg_loss = total_loss / max(1, total_tokens)
        tok_acc = correct_tokens / max(1, total_tokens)
        history.append(
            EpochMetrics(
                epoch=epoch,
                loss=avg_loss,
                token_accuracy=tok_acc,
                teacher_forcing_ratio=tf_ratio,
                elapsed_seconds=elapsed,
            )
        )

    if cfg.training.checkpoint_path:
        model.save_checkpoint(cfg.training.checkpoint_path)

    if history_csv_path is not None:
        out_csv = Path(history_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["epoch", "loss", "token_accuracy", "teacher_forcing_ratio", "elapsed_seconds"]
            )
            for row in history:
                writer.writerow(
                    [
                        row.epoch,
                        round(row.loss, 5),
                        round(row.token_accuracy, 5),
                        round(row.teacher_forcing_ratio, 4),
                        round(row.elapsed_seconds, 4),
                    ]
                )

    return model, history
