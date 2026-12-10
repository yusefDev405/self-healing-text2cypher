# Self-Healing Text-to-Cypher for GraphRAG

**Can a compact open-weights model fine-tuned on domain schemas + a schema-aware Execution-Feedback Loop outperform zero-shot baselines on GraphRAG Cypher query generation?**

This repository provides a complete, reproducible framework for **schema-aware self-healing Text-to-Cypher**:
1. **Multi-Domain Property Graph Benchmark (`data/`)**: 330 verified `(domain, question, schema, gold_cypher)` pairs (255 train / 75 held-out test) across **AcademicCitations**, **EnterpriseOrg**, and **BiomedicalKG**, engineered with realistic Neo4j schema traps (non-obvious relationship names like `APPEARS_IN` vs. `PUBLISHED_IN` and `INDICATED_FOR` vs. `TREATS`, strict directional edges like `(ClinicalTrial)-[:EVALUATES]->(Compound)`, and domain-specific property keys like `Gene.symbol` vs. `name` and `ClinicalTrial.nct_id`).
2. **Dual Execution Backends (`healing_cypher.cypher`)**:
   - `EmbeddedCypherEngine`: a strict openCypher subset parser, schema validator, and `networkx.MultiDiGraph` query executor supporting multi-hop directional/undirected `MATCH`, `WHERE` (`=`, `<>`, `<`, `>`, `<=`, `>=`, `AND`, `OR`, `CONTAINS`, `IN`), `RETURN` (`DISTINCT`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `COLLECT`, `AS`), `ORDER BY`, and `LIMIT`.
   - `LiveNeo4jBackend`: a production `neo4j` Bolt driver backend sharing the identical `GraphExecutor` interface, paired with `docker-compose.yml` for Neo4j 5 Community.
3. **Agentic Schema-Aware Self-Healing Loop (`healing_cypher.healing`)**: An iterative $N=3$ execution-feedback controller (`SelfHealingLoop`) powered by `SchemaDiffAnalyzer`, computing structured Graph Schema Diffs across syntax errors, unknown labels, unknown relationships, inverted edge directions, misplaced/unknown properties, unbound relationship variables, and `EmptyResult` entity mismatches.
4. **Compact Local PyTorch Seq2Seq + Full QLoRA & Frontier Modules (`healing_cypher.models`, `healing_cypher.training`)**:
   - `PyTorchCypherSeq2Seq`: a fast vectorized BiGRU + Luong Attention + Pointer-Generator Copy model trained from scratch locally in under 60 seconds.
   - `QLoRATrainer`: production 4-bit NF4 `bitsandbytes` + `peft` + `trl` `SFTTrainer` configs for `Qwen/Qwen2.5-3B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`.
   - `FrontierZeroShotClient` & `ZeroShotPromptBaseline`: live OpenAI / Anthropic / Gemini zero-shot & repair API client over `httpx`, plus a deterministic offline unfinetuned zero-shot comparator.

---

## Experimental Scope & Transparency

> [!IMPORTANT]
> **Verified Local Execution vs. Production QLoRA/Live Modules:**
> - All **reported experimental tables and figures below** were executed end-to-end on this workstation (`Python 3.13.9`, `torch 2.7.0+cu118`, `GTX 1650 4GB`) using the compact **`PyTorchCypherSeq2Seq`** model (`255` train / `75` held-out test queries) and **`EmbeddedCypherEngine`**, alongside the deterministic offline **`ZeroShotPromptBaseline`**.
> - Production modules for **4-bit NF4 QLoRA** (`configs/qlora_qwen25_3b.yaml`, `configs/qlora_llama32_3b.yaml`, `scripts/run_qlora_train.py`), **Live Neo4j 5** (`docker-compose.yml`, `scripts/load_neo4j.py`), and **Frontier LLM APIs** (`FrontierZeroShotClient`) are fully implemented and unit-tested for configuration/interface integrity, and require optional packages (`pip install -e ".[qlora,live]"`) plus a CUDA GPU (>=8–16GB VRAM) / Docker / API keys to execute at full 3B+ scale.

---

## Self-Healing Execution-Feedback Architecture

```mermaid
flowchart TD
    Q["User Question + Domain Schema + Entity Index"] --> GEN["Generator (t = 0)<br/>PyTorch Seq2Seq / QLoRA / Zero-Shot"]
    GEN --> EXEC["GraphExecutor<br/>EmbeddedCypherEngine or LiveNeo4jBackend"]
    EXEC --> CHECK{"Success AND<br/>Bindings > 0?"}
    CHECK -- Yes --> OK["Return Verified Records & Cypher"]
    CHECK -- No --> BUDGET{"Turn t < N (N=3)?"}
    BUDGET -- No --> FAIL["Return Best Attempt + Error Trajectory"]
    BUDGET -- Yes --> DIFF["SchemaDiffAnalyzer<br/>Syntax / Label / Rel / Direction / Property / Entity Diff"]
    DIFF --> REPAIR["Repair Step (t -> t+1)<br/>SchemaAwareRepairer or LLM Repair Prompt"]
    REPAIR --> EXEC
```

---

## Verified Local Benchmark Results (75 Held-Out Test Queries)

Trained `PyTorchCypherSeq2Seq` on `data/train.jsonl` (255 queries, 85 epochs, **51.71s** total training time; train NLL loss `3.3698 → 0.0564`, token accuracy `36.06% → 98.14%`) and evaluated on `data/test.jsonl` (75 held-out queries across 3 domains):

### System Comparison

| System | EX @ t=0 (%) | EX @ t=3 (%) | VSR (%) | SHR @ t=0 → t=3 (%) | ERR @ t=3 (%) | Mean Repair Turns | Mean Latency (ms) | API Cost ($/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ZeroShot Baseline (`t=0`)** | 5.3% | 5.3% | 100.0% | 49.3% → 49.3% | 0.0% | 0.00 | 1.15 | \$0.00 |
| **ZeroShot + Self-Healing (`t=1..3`)** | 5.3% | 8.0% | 100.0% | 49.3% → 6.7% | 0.0% | 0.52 | 1.55 | \$0.00 |
| **PyTorch Seq2Seq Fine-Tuned (`t=0`)** | 37.3% | 37.3% | 96.0% | 18.7% → 18.7% | 10.7% | 0.00 | 177.43 | \$0.00 |
| **PyTorch Seq2Seq + Self-Healing (`t=1..3`)** | **37.3%** | **44.0%** | 96.0% | **18.7% → 5.3%** | 9.3% | 0.32 | 177.67 | \$0.00 |

### Iterative Turn Trajectory (`t = 0 → 3`)

| System | `t = 0` EX | `t = 1` EX | `t = 2` EX | `t = 3` EX | `t = 0 → 3` SHR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ZeroShot + Self-Healing** | 5.3% | 8.0% | 8.0% | 8.0% | 49.3% → 14.7% → 6.7% → 6.7% |
| **PyTorch Seq2Seq + Self-Healing** | 37.3% | 41.3% | 44.0% | 44.0% | 18.7% → 6.7% → 5.3% → 5.3% |

### Per-Domain Execution Accuracy (`EX` at Final Turn)

| System | `AcademicCitations` (n=25) | `EnterpriseOrg` (n=25) | `BiomedicalKG` (n=25) | Overall (n=75) |
| :--- | :---: | :---: | :---: | :---: |
| **ZeroShot Baseline (`t=0`)** | 4.0% | 12.0% | 0.0% | 5.3% |
| **ZeroShot + Self-Healing (`t=1..3`)** | 8.0% | 12.0% | 4.0% | 8.0% |
| **PyTorch Seq2Seq Fine-Tuned (`t=0`)** | 44.0% | 44.0% | 24.0% | 37.3% |
| **PyTorch Seq2Seq + Self-Healing (`t=1..3`)** | **52.0%** | **56.0%** | **24.0%** | **44.0%** |

### Key Takeaways

1. **Fine-Tuning Dominates Schema & Query Structure**: Even a compact 1-layer BiGRU Pointer-Generator Seq2Seq trained from scratch on 255 examples achieves **37.3% EX at `t=0`** (7× higher than the unfinetuned zero-shot baseline at 5.3%) and lowers initial Schema Hallucination Rate (`SHR`) from **49.3% → 18.7%**.
2. **Self-Healing Slashes Schema Hallucinations & Recovers Multi-Turn Failures**: Adding the $N=3$ Schema-Aware Execution-Feedback Loop boosts `PyTorch Seq2Seq` from **37.3% → 44.0% EX** (+6.7 percentage points) while cutting `SHR` from **18.7% → 5.3%** (a **71.5% relative reduction** in schema hallucinations) and recovering **50% (4/8)** of initial `EmptyResult` errors in **0.32 mean repair turns** with negligible execution overhead (+0.24 ms).
3. **Why Self-Healing Alone Cannot Replace Fine-Tuning**: Applying self-healing to the unfinetuned `ZeroShot` baseline dramatically lowers `SHR` (`49.3% → 6.7%`), yet `EX` only improves from `5.3% → 8.0%` because `SemanticMismatch` (wrong multi-hop traversal or missing aggregation clauses) produces syntactically valid, non-empty results that require fine-tuning to learn.

---

## Result Visualizations (300 DPI)

### 1. Iterative Self-Healing Turn Trajectory (`t = 0..3`)
![Self-Healing Turn Trajectory](figures/self_healing_turn_trajectory.png)

### 2. Syntax Validity, Schema Hallucination & Domain Breakdown
![Schema Hallucination and Syntax Rates](figures/schema_hallucination_and_syntax.png)

### 3. Training Convergence & Error Recovery Breakdown
![Error Recovery Breakdown](figures/error_recovery_breakdown.png)

---

## Multi-Domain Property Graphs & Dataset

| Domain | Node Labels | Directed Relationships & Traps | Train / Test |
| :--- | :--- | :--- | :---: |
| **`AcademicCitations`** | `Author`, `Paper`, `Venue`, `Topic`, `Grant` | `AUTHORED`, `APPEARS_IN` (not `PUBLISHED_IN`), `CITES`, `COVERS`, `FUNDED_BY` | 85 / 25 |
| **`EnterpriseOrg`** | `Employee`, `Department`, `Project`, `Client`, `Skill` | `ASSIGNED_TO` (not `WORKS_ON`), `BELONGS_TO`, `REPORTS_TO`, `DELIVERS_FOR`, `CERTIFIED_IN` | 85 / 25 |
| **`BiomedicalKG`** | `Compound`, `Gene` (`symbol`), `Disease`, `Pathway`, `ClinicalTrial` (`nct_id`) | `TARGETS_GENE`, `INDICATED_FOR` (not `TREATS`), `ASSOCIATED_WITH_DISEASE`, `PARTICIPATES_IN`, `(ClinicalTrial)-[:EVALUATES]->(Compound)` | 85 / 25 |

---

## Quickstart & Reproduction

### 1. Install & Run Local PyTorch Benchmark (No Docker or API Keys Needed)

```bash
git clone https://github.com/yusefdevel0per/self-healing-text2cypher.git
cd self-healing-text2cypher
pip install -e ".[dev]"

# Verify and regenerate dataset (330 queries across 3 domains)
python scripts/generate_dataset.py

# Train PyTorchCypherSeq2Seq, evaluate across t=0..3, and generate 300 DPI figures
python scripts/run_benchmark.py

# Run full pytest suite (24 unit & integration tests)
pytest
```

### 2. Production QLoRA Fine-Tuning (Qwen-2.5-3B / Llama-3.2-3B)

On a CUDA machine with `peft`, `bitsandbytes`, `trl`, and `accelerate`:

```bash
pip install -e ".[qlora]"

# Fine-tune Qwen/Qwen2.5-3B-Instruct with 4-bit NF4 QLoRA
python scripts/run_qlora_train.py --config configs/qlora_qwen25_3b.yaml

# Or fine-tune meta-llama/Llama-3.2-3B-Instruct (set HF_TOKEN in .env)
python scripts/run_qlora_train.py --config configs/qlora_llama32_3b.yaml
```

### 3. Live Neo4j 5 Execution & Frontier LLM Evaluation

```bash
cp .env.example .env
pip install -e ".[live]"

# Start Neo4j 5 Community via Docker Compose
docker compose up -d

# Load a domain property graph into Neo4j
python scripts/load_neo4j.py --domain AcademicCitations
```

---

## Repository Structure

```text
self-healing-text2cypher/
├── configs/
│   ├── local_pytorch.yaml          # Compact PyTorch Seq2Seq + N=3 healing config
│   ├── qlora_qwen25_3b.yaml        # 4-bit NF4 QLoRA config for Qwen-2.5-3B-Instruct
│   └── qlora_llama32_3b.yaml       # 4-bit NF4 QLoRA config for Llama-3.2-3B-Instruct
├── data/
│   ├── graphs.json                 # Serialized multi-domain property graphs
│   ├── train.jsonl                 # 255 verified training examples
│   └── test.jsonl                  # 75 verified held-out test examples
├── figures/                        # 300 DPI benchmark plots
├── results/                        # JSON, CSV, and per-query prediction logs
├── scripts/
│   ├── generate_dataset.py         # Build & verify graphs + dataset splits
│   ├── run_benchmark.py            # Train, evaluate t=0..3, and plot figures
│   ├── generate_figures.py         # Standalone 300 DPI visualization script
│   ├── run_qlora_train.py          # Production QLoRA training entrypoint
│   └── load_neo4j.py               # Load domain graph into Neo4j 5
├── src/healing_cypher/
│   ├── cypher/                     # Parser, schema, EmbeddedCypherEngine, LiveNeo4jBackend
│   ├── data/                       # Multi-domain graph & dataset generators
│   ├── eval/                       # Execution match metrics & benchmark runner
│   ├── healing/                    # SchemaDiffAnalyzer, repairer, SelfHealingLoop
│   ├── models/                     # Tokenizer, PyTorchCypherSeq2Seq, ZeroShot, Frontier API
│   └── training/                   # PyTorch trainer & QLoRA 4-bit trainer
├── tests/                          # 24 pytest unit & integration tests
├── docker-compose.yml              # Neo4j 5 Community service definition
└── pyproject.toml                  # Package metadata & optional dependency extras
```

## License

MIT License — Copyright (c) 2026 [yusefdevel0per](LICENSE).
