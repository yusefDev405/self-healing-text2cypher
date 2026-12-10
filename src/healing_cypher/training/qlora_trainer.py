"""Production-ready QLoRA 4-bit NF4 fine-tuning and inference for Qwen-2.5-3B / Llama-3.2-3B."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from healing_cypher.data.dataset import Text2CypherExample
from healing_cypher.models.frontier_api import strip_markdown_cypher
from healing_cypher.models.zero_shot import (
    build_self_healing_repair_prompt,
    build_zero_shot_cypher_prompt,
)


class MissingOptionalDependencyError(ImportError):
    """Raised when optional QLoRA packages (`peft`, `bitsandbytes`, `trl`) are absent."""


def format_sft_example(example: Text2CypherExample) -> dict[str, str]:
    """Format a Text2CypherExample into an instruction-following SFT prompt/completion pair."""
    prompt = (
        "### System:\n"
        "You are an expert Neo4j Cypher compiler. Generate a single valid Cypher query "
        "strictly adhering to the graph schema.\n\n"
        f"### Schema:\n{example.schema_text}\n\n"
        f"### Question:\n{example.question}\n\n"
        "### Cypher:\n"
    )
    completion = f"{example.gold_cypher}"
    return {"prompt": prompt, "completion": completion, "text": prompt + completion}


def build_qlora_spec(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a QLoRA YAML configuration dictionary."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    required_sections = {"model", "quantization", "lora", "training"}
    missing = required_sections - set(cfg.keys())
    if missing:
        raise ValueError(f"QLoRA config missing sections: {sorted(missing)}")
    return cfg


def _import_qlora_deps() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "QLoRA training requires optional packages (`peft`, `bitsandbytes`, `trl`, "
            "`datasets`, `accelerate`). Install them on a CUDA host with:\n"
            "  pip install -e '.[qlora]'"
        ) from exc
    return torch, transformers, peft, trl, datasets


@dataclass
class QLoRATrainer:
    """4-bit NF4 QLoRA fine-tuning pipeline built on BitsAndBytes + PEFT + TRL SFTTrainer."""

    config_path: str | Path

    def train(self, train_examples: list[Text2CypherExample]) -> Path:
        torch, transformers, peft, trl, datasets = _import_qlora_deps()
        cfg = build_qlora_spec(self.config_path)

        model_cfg = cfg["model"]
        quant_cfg = cfg["quantization"]
        lora_cfg = cfg["lora"]
        train_cfg = cfg["training"]

        compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
        bnb_config = transformers.BitsAndBytesConfig(
            load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
        )

        model_name = model_cfg["model_name_or_path"]
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=bool(model_cfg.get("trust_remote_code", False))
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        )
        model = peft.prepare_model_for_kbit_training(model)

        lora_config = peft.LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
            lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
            bias=lora_cfg.get("bias", "none"),
            task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
            target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
        )
        model = peft.get_peft_model(model, lora_config)

        formatted = [format_sft_example(ex) for ex in train_examples]
        hf_dataset = datasets.Dataset.from_list(formatted)

        out_dir = Path(train_cfg.get("output_dir", "checkpoints/qlora_adapter"))
        sft_args = trl.SFTConfig(
            output_dir=str(out_dir),
            num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
            per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
            gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
            learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
            lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=float(train_cfg.get("warmup_ratio", 0.06)),
            max_seq_length=int(train_cfg.get("max_seq_length", 1024)),
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
            optim=train_cfg.get("optim", "paged_adamw_8bit"),
            logging_steps=int(train_cfg.get("logging_steps", 5)),
            save_strategy=train_cfg.get("save_strategy", "epoch"),
            bf16=bool(train_cfg.get("bf16", True)),
            fp16=bool(train_cfg.get("fp16", False)),
            dataset_text_field="text",
        )

        trainer = trl.SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=hf_dataset,
            processing_class=tokenizer,
        )
        trainer.train()
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        return out_dir


class QLoRACypherInference:
    """Inference & execution-feedback repair wrapper for a QLoRA fine-tuned causal LM."""

    def __init__(self, base_model: str, adapter_dir: str | Path, max_new_tokens: int = 256) -> None:
        torch, transformers, peft, _, _ = _import_qlora_deps()
        self.torch = torch
        self.max_new_tokens = max_new_tokens

        bnb_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(adapter_dir))
        base = transformers.AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_config, device_map="auto"
        )
        self.model = peft.PeftModel.from_pretrained(base, str(adapter_dir))
        self.model.eval()

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
        return strip_markdown_cypher(self.tokenizer.decode(gen_ids, skip_special_tokens=True))

    def generate_cypher(self, question: str, schema: Any) -> str:
        return self.generate(build_zero_shot_cypher_prompt(question, schema))

    def repair_cypher(self, question: str, prev_cypher: str, feedback_block: str) -> str:
        return self.generate(
            build_self_healing_repair_prompt(question, prev_cypher, feedback_block)
        )
