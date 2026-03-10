

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml
from datasets import Dataset
import json
from transformers import (
    AutoModelForCausalLM, #huggingface transformers library for loading pre-trained language models
    AutoTokenizer,#huggingface transformers library for loading tokenizers
    BitsAndBytesConfig,#for quantization configuration when loading the model
    TrainingArguments,#huggingface transformers library for specifying training hyperparameters and settings
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType # loaraconf is the config for lora, get_peft_model applies the adapters to the base model.
from trl import SFTTrainer # rl library with built-in support for supervised fine-tuning (SFT) of language models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train")


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:#loads the yaml configuration file specified by the path argument and returns it as a dictionary
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:#loads a JSONL file (where each line is a separate JSON object) and returns a list of dictionaries representing the data
        return [json.loads(line) for line in f if line.strip()]


def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. QLoRA requires a GPU.")
    device = torch.cuda.get_device_name(0)
    vram   = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info("GPU: %s (%.1f GB VRAM)", device, vram)# checks for vram
    bf16_supported = torch.cuda.is_bf16_supported()# checks if the GPU supports bfloat16 precision, which is preferred for training if available
    logger.info("BF16 supported: %s", bf16_supported)
    return bf16_supported


def build_quantization_config(cfg: dict) -> BitsAndBytesConfig:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    return BitsAndBytesConfig(
        load_in_4bit=cfg["load_in_4bit"],# 4 bit quantization.
        bnb_4bit_compute_dtype=dtype_map[cfg["bnb_4bit_compute_dtype"]],#even though weights are stored in 4-bit, actual math happens in bfloat16 for accuracy
        bnb_4bit_quant_type=cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg["bnb_4bit_use_double_quant"],
    )


def build_lora_config(cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=cfg["r"],# rank of the adapters matrices
        lora_alpha=cfg["lora_alpha"],# scaling factor for the adapter weights during training
        lora_dropout=cfg["lora_dropout"],# dropout rate applied to the adapter layers during training to prevent overfitting
        target_modules=cfg["target_modules"],# specifies which layers of the base model the LoRA adapters should be applied to (e.g., ["q_proj", "v_proj"] for transformer models) q_proj, k_proj, v_proj, o_proj are the attention layers (how the model relates words to each other). gate_proj, up_proj, down_proj are the feed-forward layers
        bias=cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
    )


def apply_chat_template(sample: dict, tokenizer) -> dict:
    """
    apply mistral tokenizer chat template to convert messages → text
    The trainer will apply the model's tokenizer chat template on top of this.
    """
    text = tokenizer.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    config     = load_config(args.config)
    model_cfg  = config["model"]
    lora_cfg   = config["lora"]
    quant_cfg  = config["quantization"]
    train_cfg  = config["training"]
    gen_cfg    = config["data_gen"]

    set_seed(train_cfg["seed"])

    # ── GPU check ─────────────────────────────────────────────────────────────
    bf16_supported = check_gpu()
    use_bf16 = train_cfg["bf16"] and bf16_supported
    use_fp16 = train_cfg["fp16"] and not use_bf16

    # ── HuggingFace token ─────────────────────────────────────────────────────
    hf_token = model_cfg.get("hf_token") or os.getenv("HF_TOKEN")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", model_cfg["base_model_id"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model_id"],
        token=hf_token,
        trust_remote_code=True,
    )
    # Most instruction models need a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # required for SFT

    # ── Load dataset ──────────────────────────────────────────────────────────
    logger.info("Loading training data from %s", gen_cfg["clean_output"])
    train_raw = load_jsonl(gen_cfg["clean_output"])
    eval_raw  = load_jsonl(gen_cfg["eval_output"])

    train_dataset = Dataset.from_list(train_raw)# converts the list of dicts to hugging face dictionaries
    eval_dataset  = Dataset.from_list(eval_raw)

    logger.info("Train samples: %d  |  Eval samples: %d", len(train_dataset), len(eval_dataset))

    # apply mistral chat template for converting messages
    train_dataset = train_dataset.map(
        lambda s: apply_chat_template(s, tokenizer),
        remove_columns=["messages"],
    )
    eval_dataset = eval_dataset.map(
        lambda s: apply_chat_template(s, tokenizer),
        remove_columns=["messages"],
    )

    # ── Load base model in 4-bit ──────────────────────────────────────────────
    logger.info("Loading base model in 4-bit: %s", model_cfg["base_model_id"])
    quant_config = build_quantization_config(quant_cfg)

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_id"],
        quantization_config=quant_config,
        device_map="auto",       # automatically places layers on GPU
        token=hf_token,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    # Required for gradient checkpointing with quantized models
    model.config.use_cache = False
    model.enable_input_require_grads()

    # ── Apply LoRA ────────────────────────────────────────────────────────────
    lora_config = build_lora_config(lora_cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training arguments ────────────────────────────────────────────────────
    Path(train_cfg["output_dir"]).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],# batch train size per gpu
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],# to achieve effective batch size by accumulating gradients over multiple steps before updating model weights
        gradient_checkpointing=train_cfg["gradient_checkpointing"],#During training, the forward pass (running data through the model) generates a lot of intermediate values that need to be kept in VRAM for the backward pass (computing gradients). For a 7B model this is enormous.
# Gradient checkpointing says: don't store those intermediate values. When the backward pass needs them, recompute them on the fly. Uses ~40% less VRAM at the cost of ~20% slower training.
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler"],#cosine decay learnign rate beging high and then gradually decreasing following a cosine curve
        warmup_ratio=train_cfg["warmup_ratio"],#for some first percentage of train start at zero because weights are random and cause chaotic updates.
        weight_decay=train_cfg["weight_decay"],#regurization to prevent overfitting by penalizing large weights
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],#checkpoint every X steps
        eval_steps=train_cfg["eval_steps"],#evaluate every X steps (uses eval_dataset)
        eval_strategy="steps",
        save_total_limit=train_cfg["save_total_limit"],#Only keep the 3 most recent checkpoints on disk. Without this, checkpoints pile up and eat your RunPod disk. Older ones get deleted automatically.
        load_best_model_at_end=True,#save the best model not the latest one
        report_to="none",   # swap to "wandb" or "tensorboard" if you want experiment tracking
        seed=train_cfg["seed"],
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        packing=False,
        args=training_args
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    logger.info("Starting training...")
    resume_from = args.resume or None
    trainer.train(resume_from_checkpoint=resume_from)

    # ── Save adapter ──────────────────────────────────────────────────────────
    adapter_dir = train_cfg["adapter_output_dir"]
    Path(adapter_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Saving LoRA adapter → %s", adapter_dir)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    logger.info("✅ Training complete!")
    logger.info("Adapter saved to: %s", adapter_dir)
    logger.info("Next step: python evaluate.py")


if __name__ == "__main__":
    main()