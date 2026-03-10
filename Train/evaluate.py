

import argparse
import json
import logging
import random
import time

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("evaluate")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_answer(
    model,
    tokenizer,
    question: str,
    system_prompt: str,
    max_new_tokens: int = 256,
) -> tuple[str, float]:
    messages = [
        {"role": "system",  "content": system_prompt},
        {"role": "user",    "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,   # adds the assistant turn opener
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # greedy for eval — deterministic
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start

    # Decode only the newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response.strip(), elapsed


def simple_score(prediction: str, reference: str) -> dict:
    """
    Simple lexical overlap scoring (no external libraries needed).
    Not a replacement for ROUGE/BERTScore but gives a quick sanity check.
    """
    pred_words = set(prediction.lower().split())
    ref_words  = set(reference.lower().split())

    if not ref_words:
        return {"overlap": 0.0, "length_ratio": 0.0}

    overlap     = len(pred_words & ref_words) / len(ref_words)
    len_ratio   = len(prediction.split()) / max(1, len(reference.split()))
    return {
        "word_overlap": round(overlap, 3),
        "length_ratio": round(len_ratio, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    config    = load_config(args.config)
    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    train_cfg = config["training"]
    gen_cfg   = config["data_gen"]
    domain_cfg = config["domain"]


    eval_data = load_jsonl(gen_cfg["eval_output"])
    if len(eval_data) > args.samples:
        eval_data = random.sample(eval_data, args.samples)
    logger.info("Evaluating on %d samples", len(eval_data))


    system_prompt = (
        f"You are a helpful expert assistant specializing in {domain_cfg['name']}. "
        f"{domain_cfg['description'].strip()}"
    )


    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        train_cfg["adapter_output_dir"],
        trust_remote_code=True,
    )

    logger.info("Loading base model in 4-bit...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_id"],
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )

    logger.info("Loading LoRA adapter from %s...", train_cfg["adapter_output_dir"])
    model = PeftModel.from_pretrained(base_model, train_cfg["adapter_output_dir"])
    model.eval()


    results = []
    total_latency = 0.0

    print(f"\n{'='*70}")
    print("EVALUATION RESULTS")
    print("=" * 70)

    for i, sample in enumerate(eval_data):
        messages  = sample["messages"]
        question  = next(m["content"] for m in messages if m["role"] == "user")
        reference = next(m["content"] for m in messages if m["role"] == "assistant")

        prediction, latency = generate_answer(model, tokenizer, question, system_prompt)
        scores = simple_score(prediction, reference)
        total_latency += latency

        results.append({
            "question": question,
            "reference": reference,
            "prediction": prediction,
            "scores": scores,
            "latency_s": round(latency, 2),
        })

        print(f"\n[Sample {i+1}/{len(eval_data)}]")
        print(f"Q:   {question[:120]}")
        print(f"REF: {reference[:120]}")
        print(f"GEN: {prediction[:120]}")
        print(f"     overlap={scores['word_overlap']}  len_ratio={scores['length_ratio']}  {latency:.1f}s")

    # ── Summary ───────────────────────────────────────────────────────────────
    avg_overlap   = sum(r["scores"]["word_overlap"]  for r in results) / len(results)
    avg_len_ratio = sum(r["scores"]["length_ratio"]  for r in results) / len(results)
    avg_latency   = total_latency / len(results)

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"  Samples evaluated : {len(results)}")
    print(f"  Avg word overlap  : {avg_overlap:.3f}  (higher = closer to reference)")
    print(f"  Avg length ratio  : {avg_len_ratio:.3f}  (1.0 = same length as reference)")
    print(f"  Avg latency       : {avg_latency:.2f}s per sample")
    print("=" * 70)



if __name__ == "__main__":
    main()