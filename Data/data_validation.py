"""
Step 2 — Data Validation & Formatting
──────────────────────────────────────
Reads raw Q&A pairs from data_gen.py output.
- Validates and filters bad samples
- Deduplicates similar questions
- Formats into chat template (system/user/assistant)
- Splits into train and eval sets
- Saves as JSONL ready for training

Usage:
    python data_validate.py
    python data_validate.py --config config.yaml --preview 5
"""

import argparse
import json
import logging
import random
from pathlib import Path

import yaml
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("data_validate")


# ── Formatting ────────────────────────────────────────────────────────────────

# This is the chat format expected by the model.
# The training script will apply the model's tokenizer chat template on top of this.
def format_as_chat(
    question: str,
    answer: str,
    domain_name: str,
    domain_description: str,
) -> dict:
    """
    Format a Q&A pair as a chat conversation.
    Returns a dict with a 'messages' list — standard HuggingFace chat format.
    """
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You are a helpful expert assistant specializing in {domain_name}. "
                    f"{domain_description.strip()}"
                ),
            },
            {
                "role": "user",
                "content": question.strip(),
            },
            {
                "role": "assistant",
                "content": answer.strip(),
            },
        ]
    }


# ── Validation ────────────────────────────────────────────────────────────────

def validate_pair(pair: dict, min_q_len: int = 10, min_a_len: int = 30) -> tuple[bool, str]:
    """Returns (is_valid, reason_if_invalid)."""
    q = pair.get("question", "").strip()
    a = pair.get("answer", "").strip()

    if not q:
        return False, "empty question"
    if not a:
        return False, "empty answer"
    if len(q) < min_q_len:
        return False, f"question too short ({len(q)} chars)"
    if len(a) < min_a_len:
        return False, f"answer too short ({len(a)} chars)"
    if q == a:
        return False, "question and answer are identical"
    if a.lower().startswith("i don't know") or a.lower().startswith("i cannot"):
        return False, "answer is a refusal"

    return True, ""


# ── Deduplication ─────────────────────────────────────────────────────────────

def simple_fingerprint(text: str) -> str:
    """
    Cheap near-duplicate detection.
    Normalize and take first N chars as a fingerprint.
    Not perfect but catches obvious duplicates from batched generation.
    """
    normalized = " ".join(text.lower().split())  # collapse whitespace
    normalized = "".join(c for c in normalized if c.isalnum() or c == " ")
    return normalized[:80]


def deduplicate(pairs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique = []
    dupes = 0
    for pair in pairs:
        fp = simple_fingerprint(pair["question"])
        if fp in seen:
            dupes += 1
            continue
        seen.add(fp)
        unique.append(pair)
    logger.info("Deduplication: removed %d duplicates, kept %d", dupes, len(unique))
    return unique


# ── Main ──────────────────────────────────────────────────────────────────────

def load_raw(path: str) -> list[dict]:
    pairs = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping invalid JSON on line %d", line_no)
    logger.info("Loaded %d raw pairs from %s", len(pairs), path)
    return pairs


def save_jsonl(samples: list[dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info("Saved %d samples → %s", len(samples), path)


def preview(samples: list[dict], n: int = 3):
    print(f"\n{'='*70}")
    print(f"PREVIEW — first {n} formatted samples")
    print("=" * 70)
    for i, s in enumerate(samples[:n]):
        msgs = s["messages"]
        print(f"\n[Sample {i+1}]")
        for msg in msgs:
            role = msg["role"].upper()
            content = msg["content"]
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"  {role}: {content}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Validate and format raw Q&A data")
    parser.add_argument("--config",  default="Data/config.yaml")
    parser.add_argument("--preview", type=int, default=3, help="Number of samples to preview")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    domain_cfg = config["domain"]
    gen_cfg    = config["data_gen"]

    # ── Load ──────────────────────────────────────────────────────────────────
    raw_pairs = load_raw(gen_cfg["raw_output"])

    # ── Validate ──────────────────────────────────────────────────────────────
    valid_pairs = []
    invalid_count = 0
    rejection_reasons: dict[str, int] = {}

    for pair in tqdm(raw_pairs, desc="Validating"):
        ok, reason = validate_pair(pair)
        if ok:
            valid_pairs.append(pair)
        else:
            invalid_count += 1
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    logger.info(
        "Validation: %d valid / %d invalid out of %d total",
        len(valid_pairs), invalid_count, len(raw_pairs),
    )
    if rejection_reasons:
        logger.info("Rejection breakdown: %s", rejection_reasons)

    if not valid_pairs:
        logger.error("No valid pairs after validation. Check your data_gen output.")
        return

    # ── Deduplicate ───────────────────────────────────────────────────────────
    unique_pairs = deduplicate(valid_pairs)

    # ── Format ────────────────────────────────────────────────────────────────
    formatted = [
        format_as_chat(
            question=p["question"],
            answer=p["answer"],
            domain_name=domain_cfg["name"],
            domain_description=domain_cfg["description"],
        )
        for p in unique_pairs
    ]

    # ── Train / eval split ────────────────────────────────────────────────────
    random.seed(42)
    random.shuffle(formatted)

    eval_fraction = gen_cfg.get("eval_split", 0.1)
    eval_size     = max(1, int(len(formatted) * eval_fraction))
    train_size    = len(formatted) - eval_size

    train_samples = formatted[:train_size]
    eval_samples  = formatted[train_size:]

    logger.info("Split: %d train / %d eval", len(train_samples), len(eval_samples))

    # ── Save ──────────────────────────────────────────────────────────────────
    save_jsonl(train_samples, gen_cfg["clean_output"])
    save_jsonl(eval_samples,  gen_cfg["eval_output"])

    # ── Preview ───────────────────────────────────────────────────────────────
    preview(train_samples, n=args.preview)

    print("✅  Done! Next step: python train.py")


if __name__ == "__main__":
    main()