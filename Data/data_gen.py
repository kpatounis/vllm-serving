
import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import yaml
from openai import OpenAI
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("data_gen")


# ── Prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert dataset creator.
Your job is to generate realistic, diverse question-and-answer pairs
for a specific domain. The Q&A pairs will be used to fine-tune a language model.

Rules:
- Questions must be realistic — something a real user would actually ask.
- Answers must be accurate, helpful, and concise (2-5 sentences).
- Each Q&A pair must be genuinely different from the others.
- Vary the question style: some direct, some conversational, some detailed.
- Output ONLY valid JSON. No extra text, no markdown fences.
"""

GENERATION_PROMPT = """Domain: {domain_name}
Description: {domain_description}
Topic: {topics}

Generate exactly ONE realistic question-and-answer pair about this domain.
The question should be something a real person would ask.
The answer should be 2-4 sentences, accurate and helpful.

Output ONLY this JSON object, nothing else:
{{
  "question": "...",
  "answer": "..."
}}"""


# ── LLM Client — swap provider by changing config.yaml only ──────────────────

class LLMClient:
    """
    Thin wrapper around the OpenAI client.
    Supports any OpenAI-compatible endpoint (Ollama, OpenAI, Together, etc.)
    """

    def __init__(self, provider_cfg: dict):
        self.model       = provider_cfg["model"]
        self.temperature = provider_cfg.get("temperature", 0.9)
        self.max_tokens  = provider_cfg.get("max_tokens", 2048)

        self.client = OpenAI(
            base_url=provider_cfg["base_url"],
            api_key=provider_cfg.get("api_key", "ollama"),  # Ollama ignores this
        )
        logger.info("LLM provider  : %s", provider_cfg.get("name", "unknown"))
        logger.info("Base URL      : %s", provider_cfg["base_url"])
        logger.info("Model         : %s", self.model)

    def complete(self, system: str, user: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content

    def health_check(self):
        """Verify the provider is reachable. Raises on failure."""
        try:
            models = self.client.models.list()
            available = [m.id for m in models.data]
            logger.info("Provider reachable. Available models: %s", available[:5])

            if not any(self.model in m for m in available):
                logger.warning(
                    "Model '%s' not found. Available: %s", self.model, available
                )
                logger.warning("For Ollama, run: ollama pull %s", self.model)
        except Exception as e:
            logger.error("Cannot reach provider: %s", e)
            raise


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_qa_response(raw: str) -> list[dict]:
    """
    Extract Q&A pairs from the model response.
    Handles truncated JSON (model hit token limit mid-response)
    by salvaging all complete pairs before the cut-off point.
    """
    import re
    raw = raw.strip()

    # Strip markdown fences if the model added them
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(l for l in lines if not l.strip().startswith("```"))

    # ── Try clean parse first ─────────────────────────────────────────────────
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):   # single object response
            return [data]
    except json.JSONDecodeError:
        pass

    # ── Truncated JSON recovery ───────────────────────────────────────────────
    # The model cut off mid-stream. Extract every complete object via regex.
    pairs = []
    pattern = re.compile(
        r'\{\s*"question"\s*:\s*"((?:[^"\\\\]|\\\\.)*)"\s*,\s*"answer"\s*:\s*"((?:[^"\\\\]|\\\\.)*)"\s*\}',
        re.DOTALL,
    )
    for match in pattern.finditer(raw):
        try:
            question = match.group(1).replace('\\\\"', '"').replace("\\\\n", "\\n")
            answer   = match.group(2).replace('\\\\"', '"').replace("\\\\n", "\\n")
            pairs.append({"question": question, "answer": answer})
        except Exception:
            continue

    if pairs:
        logger.info("Recovered %d pairs from truncated response", len(pairs))
    else:
        logger.warning("Could not recover any pairs.\nRaw (first 300 chars):\n%s", raw[:300])

    return pairs


def validate_pair(pair: dict) -> bool:
    if not isinstance(pair, dict):
        return False
    q = pair.get("question", "").strip()
    a = pair.get("answer",   "").strip()
    return len(q) >= 10 and len(a) >= 20 and q != a


# ── Generation ────────────────────────────────────────────────────────────────

def generate_dataset(config: dict, num_samples_override: int | None = None) -> list[dict]:
    domain_cfg   = config["domain"]
    gen_cfg      = config["data_gen"]
    provider_cfg = config["provider"]

    batch_size  = gen_cfg["batch_size"]
    num_samples = num_samples_override or gen_cfg["num_samples"]
    topics      = domain_cfg.get("topics", ["general"])

    client = LLMClient(provider_cfg)

    # Verify provider is reachable before starting
    try:
        client.health_check()
    except Exception:
        logger.error("Provider health check failed. Check your config.yaml [provider] section.")
        sys.exit(1)

    all_pairs: list[dict] = []
    num_batches   = (num_samples + batch_size - 1) // batch_size
    failed_batches = 0

    pbar = tqdm(total=num_samples, desc="Generating Q&A pairs", unit="pairs")

    for batch_idx in range(num_batches):
        batch_topics = random.sample(topics, min(3, len(topics)))

        prompt = GENERATION_PROMPT.format(
            domain_name=domain_cfg["name"],
            domain_description=domain_cfg["description"].strip(),
            topics=", ".join(batch_topics),
            batch_size=batch_size,
        )

        try:
            raw        = client.complete(SYSTEM_PROMPT, prompt)
            pairs      = parse_qa_response(raw)
            valid      = [p for p in pairs if validate_pair(p)]

            if not valid:
                logger.warning("Batch %d: no valid pairs — skipping", batch_idx)
                failed_batches += 1
            else:
                all_pairs.extend(valid)
                pbar.update(len(valid))

        except Exception as e:
            logger.warning("Batch %d failed: %s — retrying in 2s", batch_idx, e)
            failed_batches += 1
            time.sleep(2)

        if len(all_pairs) >= num_samples:
            break

    pbar.close()
    logger.info("Done. %d pairs generated (%d failed batches)", len(all_pairs), failed_batches)
    return all_pairs[:num_samples]


def save_raw(pairs: list[dict], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    logger.info("Saved %d raw pairs → %s", len(pairs), output_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Q&A data")
    parser.add_argument("--config",  default="data/config.yaml")
    parser.add_argument("--samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    pairs  = generate_dataset(config, num_samples_override=args.samples)

    if not pairs:
        logger.error("No pairs generated. Check your config.yaml and provider setup.")
        sys.exit(1)

    save_raw(pairs, config["data_gen"]["raw_output"])
    logger.info("Next step: python data_validate.py")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    main()