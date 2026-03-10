

import json
import logging
import shutil
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("export")


REQUIRED_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",   # or adapter_model.bin
    "tokenizer_config.json",
    "tokenizer.model",             # may be tokenizer.json for some models
]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def verify_adapter(adapter_dir: str) -> bool:
    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        logger.error("Adapter directory not found: %s", adapter_dir)
        logger.error("Did you run train.py first?")
        return False

    files = list(adapter_path.iterdir())
    file_names = {f.name for f in files}
    logger.info("Files in adapter dir: %s", sorted(file_names))

    # Check adapter_config.json is a valid PEFT config
    config_path = adapter_path / "adapter_config.json"
    if config_path.exists():
        with open(config_path) as f:
            adapter_cfg = json.load(f)
        logger.info("Adapter type   : %s", adapter_cfg.get("peft_type", "unknown"))
        logger.info("Base model     : %s", adapter_cfg.get("base_model_name_or_path", "unknown"))
        logger.info("LoRA rank      : %s", adapter_cfg.get("r", "unknown"))
        logger.info("Target modules : %s", adapter_cfg.get("target_modules", "unknown"))
    else:
        logger.error("adapter_config.json missing — adapter may not have saved correctly")
        return False

    # Check model weights exist
    has_safetensors = (adapter_path / "adapter_model.safetensors").exists()
    has_bin         = (adapter_path / "adapter_model.bin").exists()
    if not (has_safetensors or has_bin):
        logger.error("No model weights found (adapter_model.safetensors or adapter_model.bin)")
        return False

    return True


def print_vllm_usage(adapter_name: str, adapter_dir: str, base_model_id: str):
    abs_path = str(Path(adapter_dir).resolve())
    print(f"""
{'='*70}
✅  ADAPTER READY FOR vLLM

Start vLLM with this adapter:

  vllm serve {base_model_id} \\
    --port 8002 \\
    --enable-lora \\
    --lora-modules {adapter_name}={abs_path}

Or in docker-compose.yml (already configured):
  The vllm-lora service will load it automatically via LORA_ADAPTER_PATH.

Use the adapter in API calls:
  POST /v1/lora/chat/completions
  {{
    "model": "{adapter_name}",
    "messages": [{{"role": "user", "content": "your question"}}]
  }}

{'='*70}
""")


def main():
    config    = load_config("config.yaml")
    train_cfg = config["training"]
    model_cfg = config["model"]
    domain_cfg = config["domain"]

    adapter_dir  = train_cfg["adapter_output_dir"]
    adapter_name = domain_cfg["name"].lower().replace(" ", "-")

    logger.info("Verifying adapter at: %s", adapter_dir)

    if not verify_adapter(adapter_dir):
        return

    # Copy to a clearly named export directory
    export_dir = f"./output/export/{adapter_name}"
    Path(export_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Copying adapter → %s", export_dir)
    shutil.copytree(adapter_dir, export_dir, dirs_exist_ok=True)

    # Write a metadata file for reference
    metadata = {
        "adapter_name": adapter_name,
        "base_model": model_cfg["base_model_id"],
        "domain": domain_cfg["name"],
        "export_path": str(Path(export_dir).resolve()),
    }
    with open(f"{export_dir}/export_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print_vllm_usage(
        adapter_name=adapter_name,
        adapter_dir=export_dir,
        base_model_id=model_cfg["base_model_id"],
    )


if __name__ == "__main__":
    main()