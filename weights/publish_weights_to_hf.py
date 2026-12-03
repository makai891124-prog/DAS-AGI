"""
Publish HyperWorld v1.3.0 open-source SafeTensors weight files (`adapter_model.safetensors`
77.05 MB 28-layer PEFT QLoRA + `hyperworld_fast_architect.safetensors` 4.87 MB Rust live
fast-weight + active quaternion readout) to Hugging Face Hub (`makai891124/HyperWorld-Qwen2.5-7B-QLoRA-v1.3`).

Usage:
  hf auth login   # or set HF_TOKEN=hf_...
  python weights/publish_weights_to_hf.py
"""
from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = "makai891124/HyperWorld-Qwen2.5-7B-QLoRA-v1.3"
ROOT = Path(__file__).resolve().parent

def main():
    api = HfApi()
    uploads = [
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "adapter_model.safetensors", "adapter_model.safetensors"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "adapter_config.json", "adapter_config.json"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "SHA256SUMS.txt", "SHA256SUMS.txt"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "finetune_eval_report.json", "finetune_eval_report.json"),
        (ROOT / "fast_adapters_safetensors" / "hyperworld_fast_architect.safetensors", "fast_adapters/hyperworld_fast_architect.safetensors"),
        (ROOT / "fast_adapters_safetensors" / "hyperworld_fast_architect.manifest.json", "fast_adapters/hyperworld_fast_architect.manifest.json"),
    ]
    for local_path, path_in_repo in uploads:
        if not local_path.exists():
            print(f"[SKIP] Missing {local_path}")
            continue
        print(f"[UPLOAD] {local_path.name} ({local_path.stat().st_size / 1e6:.2f} MB) -> {REPO_ID}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=f"Upload verified weight artifact {path_in_repo} (HyperWorld v1.3.0)",
        )
    print(f"Done! View at https://huggingface.co/{REPO_ID}")

if __name__ == "__main__":
    main()
