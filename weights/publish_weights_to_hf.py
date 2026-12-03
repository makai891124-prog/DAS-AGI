"""
Bulletproof Hugging Face SafeTensors Weight Uploader & Diagnostics (HyperWorld v1.3.0).

Fixes the 3 most common Windows + `huggingface_hub >= 1.0` upload failures:
  1. Disables `hf_xet` (`HF_HUB_DISABLE_XET=1`) before importing `huggingface_hub`, avoiding
     Windows Xet CAS/TLS/proxy upload failures on large `.safetensors` files.
  2. Automatically discovers tokens from `--token`, process env (`HF_TOKEN`), Windows Registry
     User/Machine env, or `~/.cache/huggingface/token` — and if missing, prompts cleanly,
     verifies WRITE permission via `whoami()`, and persists the token for future runs.
  3. Uploads all weight files (`adapter_model.safetensors` 77.05 MB +
     `hyperworld_fast_architect.safetensors` 5.10 MB + configs/checksums) in ONE atomic
     `create_commit` with automatic retry + post-upload remote verification.

Usage:
  python D:\\manhua\\DAS-AGI\\weights\\publish_weights_to_hf.py
  # Or pass token explicitly without interactive getpass issues:
  python D:\\manhua\\DAS-AGI\\weights\\publish_weights_to_hf.py --token hf_YOUR_WRITE_TOKEN
  # Or diagnose environment without uploading:
  python D:\\manhua\\DAS-AGI\\weights\\publish_weights_to_hf.py --diagnose
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

# CRITICAL FIX #1: Disable Xet CAS backend BEFORE importing huggingface_hub (avoids Windows proxy/TLS crashes)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
# Clear read-only mirror endpoint if set (mirrors reject uploads!)
if os.environ.get("HF_ENDPOINT", "").strip() and "huggingface.co" not in os.environ.get("HF_ENDPOINT", ""):
    print(f"[WARN] Clearing read-only mirror HF_ENDPOINT={os.environ['HF_ENDPOINT']} for Hub write upload.")
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from huggingface_hub import CommitOperationAdd, HfApi, login
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

REPO_ID = "makai891124/HyperWorld-Qwen2.5-7B-QLoRA-v1.3"
ROOT = Path(__file__).resolve().parent


def discover_token(cli_token: Optional[str] = None) -> Tuple[Optional[str], str]:
    if cli_token and cli_token.strip():
        return cli_token.strip(), "cli:--token"
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        v = os.environ.get(k)
        if v and v.strip():
            return v.strip(), f"env:{k}"
    if sys.platform == "win32":
        import winreg
        for root_key, sub in [
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ]:
            try:
                with winreg.OpenKey(root_key, sub) as key:
                    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
                        try:
                            val, _ = winreg.QueryValueEx(key, k)
                            if val and str(val).strip():
                                return str(val).strip(), f"registry:{k}"
                        except FileNotFoundError:
                            pass
            except OSError:
                pass
    for p in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt.splitlines()[0].strip(), f"file:{p}"
    return None, "none"


def collect_artifacts() -> List[Tuple[Path, str]]:
    candidates = [
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "adapter_model.safetensors", "adapter_model.safetensors"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "adapter_config.json", "adapter_config.json"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "SHA256SUMS.txt", "SHA256SUMS.txt"),
        (ROOT / "hyperworld_qwen25_7b_lora_v13" / "finetune_eval_report.json", "finetune_eval_report.json"),
        (ROOT.parent / "reports" / "audited_v13_20261204" / "audit_remediation.json", "audit_remediation.json"),
        (ROOT / "fast_adapters_safetensors" / "hyperworld_fast_architect.safetensors", "fast_adapters/hyperworld_fast_architect.safetensors"),
        (ROOT / "fast_adapters_safetensors" / "hyperworld_fast_architect.manifest.json", "fast_adapters/hyperworld_fast_architect.manifest.json"),
    ]
    return [(lp, rp) for lp, rp in candidates if lp.exists()]


def check_write_permission(me: dict) -> Tuple[bool, str]:
    auth = me.get("auth", {}) or {}
    atype = auth.get("type", "unknown")
    if atype == "access_token":
        tok_info = auth.get("accessToken", {}) or {}
        role = tok_info.get("role", "unknown")
        if role == "read":
            return False, "Token role is READ-ONLY (`read`). Please create a WRITE token at https://huggingface.co/settings/tokens !"
        if role == "write":
            return True, "access_token (role=write)"
        if role == "fineGrained":
            fine = tok_info.get("fineGrained", {}) or {}
            g_scopes = fine.get("global", []) or []
            scoped = fine.get("scoped", []) or []
            has_write = any("write" in str(s).lower() for s in g_scopes) or any(
                any("write" in str(p).lower() for p in (sc.get("permissions") or []))
                for sc in scoped
            )
            if not has_write:
                return False, f"Fine-grained token lacks repo WRITE permission (scopes={fine}). Enable 'Write access to contents/settings of your repos' at https://huggingface.co/settings/tokens."
            return True, "access_token (role=fineGrained, write=True)"
        return True, f"access_token (role={role})"
    return True, f"auth_type={atype}"


def main():
    parser = argparse.ArgumentParser(description="Upload HyperWorld v1.3.0 SafeTensors weights to Hugging Face Hub")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--token", default=None, help="Hugging Face WRITE token (hf_...)")
    parser.add_argument("--diagnose", action="store_true", help="Diagnose local files, network, and token without uploading")
    parser.add_argument("--use-xet", action="store_true", help="Re-enable hf_xet backend (default disabled for Windows stability)")
    args = parser.parse_args()

    if args.use_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "0"

    artifacts = collect_artifacts()
    print(f"=== HyperWorld SafeTensors Hub Publisher (XET disabled={os.environ.get('HF_HUB_DISABLE_XET')}) ===")
    print(f"Target Repo: https://huggingface.co/{args.repo_id}")
    print(f"Local artifacts ready ({len(artifacts)} files):")
    total_mb = 0.0
    for lp, rp in artifacts:
        mb = lp.stat().st_size / (1024 * 1024)
        total_mb += mb
        print(f"  - {rp:58s} ({mb:6.2f} MB)  <- {lp}")
    print(f"Total upload payload: {total_mb:.2f} MB")

    token, src = discover_token(args.token)
    if args.diagnose:
        print(f"\n[DIAGNOSE] Token source: {src} (found={token is not None})")
        if token:
            api = HfApi(token=token)
            me = api.whoami()
            ok, detail = check_write_permission(me)
            print(f"[DIAGNOSE] Account: {me.get('name')} | {detail} | can_write={ok}")
        else:
            print("[DIAGNOSE] No local token found. Run: hf auth login --token hf_YOUR_WRITE_TOKEN")
        return

    if not token:
        print("\n[AUTH] No persisted local HF token found.")
        print("       Get a WRITE token from: https://huggingface.co/settings/tokens")
        if sys.stdin.isatty():
            token = getpass.getpass("Paste your Hugging Face WRITE token (input hidden, starts with hf_): ").strip()
            src = "interactive_prompt"
        else:
            print("[ERROR] Non-interactive terminal and no token found.")
            print("        Run: hf auth login --token hf_YOUR_WRITE_TOKEN")
            print("        Then: python D:\\manhua\\DAS-AGI\\weights\\publish_weights_to_hf.py")
            sys.exit(1)

    if not token.startswith("hf_"):
        print("[WARN] Token does not start with 'hf_' — make sure you copied a valid User Access Token without extra spaces/quotes.")

    api = HfApi(token=token)
    try:
        me = api.whoami()
    except (HfHubHTTPError, LocalTokenNotFoundError) as e:
        print(f"[ERROR] Token authentication failed: {e}")
        sys.exit(1)

    can_write, perm_desc = check_write_permission(me)
    print(f"[AUTH] Authenticated as @{me.get('name')} via {src} ({perm_desc})")
    if not can_write:
        print(f"[ERROR] {perm_desc}")
        sys.exit(1)

    # Persist token cleanly to ~/.cache/huggingface/token so subsequent runs work automatically
    if src in ("cli:--token", "interactive_prompt"):
        try:
            login(token=token, add_to_git_credential=False)
            print("[AUTH] Saved token cleanly to ~/.cache/huggingface/token")
        except Exception as e:
            print(f"[WARN] Could not persist token cache ({e}); continuing with upload...")

    # Ensure repo exists
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)

    # Atomic single-commit upload with automatic retry
    operations = [
        CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp))
        for lp, rp in artifacts
    ]
    last_err = None
    for attempt in range(1, 4):
        try:
            print(f"\n[UPLOAD] Attempt {attempt}/3: committing {len(operations)} files ({total_mb:.2f} MB) via HTTPS LFS...", flush=True)
            t0 = time.perf_counter()
            info = api.create_commit(
                repo_id=args.repo_id,
                repo_type="model",
                operations=operations,
                commit_message="Upload verified HyperWorld v1.3.0 28-layer QLoRA & Rust SafeTensors weights",
            )
            dt = time.perf_counter() - t0
            print(f"[SUCCESS] Uploaded all {len(operations)} files in {dt:.1f}s! Commit: {info.commit_url}")
            remote_files = sorted(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))
            print(f"[VERIFY] Remote repository now contains {len(remote_files)} files:")
            for rf in remote_files:
                print(f"  - {rf}")
            return
        except Exception as e:
            last_err = e
            print(f"[RETRY {attempt}/3] Upload error: {type(e).__name__}: {e}", flush=True)
            if attempt < 3:
                time.sleep(3 * attempt)

    print(f"\n[FAILED] All 3 upload attempts failed: {last_err}")
    sys.exit(1)


if __name__ == "__main__":
    main()
