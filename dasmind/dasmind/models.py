"""Model registry and verified downloads.

Weights are never shipped with DASMind; they are fetched from Hugging Face
(PrismML's Apache-2.0 Ternary-Bonsai releases) at pinned revisions and checked
against SHA-256 before use.  ``HF_ENDPOINT`` selects a mirror; otherwise
huggingface.co is tried first and hf-mirror.com second.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("DASMIND_HOME", Path.home() / ".dasmind")).expanduser()


def models_dir() -> Path:
    return home() / "models"


@dataclass(frozen=True)
class RemoteFile:
    repo: str
    revision: str
    name: str
    local: str
    size: int
    sha256: str


TOK_REPO = "prism-ml/Ternary-Bonsai-1.7B-unpacked"
TOK_REV = "3aca840085293d026ce6f6b80fafdae937fd2eeb"
TOKENIZER_FILES = (
    RemoteFile(TOK_REPO, TOK_REV, "tokenizer.json", "bonsai-tok-tokenizer.json", 11422654,
               "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    RemoteFile(TOK_REPO, TOK_REV, "NOTICE.txt", "bonsai-tok-NOTICE.txt", 416,
               "0458cf19671f24d21121422f771b19dccda75152b9fbb95c518b151ece0a04a3"),
    RemoteFile(TOK_REPO, TOK_REV, "LICENSE", "bonsai-tok-LICENSE", 10174,
               "69849221bfb90053de2134ef5e6d540287b4b98062326492f1f96f5da685524b"),
)

MODELS = {
    "bonsai-1.7b": RemoteFile("prism-ml/Ternary-Bonsai-1.7B-gguf", "40e40ecfe50bdfab51628042b1f8f4e97f08acd0",
                              "Ternary-Bonsai-1.7B-PQ2_0.gguf", "Ternary-Bonsai-1.7B-PQ2_0.gguf", 463290464,
                              "de68ba48a8dacb21979915991e7741b917869d71410a370df951c0c3a237ae50"),
    "bonsai-4b": RemoteFile("prism-ml/Ternary-Bonsai-4B-gguf", "a3eb42bafe873f9686bc97486c43b72ef7d75ec8",
                            "Ternary-Bonsai-4B-PQ2_0.gguf", "Ternary-Bonsai-4B-PQ2_0.gguf", 1074969344,
                            "829abec7eb92f5bf464762be7c9e8a45d777c714543a1474fc90cee20e698beb"),
    "bonsai-8b": RemoteFile("prism-ml/Ternary-Bonsai-8B-gguf", "c2aefbeb4b24469cd11579c3384b990404c17a30",
                            "Ternary-Bonsai-8B-PQ2_0.gguf", "Ternary-Bonsai-8B-PQ2_0.gguf", 2182184672,
                            "1376f942aa90e60f7b570c1d81b3916fea1315ff85aa1c4d19006af68fb4b922"),
}
DEFAULT_MODEL = "bonsai-1.7b"
ATTRIBUTION = "Created using Bonsai by Prism ML (Apache-2.0); built from Qwen3 (Alibaba Cloud, Apache-2.0)."


def endpoints() -> list[str]:
    env = os.environ.get("HF_ENDPOINT")
    return [env.rstrip("/")] if env else ["https://huggingface.co", "https://hf-mirror.com"]


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def is_installed(rf: RemoteFile, verify: bool = False, dest: Path | None = None) -> bool:
    p = (dest or models_dir()) / rf.local
    if not p.exists() or p.stat().st_size != rf.size:
        return False
    return sha256_file(p) == rf.sha256 if verify else True


def _fetch(url: str, dst: Path, size: int, progress) -> None:
    part = dst.with_name(dst.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"User-Agent": "dasmind/0.1"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0
        with open(part, "ab" if have else "wb") as f:
            done, t0 = have, time.time()
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, size, time.time() - t0)
    os.replace(part, dst)


def download(rf: RemoteFile, progress=None, retries: int = 3, dest: Path | None = None) -> Path:
    dst = (dest or models_dir()) / rf.local
    dst.parent.mkdir(parents=True, exist_ok=True)
    if is_installed(rf, dest=dest) and sha256_file(dst) == rf.sha256:
        return dst
    errors = []
    for ep in endpoints():
        url = f"{ep}/{rf.repo}/resolve/{rf.revision}/{rf.name}"
        for attempt in range(retries):
            try:
                _fetch(url, dst, rf.size, progress)
                got = sha256_file(dst)
                if got != rf.sha256:
                    dst.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA-256 mismatch for {rf.name}: {got}")
                return dst
            except Exception as e:  # try the next attempt / mirror
                errors.append(f"{url}: {e}")
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("download failed:\n" + "\n".join(errors[-6:]))


def ensure(model: str = DEFAULT_MODEL, progress=None) -> tuple[Path, Path]:
    """Return (gguf_path, tokenizer_json), downloading what is missing.

    ``model`` may also be a path to a local PQ2_0 GGUF file.
    """
    for rf in TOKENIZER_FILES:
        if not is_installed(rf):
            download(rf, progress)
    tok = models_dir() / TOKENIZER_FILES[0].local
    if model in MODELS:
        rf = MODELS[model]
        path = models_dir() / rf.local if is_installed(rf) else download(rf, progress)
        return path, tok
    p = Path(model).expanduser()
    if p.exists():
        return p, tok
    raise KeyError(f"unknown model '{model}'; choose from {', '.join(MODELS)} or give a .gguf path")


def list_models() -> list[dict]:
    return [{"name": k, "file": v.local, "size": v.size, "installed": is_installed(v), "repo": v.repo,
             "revision": v.revision} for k, v in MODELS.items()]


def cli_progress(done: int, total: int, secs: float) -> None:
    rate = done / max(secs, 1e-6) / 1e6
    sys.stderr.write(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB  {rate:6.1f} MB/s")
    if done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()
