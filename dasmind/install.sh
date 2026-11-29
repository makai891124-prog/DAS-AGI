#!/usr/bin/env bash
# DASMind installer: virtualenv + native kernel build + verified model download (+ macOS app launcher).
#
#   ./install.sh                     # bonsai-1.7b, creates ~/Applications/DASMind.app on macOS
#   ./install.sh --model bonsai-4b   # pick another model (bonsai-1.7b | bonsai-4b | bonsai-8b)
#   ./install.sh --mirror            # models via https://hf-mirror.com, Python packages via the TUNA PyPI mirror
#   ./install.sh --no-app            # skip the .app launcher
#   ./install.sh --dev               # editable install (keeps bench/ and tools/ usable from this checkout)
#
# Everything lives in $DASMIND_HOME (default ~/.dasmind): venv/, lib/, models/, data/dasmind.db
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="bonsai-1.7b"
MAKE_APP=1
PIP_TARGET="$HERE"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --mirror) export HF_ENDPOINT="https://hf-mirror.com"
              export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"; shift ;;
    --no-app) MAKE_APP=0; shift ;;
    --dev) PIP_TARGET="-e $HERE"; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

export DASMIND_HOME="${DASMIND_HOME:-$HOME/.dasmind}"
VENV="${DASMIND_VENV:-$DASMIND_HOME/venv}"
die() { echo "error: $*" >&2; exit 1; }

arch="$(uname -m)"
[[ "$arch" == "arm64" || "$arch" == "aarch64" ]] || die "DASMind needs a 64-bit ARM CPU with I8MM (Apple M2 or newer); found $arch"
if [[ "$(uname -s)" == "Darwin" && "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)" != "1" ]]; then
  die "this Mac lacks the Armv8.6 I8MM instructions the kernel uses (Apple M1). Apple M2 or newer is required."
fi
command -v "${CXX:-clang++}" >/dev/null || {
  [[ "$(uname -s)" == "Darwin" ]] && echo "Installing the Xcode command line tools is required: xcode-select --install" >&2
  die "clang++ not found"
}
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python >= 3.10 required ($("$PY" -V 2>&1))"

echo "==> virtualenv: $VENV"
[[ -x "$VENV/bin/python" ]] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
# shellcheck disable=SC2086
"$VENV/bin/python" -m pip install --quiet --upgrade $PIP_TARGET

echo "==> building the native ternary kernel"
"$VENV/bin/python" -c "from dasmind.engine import build_kernel; print('   ', build_kernel(verbose=True))"

echo "==> downloading $MODEL (SHA-256 verified)"
"$VENV/bin/dasmind" download "$MODEL"

mkdir -p "$HOME/.local/bin"
ln -sf "$VENV/bin/dasmind" "$HOME/.local/bin/dasmind"

if [[ "$(uname -s)" == "Darwin" && "$MAKE_APP" == "1" ]]; then
  echo "==> creating ~/Applications/DASMind.app"
  DASMIND_MODEL="$MODEL" bash "$HERE/tools/make_app.sh"
fi

cat <<EOF

DASMind is installed.
  start the web app :  $HOME/.local/bin/dasmind serve --model $MODEL --open
  terminal chat     :  $HOME/.local/bin/dasmind chat --model $MODEL
  stop the server   :  $HOME/.local/bin/dasmind stop
  data directory    :  $DASMIND_HOME
EOF
[[ "$(uname -s)" == "Darwin" && "$MAKE_APP" == "1" ]] && echo "  or double-click   :  ~/Applications/DASMind.app"
echo
echo "Created using Bonsai by Prism ML (Apache-2.0)."
