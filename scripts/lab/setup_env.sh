#!/usr/bin/env bash
# Create the project's own conda env at ~/ece147a/env (conda-forge only, so no
# shared env or default-channel setting on the lab account is touched), then
# install the pinned training stack from the course requirements.
# Usage: bash scripts/lab/setup_env.sh
set -euo pipefail

ROOT="${ROOT:-$HOME/ece147a}"
CONDA="${CONDA:-$HOME/miniconda3/bin/conda}"
ENV="$ROOT/env"
REPO="$ROOT/emg2qwerty"

if [[ ! -x "$ENV/bin/python" ]]; then
  "$CONDA" create -y -p "$ENV" -c conda-forge --override-channels python=3.10 pip
fi
PIP=("$ENV/bin/python" -m pip)

# RTX 2080 Ti (sm_75) is supported by the CUDA 12.1 wheels; the driver supports CUDA 13.
# torchvision is pulled in by lightning-bolts; pin the release that matches torch 2.3.0,
# and keep all three pinned below, or pip upgrades torch to satisfy a newer torchvision.
TORCH_PINS=("torch==2.3.0" "torchaudio==2.3.0" "torchvision==0.18.0")
"${PIP[@]}" install "${TORCH_PINS[@]}" --index-url https://download.pytorch.org/whl/cu121

"${PIP[@]}" install "${TORCH_PINS[@]}" --extra-index-url https://download.pytorch.org/whl/cu121 \
  "setuptools==69.5.1" "numpy==1.26.4" "scipy==1.13.1" "h5py==3.11.0" "pandas==2.2.2" \
  "hydra-core==1.3.2" "hydra-submitit-launcher==1.2.0" "omegaconf==2.3.0" \
  "pytorch-lightning==1.8.6" "torchmetrics==0.11.4" "lightning-bolts==0.7.0" \
  "python-levenshtein>=0.25.0" "unidecode==1.3.8" "nltk==3.8.1" "click==8.1.7" \
  "pytest==7.4.4" tensorboard matplotlib

# KenLM python bindings: required (emg2qwerty/decoder.py imports kenlm). The build
# needs a C++ compiler and the Python headers (python3-dev).
"${PIP[@]}" install https://github.com/kpu/kenlm/archive/master.zip \
  || echo "ERROR: kenlm build failed; install python3-dev and a C++ compiler, then rerun"

"${PIP[@]}" install --no-deps -e "$REPO"

"$ENV/bin/python" - <<'EOF'
import torch, torchaudio, pytorch_lightning as pl
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
      "| torchaudio", torchaudio.__version__, "| PL", pl.__version__)
try:
    import kenlm  # noqa: F401
    print("kenlm OK")
except ImportError:
    print("kenlm missing")
EOF
