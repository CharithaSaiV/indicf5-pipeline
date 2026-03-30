#!/usr/bin/env bash
set -e

echo "=== IndicF5 Pipeline Setup ==="

# 1. Python 3.10
if ! command -v python3.10 &>/dev/null; then
  echo "Installing Python 3.10..."
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update -y
  sudo apt-get install -y python3.10 python3.10-venv python3.10-distutils
fi

# 2. ffmpeg
if ! command -v ffmpeg &>/dev/null; then
  echo "Installing ffmpeg..."
  sudo apt-get install -y ffmpeg
fi

# 3. Virtual environment
VENV_DIR="indicf5_env"
if [ ! -d "$VENV_DIR" ]; then
  python3.10 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# 4. Install dependencies
pip install --upgrade pip
pip install torch==2.4.0+cpu torchaudio==2.4.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/ai4bharat/IndicF5.git
pip install transformers==4.44.0 streamlit soundfile jiwer \
  pydub librosa numpy python-dotenv safetensors

# 5. Apply torchaudio meta-tensor patch
echo "Applying torchaudio patch..."
python patches/torchaudio_melscale_fix.py

# 6. Copy patched model.py (run after first model download)
echo ""
echo "NOTE: After running the app for the first time (which downloads the model),"
echo "apply the model patch with:"
echo "  bash patches/apply_model_patch.sh"
echo ""
echo "=== Setup complete. Activate env with: source $VENV_DIR/bin/activate ==="
