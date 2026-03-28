#!/usr/bin/env bash
# Setup Modular MAX environment for Tier 2 benchmarks.
# Creates envs/modular/.pixi/ with MAX Engine + project deps via pixi.
# Requires: pixi (https://pixi.sh)
#
# Note: MAX requires NVIDIA driver >= 580 and CUDA >= 13.0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MODULAR_DIR="$SCRIPT_DIR/modular"

echo "=== Setting up Modular MAX env ==="
echo "  Project:    $PROJECT_DIR"
echo "  Pixi root:  $MODULAR_DIR"

# Check pixi is installed
if ! command -v pixi &> /dev/null; then
    echo "ERROR: pixi is not installed."
    echo "Install with: curl -fsSL https://pixi.sh/install.sh | bash"
    exit 1
fi

echo "  pixi: $(pixi --version)"

# Check NVIDIA driver version
DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2>/dev/null | head -1 || echo "unknown")
echo "  NVIDIA driver: $DRIVER_VERSION"
if [ "$DRIVER_VERSION" != "unknown" ]; then
    DRIVER_MAJOR=$(echo "$DRIVER_VERSION" | cut -d. -f1)
    if [ "$DRIVER_MAJOR" -lt 580 ]; then
        echo "  WARNING: MAX requires driver >= 580 (you have $DRIVER_VERSION)."
        echo "  The engine will fail to initialize. Update your driver first."
    fi
fi

# Install pixi environment
cd "$MODULAR_DIR"
pixi install

# Fix huggingface-hub version conflict:
# MAX pulls in huggingface-hub>=1.0 via conda, but its bundled
# transformers requires <1.0. Downgrade via pip in the pixi env.
pixi run pip install --quiet "huggingface-hub>=0.34.0,<1.0"

# Add .pth file so `import qbench` works from the pixi env
SITE_PACKAGES=$(pixi run python -c "import site; print(site.getsitepackages()[0])")
echo "$PROJECT_DIR/src" > "$SITE_PACKAGES/qbench.pth"
echo "  Installed qbench.pth -> $SITE_PACKAGES/qbench.pth"

# Verify MAX imports
pixi run python << 'PYEOF'
from max.entrypoints.llm import LLM, PipelineConfig
print("MAX LLM import OK")
PYEOF

PIXI_PYTHON="$MODULAR_DIR/.pixi/envs/default/bin/python"

echo ""
echo "=== Modular MAX env ready ==="
echo "Run with: $PIXI_PYTHON scripts/run_tier2_modular.py"
echo "Or with:  cd $MODULAR_DIR && pixi run python ../../scripts/run_tier2_modular.py"
echo "Smoke test: $PIXI_PYTHON scripts/run_tier2_modular.py --iterations 1 --warmup 0 --batch-sizes 1 --prompt-lengths short --precision bf16"
