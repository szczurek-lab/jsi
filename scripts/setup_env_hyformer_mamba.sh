#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="/p/scratch/hai_1287/hyformer"
WITH_DOCKING_GPU=false

while [[ $# -gt 0 ]]; do
	  case $1 in
		      --with-docking-gpu)
			            WITH_DOCKING_GPU=true
				          shift
					        ;;
						    *)
							          echo "Unknown option: $1"
								        echo "Usage: $0 [--with-docking-gpu]"
									      exit 1
									            ;;
										      esac
									      done

									      # Verify env exists
									      if [ ! -d "$ENV_DIR/conda-meta" ]; then
										        echo "Error: '$ENV_DIR' is not a valid conda environment"
											  exit 1
									      fi

									      # Verify mamba
									      if ! command -v mamba &> /dev/null; then
										        echo "Error: mamba not found"
											  exit 1
									      fi

									      # Avoid HOME quota issues
									      export TMPDIR=/p/scratch/hai_1287/tmp
									      export PIP_CACHE_DIR=/p/scratch/hai_1287/pip_cache
									      mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

									      ENV_SPEC="-p"
									      ENV_LOCATION="$ENV_DIR"

									      echo "Using existing environment: $ENV_DIR"

									      # Optional Boost (for docking GPU)
									      if [ "$WITH_DOCKING_GPU" = true ]; then
										        echo "Installing Boost (GPU docking deps)..."
											  mamba install --yes "$ENV_SPEC" "$ENV_LOCATION" -c conda-forge \
												      "libboost=1.84.0" "boost-cpp=1.84.0"
									      fi

									      # Install PyTorch FIRST
									      echo "Installing PyTorch..."
									      mamba run "$ENV_SPEC" "$ENV_LOCATION" \
										        pip install torch torchvision \
											  --index-url https://download.pytorch.org/whl/cu126

									      # Install project
									      echo "Installing project..."
									      mamba run "$ENV_SPEC" "$ENV_LOCATION" \
										        pip install -e ".[dev,docking]"

									      # Setup pre-commit
									      mamba run "$ENV_SPEC" "$ENV_LOCATION" pre-commit install

									      # Verify installation
									      echo "Verifying installation..."

									      mamba run "$ENV_SPEC" "$ENV_LOCATION" python - <<'PY'
import sys

# Check package
try:
    import joint_improvement
    print("joint-improvement installed")
except ImportError as e:
    print(f"Import failed: {e}")
    sys.exit(1)

# Check torch
try:
    import torch
    print(f"PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.version.cuda}")
    else:
        print("CUDA not available")
except ImportError as e:
    print(f"PyTorch failed: {e}")
    sys.exit(1)
PY

echo ""
echo "=========================================="
echo "Setup completed in existing environment!"
echo "=========================================="
