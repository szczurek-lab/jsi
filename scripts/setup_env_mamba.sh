#!/usr/bin/env bash
set -euo pipefail

USAGE="Usage: $0 [--prefix|-p PATH] [--extra NAME]... [--cpu]
  --prefix, -p PATH   Optional: Path where the environment should be created
  --extra NAME        Optional, repeatable: extra from pyproject.toml to install
                      (dev, notebook, chemprop, docking-cpu, docking-gpu, peptides)
  --cpu               Optional: install CPU-only PyTorch on Linux (default: CUDA 12.6 if an NVIDIA GPU is found)"

# Parse command-line arguments
ENV_DIR=""
FORCE_CPU=false
EXTRAS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    -p|--prefix)
      if [ -z "${2:-}" ]; then
        echo "Error: --prefix/-p requires a path argument"
        echo "$USAGE"
        exit 1
      fi
      ENV_DIR="$2"
      shift 2
      ;;
    --extra)
      if [ -z "${2:-}" ]; then
        echo "Error: --extra requires a name argument"
        echo "$USAGE"
        exit 1
      fi
      EXTRAS+=("$2")
      shift 2
      ;;
    --cpu)
      FORCE_CPU=true
      shift
      ;;
    *)
      echo "Unknown option: $1"
      echo "$USAGE"
      exit 1
      ;;
  esac
done

# Validate requested extras and note which need special handling
WITH_DEV=false
WITH_DOCKING=false
WITH_DOCKING_GPU=false
for extra in "${EXTRAS[@]+"${EXTRAS[@]}"}"; do
  case "$extra" in
    dev) WITH_DEV=true ;;
    notebook|chemprop|peptides) ;;
    docking-cpu) WITH_DOCKING=true ;;
    docking-gpu) WITH_DOCKING=true; WITH_DOCKING_GPU=true ;;
    *)
      echo "Error: unknown extra '$extra'"
      echo "$USAGE"
      exit 1
      ;;
  esac
done

# Detect platform and pick the matching PyTorch build
OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  # macOS wheels (Apple Silicon, MPS) come from the default index
  TORCH_INDEX_ARGS=()
  TORCH_DESC="default macOS build"
elif [ "$FORCE_CPU" = false ] && command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
  TORCH_INDEX_ARGS=(--index-url https://download.pytorch.org/whl/cu126)
  TORCH_DESC="CUDA 12.6 build"
else
  TORCH_INDEX_ARGS=(--index-url https://download.pytorch.org/whl/cpu)
  TORCH_DESC="CPU-only build"
fi

if [ "$WITH_DOCKING" = true ] && [ "$OS" != "Linux" ]; then
  echo "Error: docking extras are only supported on Linux (the bundled QuickVina2 binary is Linux x86-64)."
  exit 1
fi
if [ "$WITH_DOCKING_GPU" = true ] && [ "$FORCE_CPU" = true ]; then
  echo "Error: --extra docking-gpu cannot be combined with --cpu."
  exit 1
fi

# Verify environment.yml exists
ENV_YML="environment.yml"
if [ ! -f "$ENV_YML" ]; then
  echo "Error: environment.yml not found at: $ENV_YML"
  echo "Run this script from the repository root."
  exit 1
fi

# Extract environment name from environment.yml (used when NOT using --prefix)
ENV_NAME="$(grep -E "^name:" "$ENV_YML" | sed 's/^name:[[:space:]]*//' | sed 's/[[:space:]]*$//')"
if [ -z "$ENV_NAME" ]; then
  echo "Error: Could not extract environment name from environment.yml"
  echo "Please ensure environment.yml contains a 'name:' field."
  exit 1
fi
if [[ "$ENV_NAME" == *"/"* ]]; then
  echo "Error: Invalid environment name in environment.yml: '$ENV_NAME'"
  exit 1
fi

# Verify mamba is installed and available
if ! command -v mamba &> /dev/null; then
  echo "Error: mamba is not installed or not in PATH."
  echo "Please install mamba from: https://mamba.readthedocs.io/en/latest/installation.html"
  exit 1
fi
# Set environment specification: prefix if provided, otherwise use name from environment.yml
if [ -n "$ENV_DIR" ]; then
  ENV_SPEC="-p"
  ENV_LOCATION="$ENV_DIR"
  if [ -d "$ENV_DIR" ]; then
    # mamba refuses to create into an existing non-conda directory (even if empty).
    # Treat an existing directory as an env only if it has conda metadata.
    if [ -d "$ENV_DIR/conda-meta" ]; then
      ENV_EXISTS=true
    else
      echo "Error: Prefix path '$ENV_DIR' already exists but is not a conda environment (missing conda-meta/)."
      echo "Please remove it (e.g. rm -rf '$ENV_DIR') or choose a different --prefix."
      exit 1
    fi
  else
    ENV_EXISTS=false
  fi
else
  ENV_SPEC="-n"
  ENV_LOCATION="$ENV_NAME"
  if mamba env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    ENV_EXISTS=true
  else
    ENV_EXISTS=false
  fi
fi

# Check for C compiler (required for PyTorch compilation with torch.compile)
if ! command -v gcc &> /dev/null && ! command -v clang &> /dev/null; then
  echo "Error: C compiler (gcc or clang) not found."
  echo "A C compiler is required for PyTorch compilation (torch.compile) to work."
  echo "Please install a C compiler:"
  echo "  Ubuntu/Debian: sudo apt-get install build-essential"
  echo "  CentOS/RHEL: sudo yum install gcc gcc-c++ make"
  echo "  macOS: xcode-select --install"
  exit 1
fi

if [ "$ENV_EXISTS" = false ]; then
  if [ -n "$ENV_DIR" ]; then
    # Only ensure the parent directory exists; the prefix dir itself must not exist.
    mkdir -p "$(dirname "$ENV_DIR")"
    # Prefix mode: create the environment at the provided directory
    mamba create --yes --prefix "$ENV_DIR" -f "$ENV_YML"
  else
    # Name mode: create using the name from environment.yml
    mamba env create --yes -f "$ENV_YML"
  fi
fi

if [ "$WITH_DOCKING_GPU" = true ]; then
  echo "Installing Docking GPU additional dependencies (Boost)..."
  mamba install --yes "$ENV_SPEC" "$ENV_LOCATION" -c conda-forge "libboost=1.84.0" "boost-cpp=1.84.0"
fi

# Install PyTorch FIRST (before packages that depend on it)
echo "Installing PyTorch ($TORCH_DESC)..."
mamba run "$ENV_SPEC" "$ENV_LOCATION" pip install torch torchvision ${TORCH_INDEX_ARGS[@]+"${TORCH_INDEX_ARGS[@]}"}

# Install project and requested extras (pip will see PyTorch is already installed)
if [ ${#EXTRAS[@]} -gt 0 ]; then
  EXTRAS_SPEC="[$(IFS=,; echo "${EXTRAS[*]}")]"
else
  EXTRAS_SPEC=""
fi
mamba run "$ENV_SPEC" "$ENV_LOCATION" pip install -e ".${EXTRAS_SPEC}"
if [ "$WITH_DEV" = true ]; then
  mamba run "$ENV_SPEC" "$ENV_LOCATION" pre-commit install
fi

# Verify installation
if mamba run "$ENV_SPEC" "$ENV_LOCATION" python - <<'PY'; then
import sys

# Check package installation
try:
    import joint_improvement  # noqa: F401
    print("joint-improvement package installed")
except ImportError as e:
    print(f"Failed to import joint-improvement: {e}")
    sys.exit(1)

# Check PyTorch
try:
    import torch  # noqa: F401

    print(f"PyTorch {torch.__version__} installed")
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.version.cuda}")
    elif torch.backends.mps.is_available():
        print("MPS (Apple Silicon) available")
    else:
        print("No GPU available (CPU-only mode)")
except ImportError as e:
    print(f"Failed to import PyTorch: {e}")
    sys.exit(1)

# Check RDKit-based calculations
try:
    from joint_improvement.utils.chemistry import calculate_logp, calculate_validity

    assert calculate_validity("CCO")
    print(f"RDKit works (logP of ethanol: {calculate_logp('CCO'):.3f})")
except Exception as e:  # noqa: BLE001
    print(f"RDKit check failed: {e}")
    sys.exit(1)
PY
    echo ""
    echo "=========================================="
    echo "Installation completed successfully!"
    echo "=========================================="
    echo ""
else
    echo ""
    echo "=========================================="
    echo "Installation verification failed!"
    echo "=========================================="
    exit 1
fi
