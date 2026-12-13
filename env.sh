cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 TORCH_EXTENSIONS_DIR="$PWD/.extensions"
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export NUMPY_MADVISE_HUGEPAGE=0
