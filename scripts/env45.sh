# Source from the checkout on the Hygon host. Override paths via exported variables.
export DATA_ROOT="${DATA_ROOT:-$(cd ../gempy_10000 && pwd)}"
export GENERATOR_ROOT="${GENERATOR_ROOT:-$DATA_ROOT}"
export RUN_ROOT="${RUN_ROOT:-$PWD/../GravInvHires_runs}"
export CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/GravInvHires/v1}"
export TRAIN_ENV="${TRAIN_ENV:-$HOME/anaconda3/envs/PyTorch}"
export DTK_HOME="${DTK_HOME:-/opt/dtk}"
export ROCM_PATH="$DTK_HOME" HIP_PATH="$DTK_HOME/hip"
export LD_LIBRARY_PATH="$DTK_HOME/lib:$DTK_HOME/hip/lib:/opt/hyhal/lib:$TRAIN_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$TRAIN_ENV/bin:$DTK_HOME/bin:$DTK_HOME/hip/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/local/deps"
