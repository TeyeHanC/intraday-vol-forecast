# Source this on macOS if `import xgboost` fails with "Library not loaded: libomp.dylib".
# Preferred permanent fix: brew install libomp
# Fallback: use the libomp that ships with a local conda install.
_omp=/opt/homebrew/Caskroom/miniconda/base/pkgs/llvm-openmp-23.1.1-hdb3d66b_0/lib
if [ -d "$_omp" ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$_omp${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
fi
unset _omp
