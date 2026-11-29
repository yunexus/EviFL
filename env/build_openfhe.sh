#!/usr/bin/env bash
# Build OpenFHE 1.5.1 and openfhe-python v1.5.1.0 from source and replace the openfhe package installed by pip.
#
# Why: the openfhe 1.5.1 wheels on pip are built for Ubuntu 22.04 / 24.04 only (suffix .22.4 / .24.4) and need
# GLIBC 2.32. On Ubuntu 20.04 (GLIBC 2.31) the import fails; to keep the same OpenFHE version, build it from source.
# Not needed where the pip wheel imports fine.
# Everything is installed under work/third_party/ (no sudo, the system is not modified); the openfhe Python module
# goes into site-packages of the active conda environment.
#
# Usage (in the repository root, after conda activate evifl): bash env/build_openfhe.sh      about 15-30 minutes
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/work/third_party"
PREFIX="$TP/openfhe-install"
JOBS="${JOBS:-40}"
mkdir -p "$TP"
cd "$TP"

[ -d openfhe-development ] || git clone --depth 1 --branch v1.5.1 https://github.com/openfheorg/openfhe-development.git
[ -d openfhe-python ] || git clone --depth 1 --branch v1.5.1.0 https://github.com/openfheorg/openfhe-python.git
python -m pip install --target "$TP/pybind11_pkg" "pybind11==2.13.6" -q

# 1 OpenFHE C++ library (same defaults as the pip build: OpenMP on, no tests / examples / benchmarks)
cmake -S openfhe-development -B openfhe-development/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXTRAS=OFF -DWITH_OPENMP=ON \
      -DCMAKE_INSTALL_RPATH='$ORIGIN' 
cmake --build openfhe-development/build -j "$JOBS"
cmake --install openfhe-development/build

# 2 Python bindings
cmake -S openfhe-python -B openfhe-python/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$PREFIX;$TP/pybind11_pkg/pybind11/share/cmake/pybind11" \
      -DPYTHON_EXECUTABLE="$(which python)" -Dpybind11_DIR="$TP/pybind11_pkg/pybind11/share/cmake/pybind11" \
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN/lib' 
cmake --build openfhe-python/build -j "$JOBS"

# 3 replace the openfhe package in site-packages, keeping the layout of the pip build (openfhe/openfhe*.so +
#   openfhe/lib/libOPENFHE*.so*); the extension module finds the libraries via RUNPATH $ORIGIN/lib, the libraries
#   find each other via $ORIGIN; the system libgomp is used
SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
PKG="$SITE/openfhe"
[ -d "$PKG" ] || { echo "run pip install -r env/requirements.lock.txt first"; exit 1; }
rm -rf "$PKG"/openfhe*.so "$PKG"/lib
mkdir -p "$PKG/lib"
cp openfhe-python/build/openfhe*.so "$PKG/"
cp -P "$PREFIX"/lib/libOPENFHE*.so* "$PKG/lib/"
echo "OS_NAME=Ubuntu OS_RELEASE=20.04 OPENFHE_TAG=v1.5.1 OPENFHE_PYTHON_TAG=v1.5.1.0 (built from source, env/build_openfhe.sh)" > "$PKG/build-config.txt"
python -c "import openfhe, sys; print('openfhe imported:', openfhe.__file__)"
