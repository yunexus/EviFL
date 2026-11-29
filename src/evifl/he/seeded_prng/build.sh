#!/usr/bin/env bash
# Build the seedable random-number engine libseeded_prng.so, linked against the libOPENFHEcore shipped with the openfhe
# package of the active Python environment.
# Usage: bash src/evifl/he/seeded_prng/build.sh   (after conda activate evifl)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LIBDIR="$(python - <<'PY'
import glob, os, openfhe
d = os.path.dirname(openfhe.__file__)
libs = glob.glob(os.path.join(d, "**", "libOPENFHEcore*.so*"), recursive=True) + \
       glob.glob(os.path.join(os.path.dirname(d), "openfhe*.libs", "libOPENFHEcore*.so*"))
print(os.path.dirname(sorted(libs)[0]))
PY
)"
CORE="$(ls "$LIBDIR"/libOPENFHEcore*.so* | head -1)"
echo "openfhe core: $CORE"
g++ -O2 -std=c++17 -fPIC -shared -I"$HERE/include" "$HERE/seeded_prng.cpp" "$CORE" \
    -Wl,-rpath,"$LIBDIR" -o "$HERE/libseeded_prng.so"
echo "built $HERE/libseeded_prng.so"
