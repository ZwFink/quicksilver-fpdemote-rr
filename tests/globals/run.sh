#!/bin/bash
# Builds tests/globals/globals.hip like Quicksilver (see build-qs.sh), records its kernel,
# replays it with scripts/qs_replay.py (pipeline default<O3>), and verifies the buffers and
# both used globals against the recorded epilogue. Needs a GPU and the build from setup.sh.
# Writes everything to tests/globals/out/.
# Set QS_REPLAY to run another version of the replay script.
set -eo pipefail
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$(cd "$T/../.." && pwd)
source "$W/env.sh"
set -u
QS_REPLAY=${QS_REPLAY:-$W/scripts/qs_replay.py}
OUT=$T/out
rm -rf "$OUT" && mkdir -p "$OUT/rec"

$LLVM/bin/clang++ -O3 -g -std=c++17 -x hip --offload-arch=$GPU_ARCH -fgpu-rdc -Wno-unused-result \
  -fplugin=$MNEME/lib64/libProteusPass.so -fpass-plugin=$MNEME/lib64/libProteusPass.so \
  -Xclang -mllvm -Xclang -force-proteus-jit-annotate-all -fplugin=$MNEME/lib64/libProteusASTChecker.so \
  -fno-discard-value-names -I$MNEME/include -c "$T/globals.hip" -o "$OUT/globals.o"
$LLVM/bin/clang++ -O3 -fgpu-rdc --hip-link --offload-arch=$GPU_ARCH \
  -Xoffload-linker --load-pass-plugin=$MNEME/lib64/libProteusPassOffload.so \
  -L$MNEME/lib64 -lproteus -lmnemert -Wl,-rpath,$MNEME/lib64 "$OUT/globals.o" -o "$OUT/globals" \
  -L$ROCM_PATH/lib -lamdhip64 -Wl,-rpath,$ROCM_PATH/lib

(cd "$OUT/rec" && mneme record -rdb db -mr 1 -- ../globals > rec.log 2>&1)
DB=$(ls "$OUT"/rec/db/*.json)
MNEME_LOG_LEVEL=debug python "$QS_REPLAY" --record-db "$DB" --out "$OUT/replay" --verify --pipeline 'default<O3>' > "$OUT/replay.log" 2>&1 || {
  tail -5 "$OUT/replay.log"
  echo "FAIL: replay failed (log: $OUT/replay.log)"
  exit 1
}
# Exact verification ignores missing globals. Check which ones Mneme loaded.
for expected in "Copying data of variable g_count to device" \
                "Copying data of variable g_coeffs to device" \
                "Skipping global variable 'g_unused'" \
                "Initialized 2 globals, skipped 1"; do
  grep -Fq "$expected" "$OUT/replay.log" || {
    echo "FAIL: missing '$expected' in $OUT/replay.log"
    exit 1
  }
done
grep -Fx PASS "$OUT/replay.log"
