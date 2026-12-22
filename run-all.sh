#!/bin/bash
# Record consecutive FP64 launches and compare each demoted replay with its own epilogue.
# Needs a GPU and the build from setup.sh.
set -eo pipefail
W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$W/env.sh"
set -u
cd "$W"

# Mneme has no unlimited sentinel. Use the maximum uint64 for both capture limits.
max_records=18446744073709551615
rm -rf run-rec replay && mkdir -p run-rec
cat > run-rec/tracking.yaml <<YAML
recording:
  defaults:
    max_records: 0
  kernel_overrides:
    - match:
        demangled_regex: CycleTrackingKernel
      max_records: $max_records
      max_records_per_instance: $max_records
YAML
(cd run-rec && mneme record -rdb db --filter-config tracking.yaml -- ../qs/qs $QSARGS > rec.log 2>&1)
DB=$(grep -l CycleTrackingKernel run-rec/db/*.json)

python scripts/qs_replay.py --record-db "$DB" --out replay \
  --pass-plugin "$DEMOTE_PLUGIN" --pipeline 'demote-fp,default<O3>' 2> replay.log | tee compare.txt
python scripts/plot-flux-error.py
du -sch run-rec replay compare.txt replay.log >&2
