"""Checks the replay of tests/globals/globals.hip against its recording. Prints one
PASS or FAIL line and exits non-zero on failure."""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from mneme_snapshot import KIND_BYTES, KIND_DIFF, _header, load_image, read_snapshot  # noqa: E402

N = 1024


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-db", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--replay-log", required=True)
    a = p.parse_args()

    failures = []

    def check(ok, what):
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            failures.append(what)

    insts = json.load(open(a.record_db))["instances"]
    inst = next(iter(insts.values()))
    base = os.path.dirname(os.path.abspath(a.record_db))
    pro_fn, epi_fn = os.path.join(base, inst["Prologue"]), os.path.join(base, inst["Epilogue"])
    layouts = [_header(memoryview(open(f, "rb").read()))[:2] for f in (pro_fn, epi_fn)]
    check(layouts == [(KIND_BYTES, 1), (KIND_DIFF, 2)], f"snapshot layouts are bytes v1 and diff v2: {layouts}")
    prologue = read_snapshot(pro_fn)
    recorded = read_snapshot(epi_fn, base=prologue)
    replay = load_image(a.image)

    def i32(img, name):
        return int(img.globals[name].data.view(np.int32)[0])

    check(set(prologue.globals) == {"g_count", "g_coeffs", "g_unused"},
          f"recording has the three globals: {sorted(prologue.globals)}")
    check(i32(prologue, "g_count") == 0 and i32(recorded, "g_count") == N,
          "recorded g_count goes from 0 to N")
    check("g_count" in replay.globals and i32(replay, "g_count") == N, "replay reads back g_count == N")
    check("g_coeffs" in replay.globals
          and np.array_equal(replay.globals["g_coeffs"].data, recorded.globals["g_coeffs"].data),
          "replay reads back g_coeffs (32 bytes) as recorded")
    log = open(a.replay_log).read()
    check("g_unused" not in replay.globals and "skipping global g_unused" in log,
          "g_unused is skipped with a warning")
    same = all(np.array_equal(replay.blobs[addr].data, blob.data) for addr, blob in recorded.blobs.items())
    check(set(replay.blobs) == set(recorded.blobs) and same, f"all {len(recorded.blobs)} buffers match the epilogue")

    if failures:
        print(f"FAIL: {len(failures)} check(s) failed")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
