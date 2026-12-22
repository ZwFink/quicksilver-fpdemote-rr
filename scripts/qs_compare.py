"""Compare named Quicksilver scalar-flux arrays with a recorded FP64 epilogue."""

import argparse

import numpy as np


def scalar_flux(arrays):
    """Copy only the named tallies, retaining their cell and energy-group axes."""
    flux = {name: arrays[name] for name in arrays if name.startswith("scalar_flux.")}
    if not flux:
        raise ValueError("No named scalar flux found. Re-record with annotated Quicksilver.")
    return flux


def relative_l2(recorded, replay):
    if recorded.keys() != replay.keys():
        raise ValueError(f"Scalar flux names differ: {recorded.keys() ^ replay.keys()}")

    # Accumulate over all domains and tasks, weighting each element equally.
    squared_error = squared_norm = 0.0
    for name, ref in recorded.items():
        actual = replay[name]
        if actual.shape != ref.shape:
            raise ValueError(f"{name} shape differs: recorded {ref.shape}, replay {actual.shape}")
        squared_error += np.sum((actual - ref) ** 2)
        squared_norm += np.sum(ref ** 2)
    if squared_norm == 0:
        raise ValueError("Recorded scalar flux is all zero")
    return float(np.sqrt(squared_error / squared_norm))


def main():
    from mneme.recorded_execution import RecordedExecution

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-db", required=True)
    p.add_argument("--record-id")
    p.add_argument("--image", required=True, help="named replay tallies (.npz)")
    a = p.parse_args()

    records = RecordedExecution.from_json(a.record_db)
    if a.record_id is None and len(records) != 1:
        p.error("specify --record-id when the database has multiple instances")
    recording = records[a.record_id] if a.record_id is not None else next(iter(records.values()))
    with recording.epilogue.arrays as arrays:
        recorded = scalar_flux(arrays)
    with np.load(a.image) as arrays:
        error = relative_l2(recorded, scalar_flux(arrays))
    print(f"scalar flux relative L2 error: {error:.3e}")


if __name__ == "__main__":
    main()
