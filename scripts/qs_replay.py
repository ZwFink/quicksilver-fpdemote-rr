"""Replay a Quicksilver recording and compare named scalar flux after each launch."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from mneme.mneme_types import ExperimentConfiguration, StageResult, register_stage_result
from mneme.proteus import jit
from mneme.recorded_execution import RecordedExecution
from mneme.replay_executor import BaseExecutor
from mneme.replay_stages import BuildVariant, ReplayExperiment, ReplayStage, StageChain, VerificationStage

from qs_compare import relative_l2, scalar_flux


@register_stage_result
@dataclass
class FluxResult(StageResult):
    kind: ClassVar[str] = "scalar_flux"
    errors: list[float]
    starts_cycle: bool


@dataclass(frozen=True)
class FluxStage(ReplayStage):
    kind: ClassVar[str] = FluxResult.kind
    out: str
    repeats: int
    purge_autoinit: bool
    previous: str | None = None

    def execute(self, experiment: ReplayExperiment) -> FluxResult:
        with experiment.recording.epilogue.arrays as arrays:
            recorded = scalar_flux(arrays)

        artifact = experiment.build(BuildVariant(purge_autoinit=self.purge_autoinit))
        errors = []
        with experiment.load(artifact) as kernel:
            # CycleFinalize clears every tally. Inspect the recorded inputs once,
            # before any repeat can overwrite them with its own replayed flux.
            starts_cycle = not any(np.any(a) for a in scalar_flux(kernel.inputs).values())
            for i in range(self.repeats):
                if self.previous is not None and not starts_cycle:
                    with np.load(Path(self.previous) / f"run{i}.npz") as prior:
                        carry_flux(kernel.inputs, prior)
                result = kernel.launch(1)
                # The next launch overwrites live device memory.
                replay = scalar_flux(result.memory)
                errors.append(relative_l2(recorded, replay))
                np.savez(Path(self.out) / f"run{i}.npz", **replay)
        return FluxResult(errors, starts_cycle)


def carry_flux(inputs, previous):
    names = {name for name in inputs if name.startswith("scalar_flux.")}
    if not names or names != previous.keys():
        raise ValueError("Scalar flux names changed between launches")
    for name in names:
        inputs[name] = previous[name]


# TODO: Move chronological iteration into Mneme and keep the full-cycle check here.
def ordered_launches(records):
    """Resolve chronological launch positions independently of record ID ordering."""
    count = records.total_launches
    if not count or count != len(records):
        raise ValueError(f"expected a complete recording, TotalLaunches={count}, captured={len(records)}")
    by_launch = {record.launch_index: rid for rid, record in records.items()}
    if len(by_launch) != len(records) or None in by_launch:
        raise ValueError("recordings need unique LaunchIndex values")
    launches = range(1, count + 1)
    if not all(index in by_launch for index in launches):
        raise ValueError(f"expected launches 1 through {count}, found {sorted(by_launch)}")
    return [by_launch[index] for index in launches]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record-db", required=True, help="recording JSON (one kernel)")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--record-id", help="replay only this instance")
    selection.add_argument("--all-instances", action="store_true", help="require and replay every kernel launch (default for scalar flux)")
    p.add_argument("--independent", action="store_true",
                   help="restore recorded flux instead of carrying it across launches")
    p.add_argument("--pipeline", required=True, help="LLVM opt -passes textual pipeline")
    p.add_argument("--pass-plugin", action="append", default=[], help="pass plugin .so (repeatable)")
    p.add_argument("--purge-autoinit", action="store_true",
                   help="run Mneme's purge-autoinit pipeline first (as tracked builds do)")
    p.add_argument("--codegen-opt", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1, help="replays per launch, each with its own flux history within a cycle")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--verify", action="store_true",
                   help="run Mneme's exact verification stage once for any recorded kernel")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.repeats < 1:
        p.error("--repeats must be positive")

    if a.verify and (a.repeats != 1 or a.purge_autoinit):
        p.error("--verify requires one launch with auto-initialization intact")
    if a.verify and a.all_instances:
        p.error("--all-instances requires scalar-flux comparison")
    if a.verify or a.record_id is not None:
        if a.independent:
            p.error("--independent cannot be combined with --record-id or --verify")
        result = replay(a, a.record_id, out)
        if a.verify:
            if not result.verified:
                raise SystemExit("Mneme verification failed")
            print("PASS")
        else:
            for error in result.errors:
                print(f"scalar flux relative L2 error: {error:.3e}")
        return

    records = RecordedExecution.from_json(a.record_db)
    try:
        ids = ordered_launches(records)
    except ValueError as error:
        p.error(str(error))

    print("launch\trecord_id\trepeat\trelative_l2\tcycle")
    cycle = 0
    previous = None
    for index, rid in enumerate(ids, start=1):
        directory = out / f"launch{index}"
        directory.mkdir(exist_ok=True)
        result = replay(a, rid, directory, previous)
        if index > 1 and result.starts_cycle:
            cycle += 1
        if not a.independent:
            previous = str(directory)
        for repeat, error in enumerate(result.errors):
            print(f"{index}\t{rid}\t{repeat}\t{error}\t{cycle}", flush=True)


def replay(a, record_id, out, previous=None):
    stage = VerificationStage() if a.verify else FluxStage(str(out), a.repeats, a.purge_autoinit, previous)
    ex = BaseExecutor(record_db=a.record_db, record_id=record_id,
                      stage_chain=StageChain((stage,)), device_id=a.device,
                      pass_plugins=a.pass_plugin)
    kd = ex.kernel_descr
    config = ExperimentConfiguration(grid=kd.grid_dim, block=kd.block_dim,
                                     shared_mem=kd.shared_mem, passes=a.pipeline,
                                     codegen_opt=a.codegen_opt)
    root_ir = ex.link_ir()
    jit.check_pass_pipeline(root_ir, ex.device_arch, a.pipeline, a.codegen_opt)
    with ex:
        outcome = ex.execute(config, root_ir)
        if outcome.exception:
            raise outcome.exception

    return outcome.result.stages[stage.kind].result


if __name__ == "__main__":
    main()
