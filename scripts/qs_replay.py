"""Replay a Quicksilver recording and compare named scalar flux after each launch."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from mneme.mneme_types import ExperimentConfiguration, StageResult, register_stage_result
from mneme.proteus import jit
from mneme.replay_executor import BaseExecutor
from mneme.replay_stages import BuildVariant, ReplayExperiment, ReplayStage, StageChain, VerificationStage

from qs_compare import relative_l2, scalar_flux


@register_stage_result
@dataclass
class FluxResult(StageResult):
    kind: ClassVar[str] = "scalar_flux"
    errors: list[float]


@dataclass(frozen=True)
class FluxStage(ReplayStage):
    kind: ClassVar[str] = FluxResult.kind
    out: str
    repeats: int
    purge_autoinit: bool

    def execute(self, experiment: ReplayExperiment) -> FluxResult:
        with experiment.recording.epilogue.arrays as arrays:
            recorded = scalar_flux(arrays)

        artifact = experiment.build(BuildVariant(purge_autoinit=self.purge_autoinit))
        errors = []
        with experiment.load(artifact) as kernel:
            for i in range(self.repeats):
                result = kernel.launch(1)
                # The next launch overwrites live device memory.
                replay = scalar_flux(result.memory)
                errors.append(relative_l2(recorded, replay))
                np.savez(Path(self.out) / f"run{i}.npz", **replay)
        return FluxResult(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record-db", required=True, help="recording JSON (one kernel)")
    p.add_argument("--record-id", default=None, help="instance id; inferred if the JSON has one")
    p.add_argument("--pipeline", required=True, help="LLVM opt -passes textual pipeline")
    p.add_argument("--pass-plugin", action="append", default=[], help="pass plugin .so (repeatable)")
    p.add_argument("--purge-autoinit", action="store_true",
                   help="run Mneme's purge-autoinit pipeline first (as tracked builds do)")
    p.add_argument("--codegen-opt", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1, help="launches, each from the restored prologue")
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
    stage = VerificationStage() if a.verify else FluxStage(a.out, a.repeats, a.purge_autoinit)
    ex = BaseExecutor(record_db=a.record_db, record_id=a.record_id,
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
        (out / "kernel.opt.ll").write_text(str(outcome.last_artifact.ir_module))

    result = outcome.result.stages[stage.kind].result
    if a.verify:
        if not result.verified:
            raise SystemExit("Mneme verification failed")
        print("PASS")
        return
    for error in result.errors:
        print(f"scalar flux relative L2 error: {error:.3e}")


if __name__ == "__main__":
    main()
