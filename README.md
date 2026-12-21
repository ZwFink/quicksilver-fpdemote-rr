# Quicksilver: FP64 record, replay with FP32 demotion

This demo uses Mneme to record the Quicksilver `CycleTrackingKernel` in full FP64.
Then the demo uses the Mneme Python API to replay the recording with the
[DemoteFP](https://github.com/ZwFink/fpdemote) pass plugin.
This plugin computes each `double` operation in `float`.
Then the demo compares the output of the replay with the FP64 output of the recording.
The result is one number: the relative L2 error of the scalar flux.

The purpose of the demo is to show that you can use the recording of a kernel as a harness for experiments on precision.
You do not have to build the application again or run it again.

The demo is for Tuolumne (MI300A, gfx942) with ROCm 6.4.3.
The demo does not need anything outside this directory.

## Run the demo

```bash
./setup.sh     # clones and builds everything, about 20 minutes
./run-all.sh   # records, replays and compares
```

Both scripts load their environment from `env.sh` (modules `rocm/6.4.3`, `cmake/3.29.2`, `python/3.12.2`).
`run-all.sh` needs a GPU.
The login nodes on Tuolumne have a GPU.
If you do not use a login node, run `run-all.sh` inside `flux alloc -N1 --bank=<your bank>`.

To work interactively, run `source env.sh`.
You can do this from any directory.

`setup.sh` clones these repositories into `src/`:

| Repository | Branch | Commit at the date of this README |
|---|---|---|
| [LLNL/Mneme](https://github.com/LLNL/Mneme) | `skip-missing-replay-globals` | 9b52df89 (rebased branch) |
| [LLNL/Quicksilver](https://github.com/LLNL/Quicksilver) | `master` | eb68bb8 (annotated at build time) |
| [ZwFink/fpdemote](https://github.com/ZwFink/fpdemote) | `main` | ec1ae16 |

Then `setup.sh` creates a Python venv (`numpy`, `PyYAML`, `optuna`, `scipy`) in `venv/`.
Then it builds these items:

- The DemoteFP plugin, into `build/fpdemote/libDemoteFP.so`.
  The build uses the LLVM of ROCm, which is also the LLVM that Proteus uses.
- Mneme, into `install/mneme`.
  The build also includes the Proteus version that Mneme pins (`src/mneme/PROTEUS_VERSION`).
  CMake fetches this version of Proteus.
- Quicksilver, into `qs/qs`.
  `build-qs.sh` builds Quicksilver for HIP, without MPI, and with `-fgpu-rdc`.
  It compiles Quicksilver with the Proteus pass and links it with Proteus and Mneme.
  It applies `scalar-flux.patch` to a build copy of `Tallies.cc` in `qs/`.
  The checkout in `src/quicksilver/` stays clean.

Running `setup.sh` again updates each clone to the latest commit of its branch and rebuilds the demo.
Create a new recording with the annotated executable.
Older recordings lack the scalar-flux names.

Do not move this directory after the build.
The venv and the run paths of the libraries are absolute.
To share or move the demo, copy only the scripts (see [Contents](#contents)) to the new location.
Then run `setup.sh` in the new location.

## What `run-all.sh` does

1. **Record.**
   `run-all.sh` runs `mneme record -rdb db -mr 1 -- ../qs/qs -n 20000 -X 8 -Y 8 -Z 8 -x 8 -y 8 -z 8 -N 1` in `run-rec/`.
   This command records the first `CycleTrackingKernel` launch of cycle 0 (grid 16, block 128, 2000 particles), in FP64.
2. **Replay and compare.**
   `scripts/qs_replay.py` registers DemoteFP with Mneme's `BaseExecutor` and runs a custom `FluxStage`.
   The stage builds the recorded kernel with `demote-fp,default<O3>` and launches it from the recorded prologue.
   It compares the named scalar-flux arrays against the FP64 epilogue and prints the relative L2 error.
   `run-all.sh` saves this number in `compare.txt`.
   The optimized IR goes to `replay/kernel.opt.ll` and the replay tallies go to `replay/run0.npz`.

### Named scalar flux

Each Quicksilver task stores the energy groups of consecutive cells in one contiguous allocation.
After tally initialization, the patch calls `mneme::name` on a two-dimensional
`mneme::MDSpan` with shape `(cells, energy groups)`.
Names follow `scalar_flux.<domain>.<task>` with zero-based indices.
To try two tasks per domain, append `-F 2 -C 2 -B 2` to `QSARGS` in `env.sh`.
Keep the tally counts aligned because Quicksilver uses the flux replication count when summing cell tallies.

For example, inside the replay stage you can inspect the first task in domain 0.

```python
name = "scalar_flux.0.0"
expected = experiment.recording.epilogue[name]
result = kernel.launch(1)
actual = result.memory[name]
```

The stage opens `experiment.recording.epilogue.arrays` once for all tasks.
It reads each named NumPy array from live replay memory before the next launch overwrites it.
Each `run<i>.npz` contains only these arrays under their original names.
The comparison checks that names and shapes agree and computes one error across all cells, groups, tasks and domains.

```
error = ||flux_replay - flux_recorded||_2 / ||flux_recorded||_2
```

To compare a saved result again or run an FP64 control with two launches, use the same recording.

```bash
source env.sh
DB=$(grep -l CycleTrackingKernel run-rec/db/*.json)
python scripts/qs_compare.py --record-db "$DB" --image replay/run0.npz
python scripts/qs_replay.py --record-db "$DB" --out build/fp64 --pipeline 'default<O3>' --repeats 2
```

### The demotion

The `demote-fp` pass demotes the following categories of FP64 operations to FP32:

- **arithmetic:** `fadd`, `fsub`, `fmul`, `fdiv`, `frem`, `fneg` and `fcmp`, and the `sqrt`, `fabs`, `fma` and `fmuladd` intrinsics.
- **math:** The plugin changes calls to the AMD math library (`__ocml_*_f64`) and the equivalent `llvm.*.f64` intrinsics to their `f32` versions.
- **atomics:** The plugin changes `atomicrmw fadd`/`fsub` on `double` to a compare-and-swap loop that adds in `float`.
  QS uses these atomics to accumulate its tallies.

Loads, stores and the memory layout stay `double`.
The plugin converts each value to `float` for the operation, and then converts the result back to `double`.
The plugin runs before the O3 pipeline of Proteus.

The replay must use the serial code generation of Proteus (`PROTEUS_CODEGEN=serial` in `env.sh`).
This is the path that runs pass plugins.

Run the comparison tests without a GPU using `python -m unittest discover -s scripts` after sourcing `env.sh`.

For other kernels, pass `--verify` to `scripts/qs_replay.py` to run Mneme's exact verification once.
This checks the recorded buffers and available device globals and skips scalar-flux extraction and NPZ export.
Run `tests/globals/run.sh` on a GPU to test a kernel with two used globals and one absent from the replay module.

## Contents

| Path | What it is |
|---|---|
| `env.sh` | The modules, the paths, the settings for Proteus, and the QS arguments (`QSARGS`). |
| `setup.sh` | Clones the sources, creates the venv, and runs the build scripts. |
| `build-mneme.sh`, `build-qs.sh` | The scripts for the individual builds. |
| `run-all.sh` | Records, replays and compares. |
| `scalar-flux.patch` | Names scalar-flux arrays in Quicksilver. |
| `scripts/qs_replay.py` | Runs the Mneme replay stage and saves the named tallies. |
| `scripts/qs_compare.py` | Computes relative L2 error and supports offline comparison. |

The scripts generate these items: `src/`, `venv/`, `build/`, `install/`, `qs/`, `run-rec/`, `replay/`, `compare.txt`, and the logs.
