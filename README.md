# Quicksilver: FP64 record, replay with FP32 demotion

See the [hands-on tutorial](TUTORIAL.md) to trace one launch from C++ storage to a relative L2 error and adapt the workflow to another application.

This demo uses Mneme to record the Quicksilver `CycleTrackingKernel` in full FP64.
Then the demo uses the Mneme Python API to replay the recording with the
[DemoteFP](https://github.com/ZwFink/fpdemote) pass plugin.
This plugin computes each `double` operation in `float`.
Then the demo compares the output of the replay with the FP64 output of the recording.
The demo plots the relative L2 error of the scalar flux for every recorded launch.
The first launch of each cycle starts with zero scalar flux.
Later launches in the same cycle start with the previous replay's scalar flux.
Quicksilver carries surviving particles between cycles, but replay restores particle state and all other inputs except flux from the FP64 recording at every launch.
The trajectory therefore measures how tally error accumulates given the recorded FP64 particles.
A full reduced-precision simulation could also change the particle population and future launch sequence.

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
| [LLNL/Mneme](https://github.com/LLNL/Mneme) | [`feature/writable-replay-inputs`](https://github.com/LLNL/Mneme/tree/feature/writable-replay-inputs) | 0b19f8e |
| [LLNL/Quicksilver](https://github.com/LLNL/Quicksilver) | `master` | eb68bb8 (annotated at build time) |
| [ZwFink/fpdemote](https://github.com/ZwFink/fpdemote) | `main` | ec1ae16 |

Then `setup.sh` creates a Python venv (`numpy`, `PyYAML`, `optuna`, `scipy`, `plotnine`) in `venv/`.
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

The Mneme branch provides writable NumPy inputs for accumulated replay.
Rerun `setup.sh` to rebuild both the native library and Python bindings before using accumulated replay.
Rerunning `setup.sh` also updates all three source checkouts to the latest commits on the listed branches.
Create a new recording with the annotated executable.
Older recordings lack the scalar-flux names.

Do not move this directory after the build.
The venv and the run paths of the libraries are absolute.
To share or move the demo, copy only the scripts (see [Contents](#contents)) to the new location.
Then run `setup.sh` in the new location.

## What `run-all.sh` does

1. **Record.**
   `run-all.sh` runs one FP64 cycle (`-N 1`) with 20,000 particles and the default batch settings.
   To record two cycles, change `-N 1` to `-N 2` in `QSARGS` in `env.sh` before running the demo.
   It generates `run-rec/tracking.yaml` to select only `CycleTrackingKernel`.
   It sets both `max_records` and `max_records_per_instance` to the largest unsigned 64-bit integer so every launch is captured, including repeated configurations.
2. **Replay and compare.**
   By default, `scripts/qs_replay.py` replays every instance and checks that the database contains exactly one recording for each `LaunchIndex` from 1 through Mneme's `TotalLaunches`.
   It rejects incomplete recordings before replay and processes complete recordings in launch order.
   For each recording, `FluxStage` builds the kernel with `demote-fp,default<O3>`, restores the prologue and compares the resulting flux with the matching FP64 epilogue.
   The replay tallies go to `replay/launch<index>/run0.npz`.
   Quicksilver clears scalar flux in `Tallies::CycleFinalize`.
   Replay infers a new cycle when **all** recorded input flux arrays are zero and skips the carry for every repeat of that launch.
   Otherwise, it loads the previous launch's arrays and assigns them by name through `kernel.inputs`.
   Each repeat carries its own `run<i>.npz` forward.
   The original snapshots and reference epilogues remain unchanged.
   Add `--independent` to restore FP64 flux at each launch for comparison.
3. **Inspect the trajectory.**
   Open `replay/trajectory.png` or `replay/trajectory.pdf`.
   The tab-separated `compare.txt` contains the launch index, Mneme record ID, zero-based repeat number, relative L2 error and zero-based cycle number.
   Launch numbers continue across cycles, and the plot draws a separate line for each cycle and repeat.
   Run `python scripts/plot-flux-error.py` to regenerate both plots from this table.
   The denominator is the full recorded flux norm at each launch, so changes in this norm also affect the curve.

### Disk usage

`run-all.sh` reports disk usage with `du` after plotting.
In a one-cycle run with the default arguments, Mneme captured 19 launches.
The recording files totaled 182.2 MiB, including 178.9 MiB of prologues.
Replay arrays and plots added 17.3 MiB.
Storage varies with the number of launches and the memory captured at each launch.

### Named scalar flux

Each Quicksilver task stores the energy groups of consecutive cells in one contiguous allocation.
After tally initialization, the patch calls `mneme::name` on a two-dimensional
`mneme::MDSpan` with shape `(cells, energy groups)`.
Names follow `scalar_flux.<domain>.<task>` with zero-based indices.
To try two tasks per domain, append `-F 2 -C 2 -B 2` to `QSARGS` in `env.sh`.
Keep the tally counts aligned because Quicksilver uses the flux replication count when summing cell tallies.

For example, to carry one task forward, assign its previous NumPy output before launch.
The shape and dtype must match. Reading `kernel.inputs[name]` returns a copy, so assign edits back explicitly.

```python
name = "scalar_flux.0.0"
expected = experiment.recording.epilogue[name]
kernel.inputs[name] = previous_flux[name]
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

To check the first saved result, select its record ID from the table.
To replay a single launch from its recorded inputs, pass `--record-id <id>`.
For an FP64 control across all launches, use `--repeats 2` to replay each input twice.

```bash
source env.sh
DB=$(grep -l CycleTrackingKernel run-rec/db/*.json)
RID=$(awk 'NR == 2 {print $2}' compare.txt)
python scripts/qs_compare.py --record-db "$DB" --record-id "$RID" --image replay/launch1/run0.npz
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
Run `tests/globals/run.sh` on a GPU to verify that Mneme loads `g_count` and `g_coeffs` and skips only `g_unused`.

## Contents

| Path | What it is |
|---|---|
| `env.sh` | The modules, the paths, the settings for Proteus, and the QS arguments (`QSARGS`). |
| `setup.sh` | Clones the sources, creates the venv, and runs the build scripts. |
| `build-mneme.sh`, `build-qs.sh` | The scripts for the individual builds. |
| `run-all.sh` | Records, replays and compares. |
| `scalar-flux.patch` | Names scalar-flux arrays in Quicksilver. |
| `scripts/qs_replay.py` | Runs the Mneme replay stage and saves the named tallies. |
| `scripts/plot-flux-error.py` | Plots relative L2 error by launch. |
| `scripts/qs_compare.py` | Computes relative L2 error and supports offline comparison. |

The scripts generate these items: `src/`, `venv/`, `build/`, `install/`, `qs/`, `run-rec/`, `replay/`, `compare.txt`, and the logs.
