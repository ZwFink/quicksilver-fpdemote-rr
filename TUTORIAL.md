# From a GPU kernel launch to a scalar-flux error

How much does changing arithmetic precision affect the tally that a transport kernel updates?
We'll record an FP64 Quicksilver run once, replay its tracking kernel with selected operations demoted to FP32, and reproduce one point on the error curve directly from the saved data.

The key is to keep **three arrays** straight for each launch.

| Array | Where to read it | What it tells you |
| --- | --- | --- |
| FP64 input | `record.prologue.arrays` | What the application supplied before the launch |
| FP64 reference | `record.epilogue.arrays` | What the application produced after that same launch |
| Replay output | `result.memory`, saved to `run0.npz` | What the modified kernel produced |

We compare the last two. Comparing output with input would measure how much work the kernel did.

## 1. Give the physical quantity a name

Start at the allocation site. Quicksilver passes a `MonteCarlo*` to `CycleTrackingKernel`.
Following that pointer through the object graph in Python would require knowing the application's internal layout.
Instead, we name the numeric storage while the C++ code still knows its dimensions.

In `Tallies.cc`, immediately after `_scalarFluxDomain.Close()`, [scalar-flux.patch](scalar-flux.patch) adds this loop.
Include `<mneme/MnemeAnnotation.hpp>` and `<string>` at the top of the file.

```cpp
for (int d = 0; d < _scalarFluxDomain.size(); ++d) {
    auto& tasks = _scalarFluxDomain[d]._task;
    for (int t = 0; t < tasks.size(); ++t) {
        auto& cells = tasks[t]._cell;
        if (cells.size() == 0 || cells[0].size() == 0)
            continue;
        mneme::name(
            mneme::MDSpan(cells[0]._group, cells.size(), cells[0].size()),
            "scalar_flux." + std::to_string(d) + "." + std::to_string(t));
    }
}
```

Each task packs all cells into one contiguous allocation of doubles.
The pointer addresses the first group's value in the first cell.
The extents count **elements**, with energy group varying fastest.
Python can now read `arrays["scalar_flux.0.0"][cell, group]` for domain 0, task 0.

**For your application**, check how two consecutive cells are actually stored.
If each cell owns a separate allocation, a single span starting at cell zero would read past its allocation.
Name each contiguous block separately, account for padding, and register replacement storage if the application reallocates.
Choose names that identify the same physical data across launches.

## 2. Build, record and replay a small case

Start in a fresh checkout of the [demo repository](https://github.com/ZwFink/quicksilver-fpdemote-rr/tree/c8933d427faf5a1d15d026b543eb8e189bb0b8c5) on Tuolumne with an MI300A GPU.
Run the steps below in order in the same Bash session.

### Build the annotated application

```bash
./setup.sh
```

Look for the executable `qs/qs`.
[build-qs.sh](build-qs.sh) applies the annotation to a copy of `Tallies.cc`.
It also compiles HIP code with relocatable device code (`-fgpu-rdc`) and the Proteus passes, then links with the offload pass and the Proteus and Mneme runtimes.
When porting, bring both the compile and link settings into your build.
The [README](README.md) lists dependencies, including the Mneme branch that supports writable replay inputs.

### Load the tools

From the repository root, load Mneme, Python and the Quicksilver input settings into your shell.

```bash
source env.sh
```

Check which arguments Quicksilver will receive.

```bash
echo "$QSARGS"
```

Look for `-n 20000` (20,000 particles) and `-N 1` (one cycle).
If the output is empty, return to the repository root and run `source env.sh` in the shell you will use for recording.
One cycle can launch the tracking kernel many times.

### Choose which kernel to record

Create a directory for this recording and enter it.

```bash
mkdir run-rec
cd run-rec
```

Using a text editor, save the following YAML as `tracking.yaml` in this directory.
Keep the indentation as shown.

```yaml
recording:
  defaults:
    max_records: 0
  kernel_overrides:
    - match:
        demangled_regex: CycleTrackingKernel
      max_records: 18446744073709551615
      max_records_per_instance: 18446744073709551615
```

The default excludes other kernels. Both limits use the largest unsigned 64-bit value so repeated configurations are captured too.
For a full application, start with a small input. Our 19-launch example used about 182 MiB for recording alone.
A capped recording is useful for inspecting a single launch, but the accumulated replay below requires a complete sequence.

### Record the application

Run this command from `run-rec/`, alongside `tracking.yaml`.
Read the first three lines as instructions to Mneme. The last line is the ordinary Quicksilver command.

```bash
mneme record \
    -rdb db \
    --filter-config tracking.yaml \
    -- ../qs/qs $QSARGS
```

- `-rdb db` puts the recording in a directory called `db`.
- `--filter-config` selects the kernel using the file above.
- `--` marks the start of the application command. `QSARGS` holds the particle count, mesh size and cycle count from [env.sh](env.sh).

### Find the kernel you recorded

When Quicksilver finishes, return to the repository root and list the kernel indexes.
Stay here for the rest of the tutorial.

```bash
cd ..
ls run-rec/db/*.json
```

Our run produced one file, `run-rec/db/16241703395624165866.json`.
Open yours and check that `DemangledName` contains `CycleTrackingKernel`.
If your run produced several indexes, choose the one for the kernel you want to study.

### Replay the kernel

Use your JSON filename in place of ours.
The replay script reads the recorded inputs and rebuilds the kernel with a different arithmetic precision.

```bash
python scripts/qs_replay.py \
    --record-db run-rec/db/16241703395624165866.json \
    --out replay \
    --pass-plugin "$DEMOTE_PLUGIN" \
    --pipeline 'demote-fp,default<O3>' \
    > compare.txt
```

The first two options specify where to read the recording and save the replay arrays.
The next two load the DemoteFP plugin and apply its transformation before the usual O3 optimizations.
The last line saves the printed table.

Check the header and first result.

```bash
head -n 2 compare.txt
```

In our run, the first row reported launch 1, repeat 0, and a relative error of about `1.59e-6`.
The corresponding arrays are in `replay/launch1/run0.npz`.

### Plot the table

```bash
python scripts/plot-flux-error.py
```

This reads `compare.txt` and writes the plot as both PNG and PDF under `replay/`.
Open `replay/trajectory.png`. Each point represents one kernel launch.
We’ll reconstruct the first point by hand in section 4.

## 3. Read the recording directory

The JSON file is an index. Keep it alongside the files it references.
Here is the layout with shortened identifiers.

```text
run-rec/db/
    <kernel>.json                              kernel metadata and instances
    RecordedIR_<kernel>.bc                     LLVM bitcode for rebuilding the kernel
    DeviceState.prologue.<kernel>.<id>.mneme   recorded input state
    DeviceState.epilogue.<kernel>.<id>.mneme   recorded output state
replay/
    launch1/run0.npz                           named arrays from replay, repeat 0
    launch2/run0.npz
    trajectory.png
compare.txt                                    one row per launch and repeat
```

The JSON's `Modules` lists bitcode files. Each entry in `instances` gives the launch dimensions, shared memory, `Prologue` and `Epilogue` paths, and a one-based `LaunchIndex`.
Use the entry's **string key** to retrieve a record. Here are three entries from our recording.

| LaunchIndex | Record ID | DynamicHash |
| --- | --- | --- |
| 1 | `15997134675206546028` | `15997134675206546028` |
| 2 | `15997134675206546028-1` | `15997134675206546028` |
| 11 | `15997134675206546028-10` | `15997134675206546028` |

Sorting IDs as text would put suffix `-10` before `-2`. Grouping by hash would collapse distinct launches.
[ordered_launches](scripts/qs_replay.py) maps each launch index to its ID, checks for duplicates and gaps, and returns the IDs in order from 1 through `TotalLaunches`.
A missing launch would also mean a missing tally update.

## 4. Reproduce one point on the curve

Start `python` in the repository root after sourcing `env.sh`.
Run the short examples in order in the same Python session.
Everything in this section reads saved files, so you can explore a recording without running a GPU kernel.

### Which launch came first?

Open the JSON index you found in section 2. Substitute your filename.

```python
from mneme.recorded_execution import RecordedExecution

records = RecordedExecution.from_json("run-rec/db/16241703395624165866.json")
print(records.total_launches)
```

Our run printed `19`. Let's build a lookup table from launch number to record ID.

```python
by_launch = {}
for record_id, record in records.items():
    by_launch[record.launch_index] = record_id

print(by_launch[1])
```

We got `15997134675206546028`.
To visit every launch in order, we would read `by_launch[1]`, `by_launch[2]` and so on.
The demo's `ordered_launches` also checks that every index occurs exactly once before replay begins.

### What did the kernel change?

Select the first record and ask Mneme for the name we assigned in C++.

```python
first = records[by_launch[1]]
name = "scalar_flux.0.0"

before = first.prologue[name]
after = first.epilogue[name]
print(after.shape, after.dtype)
print(before.sum(), after.sum())
```

Our output was

```text
(42, 230) float64
0.0 501.04064213710456
```

That's 42 cells, each with 230 energy groups.
The tally started empty and the kernel added about 501 units of flux across this task.
Mneme reads the binary snapshots for us, using the matching prologue to interpret the epilogue.

### What did replay produce?

Open the saved output for the same launch and read the same name.

```python
import numpy as np

with np.load("replay/launch1/run0.npz") as replay:
    actual = replay[name]

print(actual.shape, actual.dtype)
print(actual.sum())
```

We got the same shape and type, with a sum of `501.04056080803275`.
DemoteFP changes the arithmetic while keeping double-precision storage.
The sums are close, but positive and negative differences can cancel.
Let's compare corresponding entries instead.

```python
difference = actual - after
print(np.linalg.norm(difference) / np.linalg.norm(after))
```

We got `1.17e-6` for **one task**. The plot covers **all tasks**.

### How do we get the plotted value?

Our four domains contained 42, 141, 177 and 152 cells.
Together they account for all 512 cells in the mesh.
We want each cell-group entry to have equal weight, so we add up squared differences across all four arrays before taking a square root.

First open the FP64 reference once and collect the named tallies.

```python
reference = {}
with first.epilogue.arrays as arrays:
    for key in arrays:
        if key.startswith("scalar_flux."):
            reference[key] = arrays[key]

print(list(reference))
```

Now match each reference array with its replay output by name.

```python
squared_error = 0.0
squared_norm = 0.0

with np.load("replay/launch1/run0.npz") as replay:
    for key, expected in reference.items():
        difference = replay[key] - expected
        squared_error += np.sum(difference ** 2)
        squared_norm += np.sum(expected ** 2)
```

Divide by the squared FP64 norm and take the square root.

```python
print(np.sqrt(squared_error / squared_norm))
```

We got `1.5943387467793968e-06`.
Compare your value with the first data row in your own `compare.txt`.
GPU atomic additions can occur in different orders across runs.

[qs_compare.py](scripts/qs_compare.py) packages this calculation in `relative_l2`.
It checks names and shapes and rejects a zero reference norm because relative error would be undefined.
The reference norm changes with each launch, so relative error can fall even when absolute error grows.

## 5. How the custom replay stage works

So far we've read outputs from disk. How did the demo produce `run0.npz` in the first place?

In [qs_replay.py](scripts/qs_replay.py), we wrote a Mneme `ReplayStage` called `FluxStage`.
It answers a question specific to this experiment. How far did the named scalar-flux arrays move from their FP64 reference?
Mneme's built-in `VerificationStage` handles exact verification when we pass `--verify`.

The snippets below show the relevant parts of the implementation. They run inside the driver.

### Define the stage

The stage inherits from Mneme's `ReplayStage`. Its fields hold the settings for one launch.

```python
@dataclass(frozen=True)
class FluxStage(ReplayStage):
    kind: ClassVar[str] = FluxResult.kind
    out: str
    repeats: int
    purge_autoinit: bool
    previous: str | None = None

    def execute(self, experiment: ReplayExperiment) -> FluxResult:
        ...  # The steps below form the body of this method.
```

The driver supplies the output directory, repeat count, build option and optional path to the preceding launch.
Mneme supplies the `experiment` object, which gives the stage access to the recording, compiler and GPU kernel.

### The driver selects one recording

`main()` walks through the ordered IDs. For each ID, `replay()` creates a stage and places it in the executor's list of work.

```python
stage = FluxStage(str(out), a.repeats, a.purge_autoinit, previous)
ex = BaseExecutor(
    record_db=a.record_db,
    record_id=record_id,
    stage_chain=StageChain((stage,)),
    device_id=a.device,
    pass_plugins=a.pass_plugin,
)
```

For launch 2, `out` is `replay/launch2` and `previous` points to `replay/launch1`.
For the first launch, `previous` is `None`.

The driver copies the recorded grid, block and shared memory settings into an `ExperimentConfiguration`.
It links the recorded LLVM bitcode and checks the requested pass pipeline.
Calling `ex.execute(config, root_ir)` then invokes the stage's `execute` method.

### The stage reads the reference and builds the kernel

```python
with experiment.recording.epilogue.arrays as arrays:
    recorded = scalar_flux(arrays)

variant = BuildVariant(purge_autoinit=self.purge_autoinit)
artifact = experiment.build(variant)
```

`scalar_flux` collects the arrays named in section 1.
The build uses the pass pipeline selected by the driver.
We can reuse the same reference and compiled kernel for every repeat of this launch.

### The stage decides what to carry forward

Inside `with experiment.load(artifact) as kernel`, the recorded inputs are available through `kernel.inputs`.
Before changing them, the stage checks whether every recorded tally is zero.

```python
inputs = scalar_flux(kernel.inputs)
starts_cycle = not any(np.any(array) for array in inputs.values())
```

Quicksilver clears all flux tallies in `Tallies::CycleFinalize`.
In a two-cycle run we saw launches 1–19 in cycle 0 and 20–37 in cycle 1.
Launch 19 used launch 18's replayed flux. Launch 20 started with the recorded zero tally.
The plot draws separate lines across that reset.

### The stage launches the kernel and saves the result

For each repeat `i`, the stage runs the following steps inside the loaded kernel's context.

```python
if self.previous is not None and not starts_cycle:
    with np.load(Path(self.previous) / f"run{i}.npz") as prior:
        carry_flux(kernel.inputs, prior)

result = kernel.launch(1)
replay = scalar_flux(result.memory)
errors.append(relative_l2(recorded, replay))
np.savez(Path(self.out) / f"run{i}.npz", **replay)
```

`carry_flux` checks the names and assigns `kernel.inputs[name] = prior[name]`.
Reading an input returns a copy, so assigning it back is essential.
Repeat 0 always reads the previous launch's `run0.npz`, and repeat 1 reads `run1.npz`.
Each repeat has its own history.

After launch, `result.memory` exposes live output.
Copy the named arrays before the next launch overwrites them.
The stage computes the same error we calculated in section 4 and saves the arrays for the next launch.

### The driver receives the errors

We registered a result type for Mneme to store under the key `scalar_flux`.

```python
@register_stage_result
@dataclass
class FluxResult(StageResult):
    kind: ClassVar[str] = "scalar_flux"
    errors: list[float]
    starts_cycle: bool
```

`FluxStage.execute` returns `FluxResult(errors, starts_cycle)`.
The driver retrieves it through `outcome.result.stages[stage.kind].result`.
It uses `starts_cycle` to number cycles and writes one row per error to `compare.txt`.

**For your application**, keep the executor setup and start by changing the field selector and error calculation.
Then decide whether any output should become the next launch's input.
Quicksilver replay restores particles and all other non-flux inputs from FP64 at every launch.
The curve measures tally error given those recorded particles.
A full FP32 run could also change which particles survive and how many launches occur.

## 6. Port the experiment in stages

### Validate one launch

Pick one kernel, one rank and one physical field. Check the name, dtype, dimensions and a sum against an application diagnostic taken at the same point, before any host reduction or normalization.

### Measure variation at the original precision

Return to the shell with `exit()`. Use your JSON filename in both examples below.
Run the unmodified FP64 kernel twice to see how much the result varies between repeats.

```bash
python scripts/qs_replay.py \
    --record-db run-rec/db/16241703395624165866.json \
    --out build/control \
    --pipeline 'default<O3>' \
    --repeats 2 \
    > build/control.tsv
```

Compare repeat 0 and repeat 1 for the same launch in `build/control.tsv`.

### Isolate the effect of one launch

Add `--independent` to the demoted replay to restore all recorded inputs each time.

```bash
python scripts/qs_replay.py \
    --record-db run-rec/db/16241703395624165866.json \
    --out build/independent \
    --pass-plugin "$DEMOTE_PLUGIN" \
    --pipeline 'demote-fp,default<O3>' \
    --independent \
    > build/independent.tsv
```

Compare the same launch in `build/independent.tsv` and `compare.txt`.
If a spike persists in independent replay, that launch can produce the spike from recorded inputs alone.
If it appears only with carry enabled, inspect the preceding tally and the boundary between launches.

### Decide whether to carry state

Compare each recorded epilogue with the next prologue.
Look for intervening kernels, MPI exchanges, reductions, mesh changes and resets.
Carry only fields whose correspondence you have verified.
If a legitimate mid-cycle tally can be zero, use explicit cycle information in place of Quicksilver's zero test.

### Scale up

For multiple ranks, keep recordings separate and establish how rank-local launches align before combining results.
This demo only exercises single-process HIP.
