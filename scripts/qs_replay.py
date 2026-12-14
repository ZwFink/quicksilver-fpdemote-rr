"""Replay one recorded Mneme kernel instance under a chosen LLVM pipeline and keep
the raw post-launch device memory, instead of relying on Mneme's exact verify.

Uses only Mneme's public Python pieces plus existing native exports:
  * BaseExecutor: loads the recording, registers pass plugins, maps the prologue
    at its recorded device addresses (open()), and links the recorded IR.
  * jit.optimize / jit.codegen_object: the same JIT steps BaseExecutor._build runs.
  * DeviceModule / DeviceFunction.profile(repeats=1): restores the prologue and
    launches once.
  * hipMemcpy (ctypes on libamdhip64): reads every recorded blob back to the host,
    since Mneme's Python API has no way to read device memory after a launch.
  * hipModuleGetGlobal: finds each recorded device global in the loaded module
    (DeviceModule wraps the raw hipModule_t) to read it back. Like Mneme's replay,
    a global the module does not have is skipped with a warning.

Each repeat writes <out>/run<i>.npz with the post-launch image (same layout as the
recorded snapshots, see mneme_snapshot.save_image). The optimized IR goes to
<out>/kernel.opt.ll.

Example:
  python qs_replay.py --record-db run-rec/db/X.json --out replay \
      --pass-plugin libDemoteFP.so --pipeline 'demote-fp,default<O3>'
  python qs_replay.py --record-db run-rec/db/X.json --out replay-fp64 \
      --pipeline 'default<O3>' --repeats 3
"""

import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mneme_snapshot import MemoryImage, Blob, Global, read_snapshot, save_image  # noqa: E402

from mneme.device import DeviceModule  # noqa: E402
from mneme.proteus import jit  # noqa: E402
from mneme.replay_executor import BaseExecutor  # noqa: E402

HIP_MEMCPY_DEVICE_TO_HOST = 2


def _hip():
    # Use the HIP runtime that Mneme's native library already loaded, whatever its
    # soname (libamdhip64.so.6, .so.7, ...), so both talk to the same runtime.
    with open("/proc/self/maps") as maps:
        loaded = [line.split()[-1] for line in maps if "/libamdhip64.so" in line]
    hip = ctypes.CDLL(loaded[0] if loaded else "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    hip.hipMemcpy.restype = ctypes.c_int
    hip.hipDeviceSynchronize.restype = ctypes.c_int
    hip.hipModuleGetGlobal.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                       ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleGetGlobal.restype = ctypes.c_int
    return hip


def read_device_image(hip, layout: MemoryImage, module: DeviceModule) -> MemoryImage:
    """Copy every blob and device global of the recorded layout off the device."""
    err = hip.hipDeviceSynchronize()
    if err:
        raise RuntimeError(f"hipDeviceSynchronize failed: {err}")
    out = MemoryImage(args=list(layout.args))
    for addr, blob in layout.blobs.items():
        host = np.empty(len(blob.data), dtype=np.uint8)
        err = hip.hipMemcpy(host.ctypes.data, addr, len(host), HIP_MEMCPY_DEVICE_TO_HOST)
        if err:
            raise RuntimeError(f"hipMemcpy D2H of blob {addr:#x} ({len(host)} B) failed: {err}")
        out.blobs[addr] = Blob(addr, blob.actual_size, host, blob.annotations)
    for name, g in layout.globals.items():
        addr, size = ctypes.c_void_p(), ctypes.c_size_t()
        # The DeviceModule passes its hipModule_t handle (ObjectRef._as_parameter_).
        err = hip.hipModuleGetGlobal(ctypes.byref(addr), ctypes.byref(size), module, name.encode())
        if err:
            print(f"[qs_replay] warning: skipping global {name}, not found in the replay module "
                  f"(hipModuleGetGlobal error {err})", file=sys.stderr, flush=True)
            continue
        if size.value != len(g.data):
            raise RuntimeError(f"global {name}: recorded size {len(g.data)}, module size {size.value}")
        host = np.empty(size.value, dtype=np.uint8)
        err = hip.hipMemcpy(host.ctypes.data, addr.value, len(host), HIP_MEMCPY_DEVICE_TO_HOST)
        if err:
            raise RuntimeError(f"hipMemcpy D2H of global {name} ({len(host)} B) failed: {err}")
        out.globals[name] = Global(name, addr.value, host)
    return out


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
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hip = _hip()

    ex = BaseExecutor(record_db=a.record_db, record_id=a.record_id, iterations=1, warmup=0,
                      device_id=a.device, pass_plugins=a.pass_plugin)
    kd = ex.kernel_descr
    layout = read_snapshot(kd.prologue.fn)

    root_ir = ex.link_ir()
    # Raises jit.InvalidPassPipelineError (e.g. a misspelled plugin pass) before any
    # device state is mapped.
    jit.check_pass_pipeline(root_ir, ex.device_arch, a.pipeline, a.codegen_opt)
    with ex:
        mod = root_ir.clone()
        if a.purge_autoinit:
            jit.optimize(mod, ex.device_arch, "purge-autoinit", a.codegen_opt)
        jit.optimize(mod, ex.device_arch, a.pipeline, a.codegen_opt)
        (out / "kernel.opt.ll").write_text(str(mod))
        mem_buffer = jit.codegen_object(mod, ex.device_arch, a.codegen_opt)

        with DeviceModule.from_MemBuffer(mem_buffer) as dm:
            fn = dm.get_function(kd.kernel_name)
            for i in range(a.repeats):
                fn.profile(kd.grid_dim, kd.block_dim, ex.prologue._state, ex.epilogue._state, kd.shared_mem, 1)
                save_image(str(out / f"run{i}.npz"), read_device_image(hip, layout, dm))
                print(f"[qs_replay] run {i}: image saved to {out / f'run{i}.npz'}", flush=True)


if __name__ == "__main__":
    main()
