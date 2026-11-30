"""Max abs / rel error of every generated kernel vs torch. Builds all modules in parallel, then runs serially."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from torch_mlu.utils.cpp_extension import load

sys.path.insert(0, "/mlu-env/opbench")
import opbench  # noqa: E402

OPS = opbench.ops()
FLAGS = dict(extra_cflags=["-O3"], extra_bang_cflags=["-O3", "--bang-mlu-arch=mtp_372"], with_bang=True, verbose=False)


def build(op):
    src = opbench.KERNELS / op["name"] / "submission" / "solution" / "kernel.mlu"
    return load(name=f"opb_{op['name']}", sources=[str(src)], **FLAGS)


with ThreadPoolExecutor(max_workers=16) as pool:
    mods = dict(zip((o["name"] for o in OPS), pool.map(build, OPS)))
print("built", len(mods), flush=True)

out = {}
for op in OPS:
    try:
        defn, bindings = opbench.definition(op)
        torch.manual_seed(0)
        inputs = [torch.randn([bindings[a] for a in s["shape"]], dtype=getattr(torch, s["dtype"])).to("mlu")
                  for s in defn["inputs"].values()]
        spec = defn["outputs"]["output"]
        out_t = torch.empty([bindings[a] for a in spec["shape"]], dtype=getattr(torch, spec["dtype"]), device="mlu")
        ns = {"torch": torch}
        exec(op["ref"], ns)
        expected = ns["run"](*inputs).float()
        mods[op["name"]].kernel(*inputs, out_t)
        torch.mlu.synchronize()
        diff = (out_t.float() - expected).abs()
        rel = diff / expected.abs().clamp_min(1e-3)
        out[op["name"]] = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                           "max_rel": rel.max().item(), "bad": int((diff > 1e-2 + 1e-2 * expected.abs()).sum().item())}
    except Exception as error:  # noqa: BLE001
        out[op["name"]] = {"error": f"{type(error).__name__}: {error}"[:300]}
    print(op["name"], out[op["name"]], flush=True)
Path("/mlu-env/opbench/errors.json").write_text(json.dumps(out, indent=1))
print("ERRSCAN_DONE", len(out), "errors:", sum(1 for v in out.values() if "error" in v))
