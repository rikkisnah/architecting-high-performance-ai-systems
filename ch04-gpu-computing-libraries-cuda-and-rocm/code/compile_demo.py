# #ai-assisted with Claude (Anthropic) with human supervision
"""The running torch.compile example: FX graph, Dynamo guards, Inductor Triton code.

Run:  python compile_demo.py            (all three stages)
Equivalent by hand:
      python compile_demo.py --run inductor     # just compile and run
      TORCH_LOGS=guards python compile_demo.py --run inductor
      TORCH_LOGS=output_code python compile_demo.py --run inductor
"""
import os
import re
import subprocess
import sys

import torch


def bias_relu_double(x, w, b):
    return torch.relu(x @ w + b) * 2


def printing_backend(gm, example_inputs):
    """A Dynamo backend: show the captured FX graph, then run it unchanged."""
    print("=== FX graph captured by TorchDynamo ===")
    print(gm.graph)
    return gm.forward


def run_with_backend(backend):
    x = torch.randn(64, 128, device="cuda", dtype=torch.float16)
    w = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    b = torch.randn(256, device="cuda", dtype=torch.float16)
    out = torch.compile(bias_relu_double, backend=backend)(x, w, b)
    torch.testing.assert_close(out, bias_relu_double(x, w, b), rtol=1e-2, atol=1e-2)


def log_lines_from_subprocess(log_option):
    """Re-run this file with TORCH_LOGS=<log_option>; return log lines, prefix stripped."""
    # One compile thread avoids Inductor's worker pool, which dies in some sandboxes.
    env = dict(os.environ, TORCH_LOGS=log_option, TORCHINDUCTOR_COMPILE_THREADS="1")
    proc = subprocess.run([sys.executable, __file__, "--run", "inductor"],
                          env=env, capture_output=True, text=True)
    print(f"=== TORCH_LOGS={log_option} ===")
    return [re.sub(r"^.*?\[__\w+\] ", "", l) for l in proc.stderr.splitlines()]


def lines_between(lines, start_marker, end_marker):
    start = next(i for i, l in enumerate(lines) if start_marker in l)
    end = next(i for i, l in enumerate(lines) if end_marker in l and i > start)
    return lines[start:end]


def main():
    if "--run" in sys.argv:
        run_with_backend("inductor" if "inductor" in sys.argv else printing_backend)
        return
    run_with_backend(printing_backend)
    guards = log_lines_from_subprocess("guards")
    print("\n".join(re.sub(r"  # .*", "", l) for l in guards if "TENSOR_MATCH" in l))
    code = log_lines_from_subprocess("output_code")
    print("\n".join(lines_between(code, "@triton.jit", "''', device_str")))


if __name__ == "__main__":
    main()
