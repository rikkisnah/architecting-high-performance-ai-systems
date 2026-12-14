# #ai-assisted with Claude (Anthropic) with human supervision
"""The same function through JAX/XLA: StableHLO (what JAX hands over) vs optimized HLO (fused).

Run (JAX, not torch):  python xla_demo.py
"""
import re

import jax
import jax.numpy as jnp


def bias_relu_double_jax(x, w, b):
    return jnp.maximum(x @ w + b, 0) * 2  # relu(x @ w + b) * 2


def example_inputs():
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    return (jax.random.normal(k1, (64, 128), jnp.float16),
            jax.random.normal(k2, (128, 256), jnp.float16),
            jax.random.normal(k3, (256,), jnp.float16))


def main():
    print("jax", jax.__version__, "| backend:", jax.default_backend(), "| devices:", jax.devices())
    lowered = jax.jit(bias_relu_double_jax).lower(*example_inputs())
    print("=== StableHLO (before XLA optimization) ===")
    print(lowered.as_text())
    print("=== optimized HLO (after XLA fusion) ===")
    optimized = lowered.compile().as_text()
    lines = optimized.splitlines()
    first = next(i for i, l in enumerate(lines) if l.startswith("%fused_computation.1"))
    print(re.sub(r", metadata=\{[^}]*\}|, backend_config=.*", "", "\n".join(lines[first:])))


if __name__ == "__main__":
    main()
