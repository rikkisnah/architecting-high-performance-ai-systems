# #ai-assisted with Claude (Anthropic) with human supervision
"""Graph breaks: a data-dependent Python branch splits the graph; torch.where fixes it.

Run:  python graph_break_demo.py
See the break live:  TORCH_LOGS=graph_breaks python graph_break_demo.py
"""
import os

# One compile thread: Inductor's worker pool fails in some sandboxes.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch  # noqa: E402
import torch._dynamo  # noqa: E402


def broken(x):
    if x.sum() > 0:  # Python needs a concrete bool -> Dynamo must stop tracing
        return torch.relu(x) * 2
    return torch.sigmoid(x)


def fixed(x):
    return torch.where(x.sum() > 0, torch.relu(x) * 2, torch.sigmoid(x))


def report_breaks(name, fn, x):
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(fn)(x)
    print(f"--- {name} ---")
    print(f"graphs: {explanation.graph_count}, graph breaks: {explanation.graph_break_count}")
    for reason in explanation.break_reasons:
        print("reason:", str(reason.reason).splitlines()[0])
        print("   at :", reason.user_stack[-1].line.strip())


def main():
    x = torch.randn(1024, device="cuda")
    report_breaks("data-dependent if", broken, x)
    report_breaks("torch.where", fixed, x)
    torch.testing.assert_close(torch.compile(fixed)(x), broken(x))
    print("fixed version matches eager")


if __name__ == "__main__":
    main()
