# #ai-assisted with Claude (Anthropic) with human supervision
"""Capture a tiny CUDA graph, dump it as DOT, and print its edges.

Run: python cuda_graph_dump.py   (needs the cuda.bindings package)
"""
import re
from pathlib import Path

import torch

DOT_PATH = Path(__file__).parent / "outputs" / "cuda_graph.dot"


def capture_tiny_graph():
    x = torch.randn(256, 256, device="cuda")
    w = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):  # warm-up
        torch.relu(x @ w + b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)  # keep template alive for the dump
    with torch.cuda.graph(graph):
        torch.relu(x @ w + b)
    return graph


def parse_dot(text):
    labels = dict(re.findall(r'"(\w+)"\[.*?label="\d+\n(.*?)\n"', text, re.S))
    edges = re.findall(r'"?(\w+)"? -> "?(\w+)"?', text)
    return labels, edges


def main():
    torch.manual_seed(0)
    graph = capture_tiny_graph()
    graph.debug_dump(str(DOT_PATH), verbose=False)
    labels, edges = parse_dot(DOT_PATH.read_text())
    print(f"nodes: {len(labels)}  edges: {len(edges)}")
    for src, dst in edges:
        print(f"{labels[src][:44]} -> {labels[dst][:44]}")


if __name__ == "__main__":
    main()
