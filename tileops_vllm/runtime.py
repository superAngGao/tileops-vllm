"""Worker-local switches for the offline eager benchmark."""

from collections import Counter

active = {"gemm"}
checking = False
# Packed FP32 prefill still diverges on one of the eight greedy prompts.
# Only the offline comparison harness opts into this experiment.
benchmark_prefill = False
calls = Counter()
samples = {}


def configure(mode, check):
    global active, checking
    previous = {"calls": dict(calls), "samples": dict(samples)}
    active = set(mode.split("+"))
    checking = check
    calls.clear()
    samples.clear()
    return previous


def compare(key, actual, reference):
    if not checking:
        return
    calls[key] += 1
    if key not in samples:
        import torch

        ref = reference()
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        a, b = actual.float(), ref.float()
        error = (a - b).abs()
        if not torch.isfinite(error).all().item():
            raise ValueError(f"{key} nonfinite output")
        samples[key] = {
            "shape": list(a.shape),
            "max_abs": error.max().item(),
            "relative_l2": (
                torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-8)
            ).item(),
        }


probing = False
captured = Counter()


def mark(group, n):
    import torch

    if torch.cuda.is_current_stream_capturing():
        captured[f"{group}/{n}"] += 1
