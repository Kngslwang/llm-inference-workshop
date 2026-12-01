"""Request metrics from monotonic generation timestamps."""

from math import ceil


def percentile(samples, fraction):
    """Nearest-rank percentile. An empty sample has no percentile."""
    values = sorted(samples)
    return values[max(0, ceil(len(values) * fraction) - 1)] if values else None


def generation_metrics(elapsed_ms, token_offsets_ms, input_tokens):
    output_tokens = len(token_offsets_ms)
    itl = [second - first for first, second in zip(token_offsets_ms, token_offsets_ms[1:])]
    ttft = token_offsets_ms[0] if output_tokens else None
    return {
        "throughput": output_tokens * 1000 / max(elapsed_ms, 1e-6),
        "total_throughput": (input_tokens + output_tokens) * 1000 / max(elapsed_ms, 1e-6),
        "latency_ms": elapsed_ms,
        "ttft_ms": ttft,
        "ttst_ms": token_offsets_ms[1] if output_tokens > 1 else None,
        "tpot_ms": (token_offsets_ms[-1] - ttft) / len(itl) if itl else None,
        "itl_ms": itl,
        "itl_p99_ms": percentile(itl, 0.99),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
