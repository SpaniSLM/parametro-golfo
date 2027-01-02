"""Aligned, fixed-budget MLP widths (Bayat et al., §2.3)."""
import math

SCHEDULES = ("uniform", "linear", "cosine", "sigmoid")


def validate_widths(widths, num_layers, mean_width, align=16, start=None, end=None, *, reverse=False):
    if type(align) is not int or align < 1:
        raise ValueError("Expected a positive integer alignment")
    if len(widths) != num_layers or not widths:
        raise ValueError("Expected one width per layer")
    if any(type(w) is not int or w <= 0 or w % align for w in widths):
        raise ValueError("Widths must be positive aligned integers")
    if sum(widths) != num_layers * mean_width:
        raise ValueError("Incorrect total MLP budget")
    if reverse:
        if any(a > b for a, b in zip(widths, widths[1:])):
            raise ValueError("Reverse widths must be non-decreasing")
    elif any(a < b for a, b in zip(widths, widths[1:])):
        raise ValueError("Widths must be non-increasing")
    if (start is not None and widths[0] != start) or (end is not None and widths[-1] != end):
        raise ValueError("Taper endpoints changed")


def compute_tapered_widths(num_layers, mean_width, schedule="cosine", start_mult=1.5,
                           end_mult=0.5, align=16, sigmoid_k=10.0, *, reverse=False):
    if any(type(x) is not int or x <= 0 for x in (num_layers, mean_width, align)):
        raise ValueError("Expected positive integer layer count, width and alignment")
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule: {schedule}")
    if schedule == "uniform":
        widths = [mean_width] * num_layers
        validate_widths(widths, num_layers, mean_width, align)
        return widths
    if reverse:
        if not math.isfinite(end_mult):
            raise ValueError("Invalid end multiplier")
        # Mirror the repaired forward schedule, including its rounding tie breaks.
        return compute_tapered_widths(num_layers, mean_width, schedule, max(start_mult, end_mult),
                                      min(start_mult, end_mult), align, sigmoid_k)[::-1]
    if num_layers < 2 or not (math.isfinite(start_mult) and start_mult >= end_mult > 0):
        raise ValueError("A taper needs at least two layers and valid decreasing multipliers")
    if not math.isfinite(sigmoid_k) or sigmoid_k <= 0:
        raise ValueError("sigmoid_k must be finite and positive")

    # Work in units of align. Pinned endpoints and the exact sum can be incompatible.
    high, low = mean_width * start_mult / align, mean_width * end_mult / align
    first, last = round(high), round(low)
    target, remainder = divmod(num_layers * mean_width, align)
    if (last < 1 or remainder or not
            first + (num_layers - 1) * last <= target <= last + (num_layers - 1) * first):
        raise ValueError("Infeasible aligned endpoints for this budget")

    def fraction(t):
        if schedule == "linear":
            return 1 - t
        if schedule == "cosine":
            return 0.5 * (1 + math.cos(math.pi * t))
        return 1 / (1 + math.exp(min(700, sigmoid_k * (t - 0.5))))

    raw = [low + (high - low) * fraction(i / (num_layers - 1)) for i in range(num_layers)]
    units = list(map(round, raw))
    units[0], units[-1] = first, last
    delta = target - sum(units)
    direction = 1 if delta > 0 else -1
    for _ in range(abs(delta)):
        # Take the legal step with the smallest increase in squared rounding error.
        legal = (i for i in range(1, num_layers - 1)
                 if units[i - 1] >= units[i] + direction >= units[i + 1])
        idx = min(legal, key=lambda i: direction * (units[i] - raw[i]))
        units[idx] += direction
    widths = [u * align for u in units]
    validate_widths(widths, num_layers, mean_width, align, first * align, last * align)
    return widths


def compute_tapered_counts(num_layers, mean_count, schedule="cosine", start_mult=1.5,
                           end_mult=0.5, min_count=2, sigmoid_k=10.0, *, reverse=False):
    counts = compute_tapered_widths(num_layers, mean_count, schedule, start_mult, end_mult,
                                    1, sigmoid_k, reverse=reverse)
    if type(min_count) is not int or min_count < 1 or min(counts) < min_count:
        raise ValueError("Every layer must have at least min_count experts")
    return counts
