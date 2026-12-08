"""Dr. GRPO reduction of token losses using a fixed completion budget."""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(token_losses, mask, max_completion_length):
    """Divide the sum of unmasked losses by batch size times generation limit."""
    if type(max_completion_length) is not int or max_completion_length <= 0:
        raise ValueError("Expected a positive integer completion budget")
    # DAPO's token mean performs the lab's mask, shape and finiteness checks.
    token_mean = aggregate_loss(token_losses, mask, "dapo")
    if any(len(row) > max_completion_length for row in token_losses):
        raise ValueError("Sequence exceeds the configured completion budget")
    capacity = len(token_losses) * max_completion_length
    kept = sum(map(sum, mask))
    return token_mean * (kept / capacity) if capacity else 0.0
