"""Compute-budget equations from jyhuang's ladder at 9892ab2e.

C is training FLOPs; M is FLOPs per token (3 x forward, excluding vocabulary projections, routers, pointwise work,
optimizer, communication and recompute).
"""

import math


FLOPS_PER_TOKEN = {
    "d8": 302579712,
    "d12": 882855936,
    "d16": 1928724480,
    "d20": 3574886400,
    "d24": 5984354304,
    "ncp16_h512": 371355648,
    "ncp32_h1024": 2376007680,
    "ncp48_h1536": 7395250176,
}
# Historical performance overrides, after rounding the continuous batch prior.
WSD_BATCH = {10**19: 112, 3 * 10**19: 168, 5 * 10**19: 224, 10**20: 288}
COSINE_BATCH = {10**19: 112, 3 * 10**19: 120, 5 * 10**19: 144, 7 * 10**19: 160, 10**20: 192}
MBS_CAP = {"d8": 21, "d12": 21, "d16": 7, "d20": 7, "d24": 3, "ncp16_h512": 21, "ncp32_h1024": 7, "ncp48_h1536": 3}


def ours_centers(compute: int) -> tuple[float, float]:
    """Continuous LR and global-sequence-batch priors at compute C."""
    if compute <= 0:
        raise ValueError("Compute budget must be positive")
    c = compute / 10**18
    return (
        0.0025080894662149016 * c ** (-0.12293771660489827),
        12.29577079821253 + 39.183409830233366 * c**0.4129860615449002,
    )


def aligned_batch(raw: float, dp: int) -> int:
    """Nearest DP multiple allowing local MBS2 or3; halfway ties go upward."""
    if raw <= 0 or dp < 1:
        raise ValueError("Batch and DP must be positive")
    center = raw / dp
    candidates = [n for n in range(max(2, math.floor(center) - 4), math.ceil(center) + 5) if n % 2 == 0 or n % 3 == 0]
    return dp * min(candidates, key=lambda n: (abs(n - center), -n))


def physical_mbs(batch: int, dp: int, cap: int) -> int:
    """Largest local-batch divisor within the model's historical memory cap."""
    if dp < 1 or batch < 1 or batch % dp or cap < 1:
        raise ValueError("Global batch must be positive and divisible by DP; MBS cap must be positive")
    local = batch // dp
    return max(m for m in range(1, min(local, cap) + 1) if local % m == 0)


def cosine_warmup(total: int) -> int:
    """Five percent, with exact ties-to-even rounding, bounded to20..2000."""
    warmup = min(2000, max(20, round(total / 20)))
    if not 0 < warmup < total:
        raise ValueError("Training must be longer than its warmup")
    return warmup


def ladder_plan(
    model: str,
    compute: int,
    schedule: str,
    dp: int,
    *,
    batch: int | None = None,
    lr: float | None = None,
    micro_batch: int | None = None,
) -> dict:
    """Resolve one experiment; changing compute recomputes all derived
    counts."""
    if schedule not in ("wsd", "cosine"):
        raise ValueError("SCHEDULE must be wsd or cosine")
    if model.startswith("ncp") and schedule != "cosine":
        raise ValueError("The frozen grouped-KDA NCP ladder uses SCHEDULE=cosine")
    prior_lr, raw_batch = ours_centers(compute)
    if batch is None:
        table = WSD_BATCH if schedule == "wsd" else COSINE_BATCH
        batch = table.get(compute, aligned_batch(raw_batch, dp))
        if schedule == "wsd" and model == "d24":
            batch = {10**19: 120, 5 * 10**19: 192}.get(compute, batch)
    if dp < 1 or batch < 1 or batch % dp:
        raise ValueError("Global batch must be positive and divisible by WORLD_SIZE")
    cap = 4 if schedule == "wsd" and model == "d24" and compute == 5 * 10**19 else MBS_CAP[model]
    if schedule == "wsd" and model == "d16" and compute == 10**20:
        cap = 9
    if schedule == "cosine" and model == "d20" and compute == 10**20:
        cap = 3
    micro_batch = physical_mbs(batch, dp, cap) if micro_batch is None else micro_batch
    if micro_batch < 1 or batch % (dp * micro_batch):
        raise ValueError("Global batch must be divisible by WORLD_SIZE * INTRA_LAYER_MICRO_BATCH")
    lr = prior_lr * (2 if schedule == "cosine" else 1) if lr is None else lr
    if model.startswith("ncp") and compute == 7 * 10**19 and lr == 2 * prior_lr:
        # Source interpolates between the 5e19 and 1e20 reduced-grid winners.
        fraction = math.log(compute / (5 * 10**19)) / math.log(2)
        lo, hi = 2 * ours_centers(5 * 10**19)[0], 2 * ours_centers(10**20)[0]
        lr = math.exp(math.log(lo) + fraction * math.log(hi / lo))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("LR must be finite and positive")
    cost = FLOPS_PER_TOKEN[model] * batch * 8192
    total = (compute + cost - 1) // cost
    warmup = (4096 + batch - 1) // batch if schedule == "wsd" else cosine_warmup(total)
    tail = (total + 9) // 10 if schedule == "wsd" else total - warmup
    if warmup + tail > total or warmup >= total:
        raise ValueError("Compute budget is too small for the requested warmup and decay")
    return dict(
        model=model,
        schedule=schedule,
        compute=compute,
        flops_per_token=FLOPS_PER_TOKEN[model],
        global_batch_size=batch,
        intra_layer_micro_batch=micro_batch,
        lr=lr,
        total_step=total,
        warmup_steps=warmup,
        decay_steps=tail,
        gradient_accumulation=batch // (dp * micro_batch),
        tokens_per_step=batch * 8192,
        actual_tokens=total * batch * 8192,
        actual_compute=total * cost,
    )
