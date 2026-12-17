"""Sqrt-softplus, top-k and expert-routing TileLang macros for MegaGate."""

# mypy: disable-error-code="valid-type"

import functools

import tilelang.language as T


@T.macro
def _activate_subnormal(value):
    # Evaluate the exponential in the normal range, then round once into
    # the FP32 subnormal range. For value < -80, log1p(exp(x)) rounds to exp(x).
    softplus = T.exp(value + 64.0) * T.float32(1.6038108905486379e-28)
    return T.sqrt(softplus)


@T.macro
def _log1p_unit(u):
    # High-precision log1p(u) for u in [0, 1] via s = u / (2 + u) in [0, 1/3]:
    # log1p(u) = 2 * s * (1 + s^2/3 + s^4/5 + ... + s^12/13).
    # Exact (0 ULP) at u = 1 (x = 0) and <= 2 ULP across [0, 1].
    s = u * T.ieee_frcp(T.float32(2.0) + u)
    s2 = s * s
    p = T.alloc_var(
        T.float32,
        init=s2 * T.float32(1.0 / 13.0) + T.float32(1.0 / 11.0),
    )
    p = p * s2 + T.float32(1.0 / 9.0)
    p = p * s2 + T.float32(1.0 / 7.0)
    p = p * s2 + T.float32(1.0 / 5.0)
    p = p * s2 + T.float32(1.0 / 3.0)
    return T.float32(2.0) * s + T.float32(2.0) * s * (s2 * p)


@T.macro
def _activate_intrinsic(value):
    result = T.alloc_var(T.float32, init=0.0)
    if value < -80.0:
        result = _activate_subnormal(value)
    else:
        u = T.exp2(-T.abs(value) * T.float32(1.4426950408889634))
        result = T.sqrt(T.max(value, T.float32(0.0)) + _log1p_unit(u))
    return result


@T.macro
def _activate_vector4(V, O):
    z = T.alloc_local((4,), T.float32)
    r = T.Ramp(0, 1, 4)
    # Use softplus(x) = max(x, 0) + log1p(exp(-|x|)) with the exact same
    # _log1p_unit formula as _activate_intrinsic so aligned and unaligned
    # bias paths produce identical activations.
    z[r] = T.exp2(-T.abs(V[r]) * T.Broadcast(T.float32(1.4426950408889634), 4))
    for j in T.unroll(4):
        O[j] = T.sqrt(T.max(V[j], T.float32(0.0)) + _log1p_unit(z[j]))
    # The x >= -80 result is normal and nonnegative. Smaller inputs are
    # overwritten by the precise subnormal path below.
    if (V[0] < -80.0) | (V[1] < -80.0) | (V[2] < -80.0) | (V[3] < -80.0):
        for j in T.unroll(4):
            if V[j] < -80.0:
                O[j] = _activate_subnormal(V[j])


@functools.cache
def _load_scores_macro(flags, capacity, vectorized, split_k=1):
    @T.macro
    def load_scores(
        P, Bias, ImageBias, ImageMask, scores, row, lane, experts, raw_scores
    ):
        if vectorized:
            logits4 = T.alloc_local((4,), T.float32)
            activated4 = T.alloc_local((4,), T.float32)
            for wave in T.unroll(capacity // 128):
                ebase = wave * 128 + lane * 4
                for j in T.unroll(4):
                    scores[wave * 4 + j] = -T.infinity(T.float32)
                if ebase < experts:
                    logits4[T.Ramp(0, 1, 4)] = P[0, row, ebase + T.Ramp(0, 1, 4)]
                    if split_k > 1:
                        for sk in T.unroll(1, split_k):
                            logits4[T.Ramp(0, 1, 4)] += P[
                                sk, row, ebase + T.Ramp(0, 1, 4)
                            ]
                    if flags & 3:
                        _activate_vector4(logits4, activated4)
                        if raw_scores is not None:
                            raw_scores[
                                row % raw_scores.shape[0], ebase + T.Ramp(0, 1, 4)
                            ] = activated4[T.Ramp(0, 1, 4)]
                        if flags & 2:
                            if ImageMask[row]:
                                activated4[T.Ramp(0, 1, 4)] += ImageBias[
                                    ebase + T.Ramp(0, 1, 4)
                                ]
                            elif flags & 1:
                                activated4[T.Ramp(0, 1, 4)] += Bias[
                                    ebase + T.Ramp(0, 1, 4)
                                ]
                        elif flags & 1:
                            activated4[T.Ramp(0, 1, 4)] += Bias[ebase + T.Ramp(0, 1, 4)]
                        # Write local `scores` elementwise rather than through a
                        # `tl_f4` pointer cast so mcc 5.1.0 (SDK 4.3.x)
                        # MTGPUPromoteAllocaToVector promotes non-power-of-two
                        # arrays (e.g. `scores[12]` for capacity=384) cleanly.
                        for j in T.unroll(4):
                            scores[wave * 4 + j] = activated4[j]
                    else:
                        for j in T.unroll(4):
                            scores[wave * 4 + j] = logits4[j]
        else:
            for v in T.unroll(capacity // 32):
                e = v * 32 + lane
                scores[v] = -T.infinity(T.float32)
                if e < experts:
                    logit = T.alloc_var(T.float32, init=0.0)
                    logit = P[0, row, e]
                    if split_k > 1:
                        for sk in T.unroll(1, split_k):
                            logit += P[sk, row, e]
                    if flags & 3:
                        value = T.alloc_var(T.float32, init=_activate_intrinsic(logit))
                        bias = T.alloc_var(T.float32, init=0.0)
                        if flags & 1:
                            bias = Bias[e]
                        if flags & 2:
                            if ImageMask[row]:
                                bias = ImageBias[e]
                        scores[v] = value + bias
                    else:
                        scores[v] = logit

    return load_scores


@T.macro
def _cached_top6(scores, lane):
    """Select across three vectorized 128-expert panels, preferring lower IDs."""
    keys = T.alloc_local((12,), T.uint64)
    selected = T.alloc_var(T.int32, init=-1)
    for index in T.unroll(12):
        score = scores[index]
        bits = T.reinterpret(score, T.int32)
        signed = T.if_then_else(score == 0, 0, bits ^ ((bits >> 31) & 0x7FFFFFFF))
        order = T.reinterpret(signed, T.uint32) ^ T.uint32(0x80000000)
        expert = index // 4 * 128 + lane * 4 + index % 4
        tie = T.uint32(0xFFFFFFFF) - T.cast(expert, T.uint32)
        keys[index] = T.if_then_else(
            score > -T.infinity(T.float32),
            (T.cast(order, T.uint64) << 32) | T.cast(tie, T.uint64),
            T.uint64(0),
        )
    for slot in T.serial(6):
        best = T.alloc_var(T.uint64, init=T.uint64(0))
        for index in T.unroll(12):
            best = T.max(best, keys[index])
        maximum = T.warp_reduce_max(best)
        winner = T.cast(T.uint32(0xFFFFFFFF) - T.cast(maximum, T.uint32), T.int32)
        if lane == slot:
            selected = winner
        for index in T.unroll(12):
            if index // 4 * 128 + lane * 4 + index % 4 == winner:
                keys[index] = T.uint64(0)
    return selected


@functools.cache
def _route_macro(
    topk,
    shared,
    flags,
    capacity,
    vectorized,
    *,
    cache_rank_keys=False,
    split_k=1,
):
    load_scores = _load_scores_macro(flags, capacity, vectorized, split_k=split_k)

    @T.macro
    def route(
        P,
        Bias,
        ImageBias,
        ImageMask,
        Mask,
        Fixed,
        Random,
        Map,
        Count,
        Logical,
        Indices,
        Weights,
        scale,
        rank,
        rows,
        experts,
        duplicates,
        row,
        lane,
        *,
        raw_scores=None,
        row_offset=0,
    ):
        selected = T.alloc_var(T.int32, init=-1)
        physical = T.alloc_var(T.int32, init=-1)
        selected_score = T.alloc_var(T.float32, init=0.0)
        result_weight = T.alloc_var(T.float32, init=0.0)
        active = T.alloc_var(T.bool, init=True)
        random_route = T.alloc_var(T.bool, init=False)
        fixed_route = T.alloc_var(T.bool, init=False)
        if row < rows:
            if flags & 4:
                active = Mask[row]
            if flags & 64:
                random_route = Random[row]
            if flags & 8:
                fixed_route = Fixed[row]
            if active:
                if random_route:
                    total_i64 = T.alloc_var(
                        T.int64, init=T.cast(experts + shared, T.int64)
                    )
                    if flags & 16:
                        total_i64 = T.int64(0)
                        for offset in T.serial(T.ceildiv(experts + shared, 32)):
                            e = offset * 32 + lane
                            if e < experts + shared:
                                total_i64 += T.cast(Count[e], T.int64)
                        total_i64 = T.warp_reduce_sum(total_i64)
                    T.device_assert(
                        total_i64 >= T.int64(topk + shared)
                        and total_i64 <= T.int64(2147483647),
                        "invalid total physical experts",
                    )
                    total = T.cast(total_i64, T.int32)
                    T.rng_init(
                        T.cast(rank, T.uint32),
                        T.cast((row + row_offset) * 32 + lane, T.uint32),
                        0,
                    )
                    result_weight = T.cast(T.rng_rand(), T.float32) * (2.0**-32) + (
                        2.0**-33
                    )
                    candidate = T.alloc_var(T.int32, init=2147483647)
                    if lane < topk + shared:
                        candidate = T.cast(
                            T.rng_rand() % T.cast(total - lane, T.uint32),
                            T.int32,
                        )
                    physical = candidate
                    for step in T.unroll(topk + shared - 1):
                        prior = topk + shared - 2 - step
                        pivot = T.shfl_sync(candidate, prior, 32)
                        if lane < topk + shared and lane > prior and physical >= pivot:
                            physical += 1
                else:
                    if fixed_route:
                        if flags & 32:
                            if lane < topk:
                                raw_selected = T.alloc_var(
                                    T.int64, init=Logical[row, lane]
                                )
                                T.device_assert(
                                    raw_selected >= T.int64(0)
                                    and raw_selected < T.cast(experts, T.int64),
                                    "fixed expert out of range",
                                )
                                selected = T.cast(
                                    T.max(
                                        T.int64(0),
                                        T.min(
                                            raw_selected,
                                            T.cast(experts - 1, T.int64),
                                        ),
                                    ),
                                    T.int32,
                                )
                    else:
                        scores = T.alloc_local((capacity // 32,), T.float32)
                        load_scores(
                            P,
                            Bias,
                            ImageBias,
                            ImageMask,
                            scores,
                            row,
                            lane,
                            experts,
                            raw_scores,
                        )
                        if raw_scores is not None:
                            T.sync_warp()
                        if cache_rank_keys:
                            selected = _cached_top6(scores, lane)
                        else:
                            for slot in T.serial(topk):
                                best_score = T.alloc_var(
                                    T.float32, init=-T.infinity(T.float32)
                                )
                                best_idx = T.alloc_var(T.int32, init=2147483647)
                                for v in T.unroll(capacity // 32):
                                    e = (
                                        (v // 4 * 128 + lane * 4 + v % 4)
                                        if vectorized
                                        else (v * 32 + lane)
                                    )
                                    if scores[v] > best_score:
                                        best_score = scores[v]
                                        best_idx = e
                                bits = T.reinterpret(best_score, T.int32)
                                rank_key = T.if_then_else(
                                    best_score == 0,
                                    0,
                                    bits ^ ((bits >> 31) & 0x7FFFFFFF),
                                )
                                order = T.reinterpret(rank_key, T.uint32) ^ T.uint32(
                                    0x80000000
                                )
                                tie = T.uint32(0xFFFFFFFF) - T.cast(best_idx, T.uint32)
                                packed = (T.cast(order, T.uint64) << 32) | T.cast(
                                    tie, T.uint64
                                )
                                maximum = T.warp_reduce_max(packed)
                                winner = T.cast(
                                    T.uint32(0xFFFFFFFF) - T.cast(maximum, T.uint32),
                                    T.int32,
                                )
                                if lane == slot:
                                    selected = winner
                                for v in T.unroll(capacity // 32):
                                    if (
                                        (v // 4 * 128 + lane * 4 + v % 4)
                                        if vectorized
                                        else (v * 32 + lane)
                                    ) == winner:
                                        scores[v] = -T.infinity(T.float32)
                    if lane < topk:
                        T.device_assert(
                            selected >= 0 and selected < experts,
                            "no valid ranked expert",
                        )
                        selected = T.max(0, T.min(selected, experts - 1))
                        if raw_scores is not None and vectorized and bool(flags & 3):
                            if not fixed_route:
                                selected_score = raw_scores[
                                    row % raw_scores.shape[0], selected
                                ]
                            else:
                                logit = T.alloc_var(T.float32, init=P[0, row, selected])
                                if split_k > 1:
                                    for sk in T.unroll(1, split_k):
                                        logit += P[sk, row, selected]
                                selected_score = _activate_intrinsic(logit)
                        else:
                            logit = T.alloc_var(T.float32, init=P[0, row, selected])
                            if split_k > 1:
                                for sk in T.unroll(1, split_k):
                                    logit += P[sk, row, selected]
                            selected_score = _activate_intrinsic(logit)
                    # Lanes >= topk hold selected_score == 0.0, so an 8-lane
                    # XOR reduction suffices whenever topk <= 8.
                    if topk <= 8:
                        denom_val = T.alloc_var(T.float32, init=selected_score)
                        denom_val += T.shfl_xor(denom_val, 1)
                        denom_val += T.shfl_xor(denom_val, 2)
                        denom_val += T.shfl_xor(denom_val, 4)
                        denom = denom_val + 1e-20
                    else:
                        denom = T.warp_reduce_sum(selected_score) + 1e-20
                    result_weight = T.if_then_else(
                        lane < topk,
                        selected_score * T.ieee_frcp(denom) * scale,
                        1.0,
                    )
                    if lane >= topk and lane < topk + shared:
                        selected = experts + lane - topk
                    physical = selected
                    if flags & 16:
                        if lane < topk + shared:
                            count = T.alloc_var(T.int32, init=Count[selected])
                            T.device_assert(
                                count > 0 and count <= duplicates,
                                "invalid duplicate count",
                            )
                            dup = T.alloc_var(T.uint32, init=0)
                            # Valid counts are in [1, duplicates], so width one
                            # implies count == 1. The physical map is still read.
                            if duplicates != 1:
                                dup = (
                                    T.cast(rank, T.uint32)
                                    + T.cast(row + row_offset, T.uint32)
                                    * T.uint32(23333)
                                ) % T.cast(count, T.uint32)
                            physical = Map[selected, dup]
            if lane < topk + shared:
                Indices[row, lane] = physical
                Weights[row, lane] = result_weight
            if flags & 32:
                if lane < topk:
                    Logical[row, lane] = selected

    return route
