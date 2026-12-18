"""Opt-in hook in the disposable Qwen4 lab image, never a production backend."""
import json
import math
import mmap
import os
from collections import deque
from pathlib import Path
from statistics import median

PREFIX = 2048
PAIRED = os.environ.get("QSA_LAB_PREFIX") == "paired"
# One client and one TP1 worker. Byte 0 selects the path, 1 counts fallbacks,
# 2/3 control rounding/A-A, 4:8 count layers by batch size, 8/9 hold case/step,
# 10 selects captured indices. 11 selects the serving arm; 12 controls memory probes.
# Teacher forcing only: 13 selects the trajectory (1..4); 14:18 is a uint32 case.
CONTROL_SIZE = 64
BASE, AUDIT, SHADOW, HYBRID, REFERENCE, COMPARE, ORIGINAL, REUSE = range(8)
CAPTURE, REPLAY = 8, 9
TOPK = 10
CANONICAL = 11
UNION = 12
SERVICE = 13
HIER = 14
ADAPTIVE = 15
RELOAD = 17
V2 = 18
OPERATOR = 19
W64 = 20
TAIL_PROBES = {UNION: "union", HIER: "hier", ADAPTIVE: "adaptive", RELOAD: "reload",
               V2: "v2", OPERATOR: "operator", W64: "w64"}
ALL_LAYER_PROBES = (ADAPTIVE, RELOAD, V2, OPERATOR, W64)
SERVING_ARMS = ("base", "prefix", "packed")
# Preserve the three historical control IDs, including the teacher probes.
SERVICE_VARIANTS = (*SERVING_ARMS, "g4_aligned", "v2", "w64")
V2_ARMS = ("base", "packed", "g4_aligned", "v2")
W64_ARMS = ("base", "v2", "w64")
RESET_PEAK, READ_PEAK, LAYER_PEAK = 1, 2, 3
_control = None
_logits = deque()
_frozen = {}


def control():
    global _control
    if _control is None:
        with open(os.environ["QSA_CONTROL"], "r+b") as f:
            _control = mmap.mmap(f.fileno(), CONTROL_SIZE)
    return _control


def check_rows(indices, length):
    """Check exact causal sets, including duplicates and the -1 padding contract."""
    import torch

    rows = indices[:min(length, PREFIX)]
    if rows.ndim != 2 or rows.shape[1] < rows.shape[0]:
        raise ValueError(f"Unexpected top-k layout: {tuple(rows.shape)}")
    sentinel = length
    values = rows.masked_fill(rows == -1, sentinel).sort(dim=1).values
    col = torch.arange(rows.shape[1], device=rows.device)
    expected = torch.where(col <= col[:len(rows), None], col, sentinel)
    bad = (values != expected).any(1) | (rows == sentinel).any(1)
    return bad.nonzero().flatten().tolist()


def ordered_prefix(indices):
    import torch

    cols = torch.arange(indices.shape[1], device=indices.device)
    return (indices[:PREFIX] == torch.where(cols <= cols[:min(PREFIX, len(indices)), None],
                                           cols, -1)).all(1)


def check_tail(indices, length):
    """Untimed validation of the 512 complete blocks and 0..3 residual tokens."""
    if indices.shape != (length, 2051) or length < PREFIX:
        raise ValueError("Invalid sparse layout")
    check_tail_rows(indices[PREFIX:], PREFIX)


def check_tail_rows(indices, first):
    """Check a contiguous range of sparse queries at their original positions."""
    import torch

    if first < PREFIX or indices.ndim != 2 or indices.shape[1] != 2051:
        raise ValueError("Invalid sparse range")
    for offset in range(0, len(indices), 2048):
        start = first + offset
        rows = indices[offset:offset + 2048]
        visible = torch.arange(start + 1, start + len(rows) + 1, device=indices.device)[:, None]
        full = rows[:, :PREFIX].view(-1, 512, 4)
        blocks = full[:, :, 0] // 4
        offsets = torch.arange(4, device=indices.device)
        if ((blocks < 0).any() or (blocks >= visible // 4).any()
                or (blocks.sort(1).values.diff(dim=1) == 0).any()
                or not torch.equal(full, blocks[..., None] * 4 + offsets)):
            raise ValueError("Invalid complete block layout")
        tail = (visible // 4) * 4 + offsets[:3]
        if not torch.equal(rows[:, PREFIX:], torch.where(tail < visible, tail, -1)):
            raise ValueError("Unexpected residual tokens")


def pair_stats(blocks, distance):
    """Pair the two halves of each 2*distance stripe. No block can repeat in a row."""
    import torch

    width = blocks.shape[1]
    stripes = blocks.reshape(-1, 2, distance, width)
    a, b = (part.reshape(-1, width).contiguous() for part in stripes.unbind(1))
    left = a.sort(1).values
    where = torch.searchsorted(left, b).clamp_max_(width - 1)
    common = (left.gather(1, where) == b).sum(1)
    aligned = a == b
    # One 16-token tile corresponds to four compressed blocks.
    tile = aligned.view(len(a), -1, 4).all(2)
    return dict(pairs=len(a), shared=common.sum().item(), same_set=(common == width).sum().item(),
                aligned=aligned.sum().item(), same_tile=tile.sum().item(),
                same_order=aligned.all(1).sum().item())


def reuse_stats(indices):
    n = len(indices)
    check_tail(indices, n)
    ordered = ordered_prefix(indices).sum().item()
    for start, stop in ((2048, 4096), (4096, 8192), (8192, 16384)):
        if stop > n:
            break
        blocks = (indices[start:stop, :PREFIX:4] // 4).contiguous()
        for distance in (1, 128):
            yield dict(n=n, start=start, stop=stop, distance=distance, ordered=ordered,
                       **pair_stats(blocks, distance))


def eligible(mode, lengths, output_rows, q, k, v, max_len, indices, cu, scale):
    import torch

    return (mode == "EXTEND" and len(lengths) in (1, 2, 3, 4)
            and max_len in (2048, 2049, 2051, 4096, 16384)
            and all(n == max_len for n in lengths)
            and len(lengths) * max_len == output_rows == len(q)
            and tuple(q.shape[1:]) == (16, 256) and k.shape == v.shape == (len(q), 2, 256)
            and indices.shape == (len(q), 2051) and indices.dtype == torch.int32
            and cu.shape == (len(lengths) + 1,) and cu.dtype == torch.int64
            and q.dtype == k.dtype == v.dtype == torch.bfloat16 and scale == 0.0625
            and all(t.is_contiguous() for t in (q, k, v, indices, cu)))


def dense(q, k, v, scale, batch, n, prescale):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def heads(t):
        return t.view(batch, n, *t.shape[1:])[:, :PREFIX].transpose(1, 2)

    query = heads(q)
    if prescale:
        # Match the BF16 rounding point before the original base-2 softmax.
        query = (query.float() * (scale * math.log2(math.e))).to(q.dtype)
        scale = math.log(2)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        y = torch.nn.functional.scaled_dot_product_attention(
            query, heads(k), heads(v), is_causal=True, enable_gqa=True, scale=scale)
    return y.transpose(1, 2)


def original_tail(q, k, v, out, n, indices, cu, scale):
    from sglang.srt.layers.attention.qsa.sparse_attn import _sparse_gqa_prefill

    # Offset query positions, not the KV base or the sequence-relative indices.
    return _sparse_gqa_prefill[(n - PREFIX, (len(cu) - 1) * 2)](
        q, k, v, out, indices, cu, scale, indices.shape[-1],
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        indices.stride(0), 0, indices.stride(1),
        NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_M=16, BLOCK_N=16, HEAD_DIM=256,
        LAB_QUERY_OFFSET=PREFIX, num_warps=1, num_stages=2)


def canonicalize(rows, target, offsets):
    """Sort complete block starts only. Never move the partial last block."""
    starts = rows[:, :PREFIX:4].contiguous().sort(dim=1).values
    target[:, :PREFIX].view(-1, 512, 4).copy_(starts[..., None] + offsets)
    target[:, PREFIX:].copy_(rows[:, PREFIX:])


def measure_order(ref, layer, q, k, v, n, indices, cu, scale):
    import torch

    if len(cu) != 2 or n not in (4096, 16384):
        raise ValueError("Require one complete request")
    check_tail(indices, n)
    offsets = torch.arange(4, dtype=indices.dtype, device=indices.device)
    reordered = torch.empty_like(indices)
    out = torch.full_like(q, float("nan"))

    def launch(name):
        if name == "inclusive":
            canonicalize(indices[PREFIX:], reordered[PREFIX:], offsets)
        idx = indices if name == "base" else reordered
        original_tail(q, k, v, out, n, idx, cu, scale)

    launch("base")
    if not torch.equal(out[PREFIX:].view(torch.int16), ref[PREFIX:].view(torch.int16)):
        raise RuntimeError("Offset baseline changed the output")
    launch("inclusive")
    after, before = reordered[PREFIX:], indices[PREFIX:]
    if (not torch.equal(after.sort(1).values, before.sort(1).values)
            or not torch.equal(after[:, PREFIX:], before[:, PREFIX:])
            or not torch.isfinite(out[PREFIX:]).all()):
        raise RuntimeError("Invalid block reordering")
    err = distance(ref[PREFIX:], out[PREFIX:])
    changed = (out[PREFIX:] != ref[PREFIX:]).flatten(1).any(1).sum().item()
    arms = ["base", "presorted", "inclusive"]
    events = {name: [] for name in arms}
    for i in range(-6, 24):
        shift = i % len(arms)
        for name in arms[shift:] + arms[:shift]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            launch(name)
            end.record()
            if i >= 0:
                events[name].append((start, end))
    torch.cuda.synchronize()
    times = {name: [a.elapsed_time(b) for a, b in pairs] for name, pairs in events.items()}
    record("canonical.jsonl", case=control()[8], layer=layer, n=n, changed=changed, **err,
           ms=times, medians={name: median(values) for name, values in times.items()})


def hybrid(q, k, v, n, indices, cu, scale, prescale):
    import torch

    batch = len(cu) - 1
    out = torch.empty_like(q)
    if PAIRED:
        from qsa_pair import launch
        launch(q, k, v, out, scale, batch, n, 2)
    else:
        out.view(batch, n, 16, 256)[:, :PREFIX].copy_(dense(q, k, v, scale, batch, n, prescale))
    if n > PREFIX:
        original_tail(q, k, v, out, n, indices, cu, scale)
    return out


def record(name, **data):
    with (Path(os.environ["QSA_AUDIT"]).parent / name).open("a") as f:
        print(json.dumps(data, allow_nan=False), file=f)


def selection_stats(scores, lengths, ref, val):
    """One sequence with row starts at zero. Only count rows exceeding k."""
    import torch

    k = ref.shape[1]
    short = lengths <= k
    col = torch.arange(k, device=ref.device)
    expected = torch.where(col < lengths[short, None], col, -1)
    if not (torch.equal(ref[short], expected) and torch.equal(val[short], expected)):
        raise ValueError("Short-row top-k changed order")
    rows = (~short).sum().item()
    if not rows:
        return dict(rows=0, order_only=0, changed_set=0, tied=0, changed_untied=0, wrong_score=0)
    a, b = ref[~short].long(), val[~short].long()
    scores = scores[~short]
    bound = lengths[~short, None]
    sa, sb = a.sort(1).values, b.sort(1).values
    for indices in (sa, sb):
        if ((indices[:, 0] < 0).any() or (indices[:, -1:] >= bound).any()
                or (indices.diff(dim=1) == 0).any()):
            raise ValueError("Invalid selected indices")
    same = (sa == sb).all(1)
    values = scores.gather(1, a)
    threshold = values.amin(1, keepdim=True)
    valid = torch.arange(scores.shape[1], device=scores.device) < bound
    if not torch.isfinite(scores.masked_fill(~valid, 0.)).all():
        raise ValueError("Nonfinite visible scores")
    # A boundary tie requires at least one *excluded* key with the same score.
    above = ((scores > threshold) & valid).sum(1)
    tied = ((scores >= threshold) & valid).sum(1) > k
    wrong = (values > threshold).sum(1) != above
    wrong |= (values.sort(1).values != scores.gather(1, b).sort(1).values).any(1)
    return dict(rows=rows, order_only=(same & (a != b).any(1)).sum().item(),
                changed_set=(~same).sum().item(), tied=tied.sum().item(),
                changed_untied=(~same & ~tied).sum().item(), wrong_score=wrong.sum().item())


def observe_selection(select, logits, reference, offset, lengths, starts):
    import torch

    if torch.cuda.is_current_stream_capturing() or control()[0] != TOPK:
        return
    if (starts != 0).any() or reference.shape[1] != 512:
        raise ValueError("Require single-sequence QSA top-k=512")
    repeats = [select(logits, starts, lengths, topk=512) for _ in range(4)]
    for rep, other in enumerate(repeats):
        record("topk.jsonl", case=control()[8], offset=offset, count=len(reference), rep=rep,
               **selection_stats(logits, lengths, reference, other))


def distance(ref, test):
    delta = ref.float() - test.float()
    return dict(max_abs=delta.abs().max().item(),
                rel_l2=(delta.norm() / ref.float().norm().clamp_min(1e-12)).item())


def observe_logits(logits):
    import torch

    state = control()
    if state[0] == SERVICE and state[12] in (RESET_PEAK, READ_PEAK):
        if torch.cuda.is_current_stream_capturing():
            return
        torch.cuda.synchronize()
        if state[12] == RESET_PEAK:
            torch.cuda.reset_peak_memory_stats()
        record("memory.jsonl", case=state[8], stage=state[12], variant=SERVICE_VARIANTS[state[11]],
               allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
               peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        state[9] += 1
        return
    if state[0] not in (REFERENCE, COMPARE, CAPTURE, REPLAY) or torch.cuda.is_current_stream_capturing():
        return
    if state[0] in (REFERENCE, CAPTURE):
        if state[0] == REFERENCE and _frozen:
            _frozen.clear()
            _logits.clear()
        _logits.append(logits.detach().clone())
    else:
        ref = (_logits[0] if state[0] == REPLAY else _logits.popleft()).float()
        val = logits.float()
        if val.shape != ref.shape or not torch.equal(torch.isneginf(val), torch.isneginf(ref)):
            raise RuntimeError("Incompatible logits")
        valid = ~torch.isneginf(ref)
        p, r = ref.log_softmax(-1), val.log_softmax(-1)
        kl = (p.exp() * (p - r)).masked_fill(~valid, 0).sum(-1)
        record("logits.jsonl", case=state[8], step=state[9], vocab=ref.shape[-1],
               exact=torch.equal(ref.contiguous().view(torch.int32), val.contiguous().view(torch.int32)),
               top1=bool(torch.equal(ref.argmax(-1), val.argmax(-1))), kl=kl.max().item(),
               **distance(ref[valid], val[valid]))
    state[9] += 1


def service_layer(original, state, layer, args):
    import torch

    variant = SERVICE_VARIANTS[state[11]]
    measure = state[12] == LAYER_PEAK
    if measure:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    if variant == "base":
        result = original(*args)
    else:
        from qsa_service import forward
        result = forward(*args, variant=variant)
        if result is None:
            state[1] += 1
            return original(*args)
    if measure:
        record("layer_memory.jsonl", case=state[8], layer=layer, variant=variant,
               output=result.nbytes, additional=torch.cuda.max_memory_allocated() - before)
    return result


def replay_layer(original, state, layer, q, k, v, n, indices, cu, scale):
    """Diagnostic only. Keep exactly one prompt's layer indices on the worker."""
    import torch

    if not PAIRED or len(cu) != 2 or not ordered_prefix(indices).all():
        raise RuntimeError("Invalid replay conditions")
    if state[0] == CAPTURE:
        if state[4] == 1:
            _frozen.clear()
            _logits.clear()
        if layer in _frozen:
            raise RuntimeError("Duplicate capture layer")
        _frozen[layer] = indices.detach().clone()
        return original(q, k, v, n, indices, cu, scale)
    saved = _frozen[layer]
    if saved.shape != indices.shape or len(_frozen) != 10 or len(_logits) != 1:
        raise RuntimeError("Invalid reference state")
    # Compare freshly produced indices *before* substituting the reference.
    order_equal = torch.equal(saved, indices)
    set_equal = order_equal or torch.equal(saved.sort(1).values, indices.sort(1).values)
    args = (q, k, v, n, saved if state[10] else indices, cu, scale)
    ref = original(*args)
    val = ref
    if state[11]:
        val = service_layer(original, state, layer, args)
        if (not torch.equal(ref[:PREFIX].view(torch.int16), val[:PREFIX].view(torch.int16))
                or not torch.isfinite(val).all()):
            raise RuntimeError("Invalid serving output on captured input")
        variant = SERVICE_VARIANTS[state[11]]
        delta = distance(ref[PREFIX:], val[PREFIX:])
        if variant in ("g4_aligned", "v2", "w64"):
            # Fixed-index diagnostics only. Rebuild independently of the service guard.
            from qsa_hier import HierarchicalTail
            from qsa_union import UnionTail

            expected = torch.full_like(val[PREFIX:], float("nan"))
            inputs = (q[PREFIX:], k, v, expected, args[4][PREFIX:], scale)
            if variant == "w64":
                from qsa_regroup import RegroupTail
                RegroupTail(*inputs, window=64).run()
            elif variant == "v2":
                plan = HierarchicalTail(*inputs, fused_scan=True)
                plan.run(private_first=False, reload_q=True, full_blocks=True, remat_q_addr=True)
            else:
                UnionTail(*inputs, 4, packed=True).run(full_blocks=True)
            if not torch.equal(expected.view(torch.int16), val[PREFIX:].view(torch.int16)):
                raise RuntimeError(f"{variant} service tail differs from standalone kernel")
            delta["standalone_bitwise"] = True
        record("service_layers.jsonl", case=state[8], layer=layer, n=n,
               variant=variant, **delta)
    elif not state[3]:
        val = hybrid(*args, False)
        if not torch.equal(ref.view(torch.int16), val.view(torch.int16)) or not torch.isfinite(val).all():
            raise RuntimeError("Paired output mismatch during replay")
    record("index_replay.jsonl", case=state[8], layer=layer, order_equal=order_equal,
           set_equal=set_equal, paired_checked=not state[3])
    return val


def dispatch(original, layer, mode, lengths, output_rows, q, k, v, max_len, indices, cu, scale):
    import torch
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    args = (q, k, v, max_len, indices, cu, scale)
    if torch.cuda.is_current_stream_capturing():
        return original(*args)
    state = control()
    action = state[0]
    if action in (BASE, REFERENCE, TOPK) or (action == COMPARE and state[3]):
        return original(*args)
    if action != AUDIT:
        if (is_batch_invariant_mode_enabled() or not eligible(mode, lengths, output_rows, *args)
                or (action == SERVICE and max_len not in (4096, 16384))):
            state[1] += 1
            if action == SHADOW:
                record("fallback.jsonl", layer=layer, mode=mode, lengths=lengths,
                       padded=output_rows != len(q))
            return original(*args)
        if action == SERVICE and state[13] and (len(lengths) != 1 or layer != 3 + 4 * state[4]):
            raise RuntimeError("Teacher forcing requires the ten QSA layers in order")
        state[3 + len(lengths)] += 1
        if action == CANONICAL or action in TAIL_PROBES:
            ref = original(*args)
            if action not in ALL_LAYER_PROBES and layer not in (3, 39):
                return ref
            if action == CANONICAL:
                measure_order(ref, layer, *args)
            else:
                from qsa_union_probe import measure
                measure(ref, layer, state[8], *args, kind=TAIL_PROBES[action])
            return ref
        if action in (CAPTURE, REPLAY):
            return replay_layer(original, state, layer, *args)
        if action == SERVICE or (action == COMPARE and state[11]):
            if _frozen:
                _frozen.clear()
                _logits.clear()
            return service_layer(original, state, layer, args)
        if action == REUSE:
            if len(lengths) != 1 or check_rows(indices, max_len):
                raise ValueError("Unexpected reuse input")
            for stats in reuse_stats(indices):
                record("reuse.jsonl", layer=layer, case=state[8], **stats)
            return original(*args)
        if action == ORIGINAL:
            return original(*args)
        if action in (COMPARE, SHADOW):
            for rows in indices.split(max_len):
                if check_rows(rows, max_len):
                    raise ValueError("Candidate changed the causal set")
                if PAIRED and not ordered_prefix(rows).all():
                    raise ValueError("Index order changed; skip paired approach")
                if PAIRED and action == SHADOW:
                    check_tail(rows, max_len)
        if action in (HYBRID, COMPARE):
            return hybrid(*args, bool(state[2]))
        if action != SHADOW:
            raise ValueError(action)
        ref = original(*args)
        expected = ref.view(len(lengths), max_len, 16, 256)
        val = hybrid(*args, False).view_as(expected)
        if not torch.equal(expected[:, PREFIX:], val[:, PREFIX:]):
            raise RuntimeError("Sparse tail mismatch")
        if PAIRED:
            equal = torch.equal(expected.view(torch.int16), val.view(torch.int16))
            record("shadow.jsonl", layer=layer, lengths=lengths, tail_equal=True, bitwise=equal,
                   paired=distance(expected[:, :PREFIX], val[:, :PREFIX]))
            if not equal or not torch.isfinite(val).all():
                raise RuntimeError("Paired output must be finite and bitwise equal")
            return ref
        rounded = dense(q, k, v, scale, len(lengths), max_len, True)
        record("shadow.jsonl", layer=layer, lengths=lengths, tail_equal=True,
               default=distance(expected[:, :PREFIX], val[:, :PREFIX]),
               rounded=distance(expected[:, :PREFIX], rounded))
        return ref
    if sum(lengths) != len(indices):
        raise ValueError("Unexpected index row count")
    start = 0
    with Path(os.environ["QSA_AUDIT"]).open("a") as f:
        for n in lengths:
            bad = check_rows(indices[start:start + n], n)
            if PAIRED and not ordered_prefix(indices[start:start + n]).all():
                raise ValueError("Index order incompatible with paired approach")
            row = dict(layer=layer, mode=mode, lengths=lengths, offset=start, checked=min(n, PREFIX),
                       mismatches=len(bad), first_bad=bad[:5], padded=output_rows != len(q),
                       q=list(q.shape), k=list(k.shape), dtype=str(q.dtype), scale=scale,
                       topk=list(indices.shape), cu_dtype=str(cu.dtype))
            print(json.dumps(row), file=f)
            start += n
    return original(*args)
