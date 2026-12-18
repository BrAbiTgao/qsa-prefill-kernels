"""Position-based scheduling for a single 16K QSA prefill, lab only."""

from qsa_hybrid import PREFIX

LENGTH = 16384
SPLITS = (4096, 8192)
LAYERS = tuple(range(3, 40, 4))
PRIMARY = "g8_4k"
REPEATS = 32
UNIFORM = ("g4", "g8", "s16_fused")
# Each entry describes the first segment. A second segment always uses s16_fused.
SCHEDULES = {
    **{name: (name, LENGTH) for name in UNIFORM},
    "s16_split_4k": ("s16_fused", 4096),
    **{f"{name}_{end // 1024}k": (name, end) for name in ("g4", "g8") for end in SPLITS},
}


class AdaptiveTail:
    """Prebind views and workspaces; run each segment on the caller's stream."""

    def __init__(self, q, k, v, out, indices, scale, *, schedule=PRIMARY):
        if (len(k) != LENGTH or len(v) != LENGTH
                or any(len(t) != LENGTH - PREFIX for t in (q, out, indices))):
            raise ValueError("Expected the complete sparse tail of a single 16K request")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown adaptive schedule: {schedule}")
        from qsa_hier import HierarchicalTail
        from qsa_union import UnionTail

        first, split = SCHEDULES[schedule]
        segments = [(first, PREFIX, split)]
        if split < LENGTH:
            segments.append(("s16_fused", split, LENGTH))
        self.parts = []
        for kind, start, end in segments:
            rows = slice(start - PREFIX, end - PREFIX)
            # UnionTail infers its absolute first row from len(k) - len(q).
            # Only trim the right edge of KV; the late segment needs all history.
            args = q[rows], k[:end], v[:end], out[rows], indices[rows], scale
            if kind == "s16_fused":
                plan = HierarchicalTail(*args, fused_scan=True)
                opts = dict(columns=16, private_first=False)
            else:
                plan = UnionTail(*args, 8 if kind == "g8" else 4, packed=True)
                opts = {}
            self.parts.append((kind, plan, opts))
        self.workspace_bytes = sum(plan.workspace_bytes for _, plan, _ in self.parts)

    def run(self):
        for _, plan, opts in self.parts:
            kernel = plan.run(**opts)
        return kernel

    def build(self):
        for _, plan, _ in self.parts:
            plan.build()

    def attend(self):
        for _, plan, opts in self.parts:
            plan.attend(**opts)

    def check_reset(self):
        if any(plan.bitmap.any() for _, plan, _ in self.parts):
            raise RuntimeError("Dirty adaptive union bitmap")
