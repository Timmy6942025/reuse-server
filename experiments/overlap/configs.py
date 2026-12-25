"""Candidate configurations for the overlap/OLA experiments (REUS-66)."""

# Production baseline and fp32 reference first: the runner uses them as the
# comparison outputs for every candidate.
CONFIGS = [
    {"name": "prod_bf16", "strategy": "hann", "window": 30.0, "hop": 15.0,
     "amp": "bf16", "note": "production: 50 % Hann overlap, bf16"},
    {"name": "prod_fp32", "strategy": "hann", "window": 30.0, "hop": 15.0,
     "amp": "none", "note": "production fp32 reference (guardrail reference)"},
    {"name": "ctx_c0.5", "strategy": "context", "window": 30.0, "context_s": 0.5,
     "crossfade_s": 1.0, "amp": "bf16", "note": "context-padded W30 C0.5 F1.0"},
    {"name": "ctx_c1", "strategy": "context", "window": 30.0, "context_s": 1.0,
     "crossfade_s": 2.0, "amp": "bf16", "note": "context-padded W30 C1 F2 (Tukey)"},
    {"name": "ctx_c2", "strategy": "context", "window": 30.0, "context_s": 2.0,
     "crossfade_s": 4.0, "amp": "bf16", "note": "context-padded W30 C2 F4"},
    {"name": "ctx_c3", "strategy": "context", "window": 30.0, "context_s": 3.0,
     "crossfade_s": 6.0, "amp": "bf16", "note": "context-padded W30 C3 F6"},
    {"name": "ctx_c5", "strategy": "context", "window": 30.0, "context_s": 5.0,
     "crossfade_s": 10.0, "amp": "bf16", "note": "context-padded W30 C5 F10"},
    {"name": "ctx_c7.5", "strategy": "context", "window": 30.0, "context_s": 7.5,
     "crossfade_s": 15.0, "amp": "bf16", "note": "context-padded W30 C7.5 F15 (~production Hann)"},
    {"name": "hann_hop22.5", "strategy": "hann", "window": 30.0, "hop": 22.5,
     "amp": "bf16", "note": "production Hann, 25 % overlap (hop 22.5)"},
    {"name": "hann_hop30", "strategy": "hann", "window": 30.0, "hop": 30.0,
     "amp": "bf16", "note": "production Hann, no overlap (hop 30)"},
    {"name": "flat_c0", "strategy": "context", "window": 30.0, "context_s": 0.0,
     "crossfade_s": 0.0, "amp": "bf16", "note": "flat no-overlap hard splice (C0 F0)"},
    {"name": "ctx_c1_f0.1", "strategy": "context", "window": 30.0, "context_s": 1.0,
     "crossfade_s": 0.1, "amp": "bf16", "note": "context-padded W30 C1, 100 ms crossfade"},
    {"name": "ctx_c1_f0", "strategy": "context", "window": 30.0, "context_s": 1.0,
     "crossfade_s": 0.0, "amp": "bf16", "note": "context-padded W30 C1, hard splice"},
    {"name": "ctx_w20_c1", "strategy": "context", "window": 20.0, "context_s": 1.0,
     "crossfade_s": 2.0, "amp": "bf16", "note": "context-padded W20 C1 F2 (lower latency)"},
    {"name": "ctx_w10_c1", "strategy": "context", "window": 10.0, "context_s": 1.0,
     "crossfade_s": 2.0, "amp": "bf16", "note": "context-padded W10 C1 F2 (streaming latency)"},
]

BY_NAME = {c["name"]: c for c in CONFIGS}


# Full-length edge windows: the first/last chunks are fed full W windows
# ([0, W] and [n - W, n]) instead of shorter clipped windows.
FULL_EDGE_CONFIGS = [
    {"name": "ctx_c0.5_full", "strategy": "context", "window": 30.0, "context_s": 0.5,
     "crossfade_s": 1.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W30 C0.5 F1, full-length edge windows"},
    {"name": "ctx_c1_full", "strategy": "context", "window": 30.0, "context_s": 1.0,
     "crossfade_s": 2.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W30 C1 F2, full-length edge windows"},
    {"name": "ctx_c2_full", "strategy": "context", "window": 30.0, "context_s": 2.0,
     "crossfade_s": 4.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W30 C2 F4, full-length edge windows"},
    {"name": "ctx_c3_full", "strategy": "context", "window": 30.0, "context_s": 3.0,
     "crossfade_s": 6.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W30 C3 F6, full-length edge windows"},
    {"name": "ctx_c5_full", "strategy": "context", "window": 30.0, "context_s": 5.0,
     "crossfade_s": 10.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W30 C5 F10, full-length edge windows"},
    {"name": "ctx_w20_c1_full", "strategy": "context", "window": 20.0, "context_s": 1.0,
     "crossfade_s": 2.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W20 C1 F2, full-length edge windows"},
    {"name": "ctx_w10_c1_full", "strategy": "context", "window": 10.0, "context_s": 1.0,
     "crossfade_s": 2.0, "full_edges": True, "amp": "bf16",
     "note": "context-padded W10 C1 F2, full-length edge windows"},
]
CONFIGS.extend(FULL_EDGE_CONFIGS)
BY_NAME = {c["name"]: c for c in CONFIGS}

# The end-to-end timing comparison: production vs the leading candidates.
E2E_CONFIGS = [BY_NAME["prod_bf16"], BY_NAME["ctx_c1_full"], BY_NAME["ctx_c2_full"],
               BY_NAME["ctx_c3_full"], BY_NAME["ctx_c5_full"], BY_NAME["ctx_w20_c1_full"]]
