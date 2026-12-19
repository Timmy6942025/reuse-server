"""Triton selective scan (Mamba-1) with channel blocking.

h_t = a_t*h_{t-1} + b_t, readout y_t = C_t . h_t
a,b: [B, L, D, N]  C: [B, L, N]  y: [B, L, D]

One program per (batch, channel-block): the state [BLOCK_D, N] lives in
registers for the whole sequence, a/b/C are read once, y written once.
Reference: mamba_ssm's CUDA kernel (measured ~13.5 ms per scan at the
48 kHz / 30 s shapes from our profile).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(a_ptr, b_ptr, c_ptr, y_ptr,
                 L, D,
                 N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    nblk = D // BLOCK_D
    batch = pid // nblk
    d0 = (pid % nblk) * BLOCK_D
    d = d0 + tl.arange(0, BLOCK_D)
    n = tl.arange(0, N)
    h = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    # int64: B*L*D*N exceeds 2^31 for long inputs (silent overflow -> bad access)
    x_base = (batch * L * D + d[:, None]).to(tl.int64) * N + n[None, :]
    c_base = (batch * L * N).to(tl.int64) + n
    y_base = (batch * L * D).to(tl.int64) + d
    for l in range(L):
        av = tl.load(a_ptr + x_base + l * D * N).to(tl.float32)      # [BLOCK_D, N]
        bv = tl.load(b_ptr + x_base + l * D * N).to(tl.float32)      # [BLOCK_D, N]
        cv = tl.load(c_ptr + c_base + l * N).to(tl.float32)          # [N]
        h = av * h + bv
        y = tl.sum(h * cv[None, :], axis=1)                          # [BLOCK_D]
        tl.store(y_ptr + y_base + l * D, y)


def triton_scan(a, b, C, BLOCK_D=64):
    B, L, D, N = a.shape
    y = torch.empty(B, L, D, device=a.device, dtype=torch.float32)
    grid = (B * (D // BLOCK_D),)
    _scan_kernel[grid](a, b, C, y, L, D, N=N, BLOCK_D=BLOCK_D, num_warps=4)
    return y


def loop_scan(a, b, C):
    """Reference (matches the model's math)."""
    B, L, D, N = a.shape
    h = torch.zeros(B, D, N, device=a.device, dtype=torch.float32)
    ys = []
    for t in range(L):
        h = a[:, t].float() * h + b[:, t].float()
        ys.append((h * C[:, t, None, :].float()).sum(-1))
    return torch.stack(ys, dim=1)


if __name__ == "__main__":
    import time

    torch.manual_seed(0)
    for (B, L, D, N) in [(2, 100, 256, 16), (481, 3000, 256, 16), (3000, 481, 256, 16)]:
        a = torch.rand(B, L, D, N, device="cuda") * 0.9 + 0.05
        b = torch.randn(B, L, D, N, device="cuda")
        C = torch.randn(B, L, N, device="cuda")
        ref = loop_scan(a, b, C)
        out = triton_scan(a, b, C)
        err = (out - ref).abs().max().item()
        tl_ms = triton_scan and None
        # timing
        for _ in range(3):
            triton_scan(a, b, C)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            triton_scan(a, b, C)
        torch.cuda.synchronize()
        tt = (time.time() - t0) / 10 * 1000
        print(f"B={B} L={L} D={D}: triton {tt:.2f} ms  err vs loop {err:.2e}", flush=True)
