# Modal serving research for RE-USE (REUSEmac)

**Date:** 2026-12-19 · **Scope:** documentation/web research only. No Modal jobs, GPU runs or installs were performed.
**Context:** `modal_app.py` runs RE-USE on Modal. Measured on L40S, 30 s windows / 25 % overlap, bf16: 10-min file in 93 s, RTF 0.151, ≈ $0.05. Pricing from `docs/server.md` and [modal.com/pricing](https://modal.com/pricing).

---

## TL;DR — recommended serving config

| Setting | Recommendation |
|---|---|
| Function type | `@app.cls` with `@modal.enter` (model loaded **once per container**, not per call) |
| GPU | `gpu="L40S"` (interactive); L4 only for cheap batch |
| Endpoint | `@modal.asgi_app()` (FastAPI) for one API with `/enhance` + `/health`; `@modal.fastapi_endpoint(method="POST")` is fine for a single route |
| Cold start | `enable_memory_snapshot=True` + `experimental_options={"enable_gpu_snapshot": True}` (GPU snapshots are **alpha**), warmup forward inside `@modal.enter(snap=True)` |
| Warm pool | `min_containers=0`, `scaledown_window=10` s (2–60 s range of tuning), `buffer_containers=1` only if bursts matter |
| Concurrency | `@modal.concurrent(max_inputs=2)` (raise to 4 only if VRAM and measurements allow) |
| Region | Do **not** pin a container region (1.15× broad / 1.75× narrow surcharge). `routing_region` near users is free. |
| Payload | Web endpoint, multipart upload of the **original compressed audio** (or at least int16), decode/encode with `ffmpeg` in the container. Raw float32 bytes (118 MB mono / 236 MB stereo) also fit the documented 4 GiB web-body limit; a Volume is only needed for very large/resumable inputs. |
| Weights | Bake into the image with `copy=True` or put them in a Volume (currently `add_local_file` copies at container start). |
| Image base | Try `nvidia/cuda:12.4.1-runtime-...` instead of `-devel` (prebuilt mamba wheels don't need `nvcc` at runtime) to shrink the image; verify before committing. |

Expected economics for 20 × 10-min files/day: **≈ $1.3/day** with scale-to-zero + GPU snapshot, versus **≈ $49/day** with `min_containers=1` (see §4).

---

## 0. Why the current app shape matters for serving

`enhance_remote` constructs `CudaEnhancer(...)` **inside the function body** (`modal_app.py:55`). Every invocation therefore re-reads the 37 MB safetensors, rebuilds the model and moves it to the GPU, even on a warm container. For serving, move that into `@modal.enter()` so it happens once per container and can be captured by a memory snapshot. The enhancer itself is stateless across calls (only `n_chunks` / `seconds_done` counters and a CUDA-graph cache), which makes concurrency feasible with a lock around shared state.

The image is heavy: CUDA **devel** base + torch + transformers + mamba wheels. Image layers are cached after the first build, but the container still has to import torch and initialize mamba/CUDA on every cold boot — exactly the work memory snapshots are designed to skip.

---

## 1. Cold-start mechanics

### How a cold start happens

A Function runs in an autoscaling pool of containers. If no warm container is available, Modal boots one. Containers boot in ~1 s, but a container is not "warm" until global-scope code (imports) and every `@modal.enter` method have run ([cold start guide](https://modal.com/docs/guide/cold-start)). For this app that means: torch import, CUDA context, mamba kernel setup/JIT, weight load, first forward.

Images are cached **per layer**; if the image definition is unchanged it is pulled from cache ([images guide](https://modal.com/docs/guide/images)). Note `add_local_file(...)` without `copy=True` adds the weights at container start rather than as an image layer, so they are fetched on every boot.

### Warm-pool knobs

All documented in the [scaling guide](https://modal.com/docs/guide/scale) and [cold start guide](https://modal.com/docs/guide/cold-start):

| Parameter | Meaning | Default |
|---|---|---|
| `scaledown_window` | Seconds of recent demand kept in mind before a container is scaled down; idle containers are **billed at full resource rates**. Range 2 s – 60 min. | 60 s |
| `min_containers` | Floor on containers kept warm even with no traffic. | 0 |
| `buffer_containers` | Extra warm containers kept **while the Function is active** (burst protection). | 0 |
| `max_containers` | Upper bound. | platform/plan limits |

The guide explicitly warns: keeping containers warm "increases the resources consumed by your Function and so introduce[s] a trade-off between cold start latencies and cost", and you "will be billed for any resources used while the container is idle (e.g., GPU reservation...)".

### Memory snapshots

From the [memory snapshots guide](https://modal.com/docs/guide/memory-snapshots):

- `enable_memory_snapshot=True` enables **CPU memory snapshots** for a Function/Cls. Deployed apps only (`modal deploy`, not `modal run`).
- **GPU container snapshotting is supported** as an alpha feature: additionally pass `experimental_options={"enable_gpu_snapshot": True}`. It captures GPU memory and CUDA state (weights, loaded kernels, captured CUDA graphs) via NVIDIA's checkpoint/restore APIs.
- Put initialization to be captured in `@modal.enter(snap=True)`. Work in a plain `@modal.enter()` runs after restore.
- Without `enable_gpu_snapshot`, GPUs are **not available** inside `snap=True`; load weights to CPU in `snap=True`, then `.to("cuda")` in a non-snap `enter`.
- Snapshots are specific to worker type; expect **2–3 snapshots per GPU type** before full coverage, so the first few invocations may be slower while snapshots are created.
- Snapshots mainly skip imports, JIT compilation and warmup. They **do not speed up model loading from storage** and "may even worsen" cold starts if weight loading dominates. Here the weights are 37 MB, so the win should come from torch import + mamba/CUDA init + first-forward JIT.
- Caveats: `torch.compile` can break snapshot creation (`TORCHINDUCTOR_COMPILE_THREADS=1` workaround); multi-GPU and non-CUDA GPU code are generally incompatible. Snapshot data is retained 30 days ([security page](https://modal.com/docs/guide/security)).
- Modal's [GPU snapshot blog](https://modal.com/blog/gpu-mem-snapshots) reports up to 10× faster cold boots (e.g. Parakeet 20 s → 2 s; vLLM 45 s → 5 s). Those are different workloads, but they show the order of magnitude.

### What this means for RE-USE

Cheapest config that keeps first-response latency low:

1. `enable_memory_snapshot=True` + `enable_gpu_snapshot=True`, model load **and one warmup window** in `@modal.enter(snap=True)`. Warmup should exercise the bf16 autocast path and the OLA window size you will actually use, so kernel selection/JIT and allocator pools are captured.
2. `min_containers=0`, `scaledown_window=10` (or 2–30 s). Snapshot restore is cheap enough that paying idle GPU time is not worth it at ~20 requests/day.
3. Only if snapshot restore turns out slow (measure it in the dashboard's Containers tab), move to `scaledown_window=120`, then to a scheduled warm window, and only then `min_containers=1`.

Fallback if GPU snapshots are too flaky: CPU snapshot with `torch` imported and weights in CPU RAM in `snap=True`, GPU move in `snap=False` (documented pattern, ~3× startup improvement in Modal's example).

---

## 2. Input/output: bytes over RPC vs Volume vs CloudBucketMount

### What we send

- 10-min mono float32 @ 48 kHz = 118 MB; stereo = 236 MB. Output is the same size.
- Current app: decode on the Mac, pass raw bytes through the RPC, encode on the Mac.

### How Modal moves payloads

- Function arguments/results **≤ 2 MiB** are stored inline in Modal's metadata store; **larger payloads go to object storage** ([passing local data](https://modal.com/docs/guide/local-data)). The client uploads the blob and sends the blob ID ([engineering blog](https://modal.com/blog/bringing-serverless-functions-closer-to-the-speed-of-wire)). This is how a 118–236 MB `bytes` argument normally travels.
- The documented **gRPC message limit is 100 MB** ([troubleshooting](https://modal.com/docs/guide/troubleshooting)); `413 Content Too Large` means you hit it. Because >2 MiB arguments are offloaded, the 100 MB cap mainly bites on inline data (e.g. large objects in global scope). Do not rely on undocumented behaviour for 236 MB: test a real call, or use the web endpoint.
- Inputs/outputs > 2 MiB are uploaded to object storage in **us-east** even when `routing_region` is elsewhere ([region selection](https://modal.com/docs/guide/region-selection)).
- **Web Functions** have a documented request-body limit of **4 GiB** and unlimited response bodies ([web functions](https://modal.com/docs/guide/webhooks)); WebSocket messages are capped at 2 MiB each. This is the documented large-payload path.
- **Volumes** are a distributed filesystem: client upload via `volume.batch_upload()` / `modal volume put`, container reads the path; up to 2.5 GB/s in-container ([volumes guide](https://modal.com/docs/guide/volumes)).
- **CloudBucketMount** mounts S3/R2/GCS via Mountpoint-S3; optimized for sequential reads, no append/seek-write ([cloud bucket mounts](https://modal.com/docs/guide/cloud-bucket-mounts)).

### Is the transfer billed as egress?

From the [network egress billing guide](https://modal.com/docs/guide/network-egress-billing) (effective 2026-10-01):

- Egress = **outbound** traffic measured from your Modal tasks: bytes sent through a container's network interface, container-to-container private traffic, and **uploads through Cloud Bucket Mounts**.
- **Reads/writes to Modal Volumes are not network egress.**
- Starter includes **1 TiB/month**; beyond that $0.04/GiB.

Applied to us:

- Uploading the input from the client is **ingress**, not egress.
- Sending the output back from the container can be metered as egress, but 20 files/day × 118 MB ≈ **66 GiB/month** mono (≈ 132 GiB stereo) is ~6–13 % of the 1 TiB allowance → **$0**.
- A Volume staging path produces **no egress charges** at all (and 1 TiB of Volume storage is included), but adds upload/download steps and lifecycle code.
- CloudBucketMount uploads would count as egress; only use it if the audio already lives in a bucket.

### Comparison

| Strategy | Payload ceiling | Cost at 118–236 MB/req | Latency | Complexity |
|---|---|---|---|---|
| `bytes` over RPC (today) | >2 MiB via object storage; documented gRPC cap 100 MB | no egress charge at this volume | +1 blob upload/download hop in us-east | **lowest** |
| Web endpoint body (multipart / octet-stream) | **4 GiB** documented | no egress charge at this volume | streamed to container; no blob hop | low (new endpoint) |
| `modal.Volume` | file-size limited by disk | storage $0.09/GiB/mo (1 TiB free), **no egress** | two-step: upload then call | medium (lifecycle, commits/reloads) |
| `CloudBucketMount` | bucket-sized | **uploads are egress**; storage on your bucket | direct mount reads | medium-high (credentials) |

### Recommendation

1. **v1:** expose the enhancer as a web endpoint and keep passing bytes, but shrink them: send the **original compressed audio** (a 10-min sermon is ~5–10 MB as opus/mp3) and decode with `ffmpeg` in the container (already installed), returning FLAC/WAV (or opus). This also kills most of the client upload wait (118 MB at 20 Mbps ≈ 47 s).
2. If the client must send raw float32: 118 MB mono / 236 MB stereo are fine on the web path (4 GiB limit). Avoid base64-in-JSON (33 % inflation); use `application/octet-stream` or multipart.
3. Use a **Volume** only for very large or resumable inputs (hours of audio), or when the caller cannot hold the file in memory. Use **CloudBucketMount** only if audio already lives in S3/R2/GCS.
4. Privacy note: Function inputs/outputs are retained up to 7 days ([security](https://modal.com/docs/guide/security)); Volume files persist until deleted. Relevant for sermon audio.

---

## 3. Web serving and concurrency

### Endpoint type

- `@modal.fastapi_endpoint()` (formerly `web_endpoint`) wraps the function in a FastAPI app; supports query/body params and `method="POST"` ([web functions](https://modal.com/docs/guide/webhooks)).
- `@modal.asgi_app()` serves a full FastAPI/Starlette app from a function that returns it; `@modal.wsgi_app()` for Flask/Django; `@modal.web_server(port)` for anything speaking HTTP on a port.
- Web Functions are ordinary Modal Functions: they cold-start, scale, and honor `min_containers` / `scaledown_window` / GPU settings. For binary audio in and out, `@modal.asgi_app` with FastAPI `Request`/`UploadFile`/`Response` is the most flexible.

### Concurrency defaults

By default **one input per container** ([input concurrency](https://modal.com/docs/guide/concurrent-inputs)). `@modal.concurrent(max_inputs=N, target_inputs=M)` lets one container process N inputs at once:

- synchronous Functions → separate **threads** (implementation must be thread-safe),
- async Functions → **asyncio tasks** on one thread (must not block the event loop),
- for ASGI apps, `@modal.concurrent` is what allows multiple HTTP requests per container (the docs' FastAPI example uses `max_inputs=100`).

Autoscaling still adds containers when demand exceeds `max_inputs`. Default per-Function rate limit is 200 req/s (2,000 workspace-wide).

### Would concurrency help here?

Partly. The measurements in `docs/server.md` say the workload is **not GPU-saturated**: RTF is flat from L40S to H100, and batching 1/2/4 windows gives 693/722/919 ms per window (state-bound; no throughput gain from batching). So:

- Several concurrent requests on one L40S will mostly **time-slice the GPU**, not double throughput; each request gets slower.
- It still helps by overlapping CPU-side STFT, payload transfer and Python overhead with another request's GPU work, and by avoiding a second container's cold start for a second user.
- VRAM is the real constraint: each in-flight 30 s window holds Mamba intermediates (60 s windows already OOM on 48 GB). Start with `max_inputs=2`, watch OOM, raise only if memory allows.
- Use **sync `def` FastAPI endpoints** (FastAPI runs them in a threadpool) or `await run_in_threadpool(...)`; a blocking GPU call inside an `async def` endpoint serializes everything on the event loop. Guard the enhancer's shared counters with a lock.

---

## 4. Cost model

### Assumptions

- 20 files/day, 10 min each = 200 audio-min/day.
- RTF 0.151 on L40S → 90.6 s GPU per file; +4 s overhead → **95 s per request**.
- Cold start: **8 s assumed with GPU snapshot** (alpha; must be measured), **60 s assumed without** (torch import + mamba JIT + CUDA init on this image; also unmeasured).
- Requests are spread out (avg. 72 min apart), so the scaledown window is paid after each request; bursts would collapse that idle time.
- Idle warm time and container startup are billed at the full GPU rate.
- CPU/RAM estimate for a warm GPU container: 0.125 cores (default request) + ~8 GiB actual memory (rough). CPU $0.04716/core/h, RAM $0.007992/GiB/h → ≈ $0.0698/h, only ~4 % of the L40S price.
- L40S $1.9908/h = $0.000553/s. No container-region pinning (would add 1.15×–1.75×).

### $/day

| Config | GPU-seconds/day | GPU $/day | CPU+RAM $/day | **Total $/day** | **$ / 30 days** | First-response latency |
|---|---|---|---|---|---|---|
| Scale-to-zero, `scaledown_window=2`, GPU snapshot | 2,100 | 1.16 | 0.04 | **1.20** | 36 | + ~8 s cold start |
| Scale-to-zero, `scaledown_window=10`, GPU snapshot | 2,260 | 1.25 | 0.04 | **1.29** | 39 | + ~8 s |
| Scale-to-zero, `scaledown_window=60` (default), GPU snapshot | 3,260 | 1.80 | 0.06 | **1.87** | 56 | + ~8 s |
| Scale-to-zero, `scaledown_window=120`, GPU snapshot | 4,460 | 2.47 | 0.09 | **2.55** | 77 | + ~8 s |
| Scale-to-zero, `scaledown_window=60`, **no snapshot** | 4,300 | 2.38 | 0.08 | **2.46** | 74 | + ~60 s |
| Scheduled warm window, 8 h/day (`min_containers=1` inside) | 28,800 | 15.93 | 0.56 | **16.49** | 495 | warm inside window |
| `min_containers=1` 24/7 | 86,400 | 47.78 | 1.68 | **49.46** | 1,484 | always warm |

### Reading the table

- Processing alone costs ≈ $1.05/day (20 × 95 s × $0.000553); everything else in the scale-to-zero rows is idle + cold-start overhead.
- **`min_containers=1` costs ~20–40× the scale-to-zero path** at this workload, and ~97 % of that is idle GPU.
- **Break-even for keeping a container warm** = $1.9908/h ÷ cold-start cost. At 8 s cold start ($0.0044) that is **~450 requests/hour**; even at 60 s cold start it is ~60/hour. At 20 requests/**day** warm pools never win on cost.
- A scheduled warm window only makes sense if traffic is concentrated in known hours. If the 20 files are spread over the day, an 8 h window covers ~⅓ of them and you still pay cold starts for the rest.
- $30/month Starter credits cover ≈ 83 % of the `scaledown_window=10` row (processing alone is ≈ $32/month), but only ~2 % of `min_containers=1`.
- If all 20 files arrive in one burst, idle time collapses and every scale-to-zero row converges to ≈ $1.15/day.

---

## 5. Recommended config (sketch)

```python
import modal

app = modal.App("reusemac-server")

image = (
    # consider nvidia/cuda:12.4.1-runtime-ubuntu22.04 -- verify first
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg")
    # ... torch / mamba wheels / transformers exactly as today ...
    .add_local_python_source("reusemac")
    .add_local_file("weights/model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file("weights/config.json", remote_path="/root/weights/config.json", copy=True)
)


@app.cls(
    image=image,
    gpu="L40S",
    timeout=1800,
    scaledown_window=10,            # 2-30 s is right when snapshot restore is fast
    min_containers=0,               # scale to zero; no traffic -> no GPU bill
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},  # alpha
)
@modal.concurrent(max_inputs=2)     # VRAM-bound; measure before raising
class Enhancer:
    @modal.enter(snap=True)          # captured in the memory snapshot
    def load(self):
        import numpy as np
        from reusemac.backends_cuda import CudaEnhancer

        self.enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16")
        warm = (np.random.randn(48000 * 12) * 0.1).astype(np.float32)
        self.enh(warm, 48000)        # JIT kernels, allocator pools, bf16 path

    @modal.asgi_app()
    def api(self):
        from fastapi import FastAPI, File, Response, UploadFile

        web = FastAPI()

        @web.post("/enhance")
        def enhance(file: UploadFile = File(...)) -> Response:
            # sync def: FastAPI runs it in a threadpool, so the GPU call
            # does not block the ASGI event loop
            raw, sr = decode_to_float32(file, target_sr=48000)   # ffmpeg in-container
            out = self.enh(raw, sr)                              # OLA over windows
            return Response(encode_flac(out, sr), media_type="audio/flac")

        @web.get("/health")
        def health():
            return {"ok": True}

        return web
```

Deploy with `modal deploy` (memory snapshots are only created for deployed apps). First few invocations create snapshots for each worker/GPU type; check the dashboard's Containers tab for the snapshot icons.

---

## 6. What to measure next (when a GPU budget is available)

1. Cold start **with and without** GPU snapshot: time from request to first window processed, plus wall time for a 10-min file. The 8 s / 60 s figures above are assumptions.
2. Whether the 118 MB `bytes` RPC call works or trips `413` (then use the web endpoint).
3. `@modal.concurrent(max_inputs=2)` VRAM headroom and per-request slowdown on L40S.
4. Actual container RAM (dashboard) to firm up the CPU/RAM line in the cost model.
5. Snapshot compatibility with the mamba wheels / CUDA 12.4 base (alpha feature; expect some iteration).

---

## Sources

- [Cold start performance](https://modal.com/docs/guide/cold-start)
- [Scaling out (`min_containers`, `buffer_containers`, `scaledown_window`)](https://modal.com/docs/guide/scale)
- [Memory snapshots (CPU + GPU, alpha)](https://modal.com/docs/guide/memory-snapshots)
- [Blog: GPU Memory Snapshots](https://modal.com/blog/gpu-mem-snapshots)
- [Images and image caching](https://modal.com/docs/guide/images)
- [Container lifecycle hooks (`@modal.enter`)](https://modal.com/docs/guide/lifecycle-functions)
- [Web Functions](https://modal.com/docs/guide/webhooks)
- [Input concurrency (`@modal.concurrent`)](https://modal.com/docs/guide/concurrent-inputs)
- [Volumes](https://modal.com/docs/guide/volumes)
- [Cloud bucket mounts](https://modal.com/docs/guide/cloud-bucket-mounts)
- [Network egress billing](https://modal.com/docs/guide/network-egress-billing)
- [Passing local data (2 MiB inline threshold)](https://modal.com/docs/guide/local-data)
- [Region selection (routing, region multipliers)](https://modal.com/docs/guide/region-selection)
- [Troubleshooting (100 MB gRPC limit)](https://modal.com/docs/guide/troubleshooting)
- [Function invocation methods](https://modal.com/docs/guide/function-invocation-methods)
- [Configuring CPU, memory and disk](https://modal.com/docs/guide/resources)
- [Blog: Bringing serverless functions closer to the speed of wire](https://modal.com/blog/bringing-serverless-functions-closer-to-the-speed-of-wire)
- [Security and data retention](https://modal.com/docs/guide/security)
- [Pricing](https://modal.com/pricing)
