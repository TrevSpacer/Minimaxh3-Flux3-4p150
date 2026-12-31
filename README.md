# Minimaxh3-Flux3-4p150 — Unified 4× Tenstorrent Blackhole P150 K4 Mesh Engine (MiniMax H3 Video + MiniMax H3 Image 16-Ref 4–16 MP + Co-Resident FLUX 3 + 9B EAGLE-2 MTP PUP)

**Created by [TrevSpacer](https://github.com/TrevSpacer)** · Licensed under [Apache-2.0](LICENSE) · Target Hardware: **4× Tenstorrent Blackhole P150 K4 Complete-Graph Ring (`MeshShape(1, 4)`, `FABRIC_1D_RING`, `num_links=2`, `150 W` stock TDP)**

**Live Links:** [GitHub `v1.21.0`](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150) · [Hugging Face (`tt-model-catalog`)](https://huggingface.co/TrevSpacer/Minimaxh3-Flux3-4p150) · [2×–3× P150 Repo (`tt-minimax-h3-3p150`)](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · [1× P150 FLUX 3 Repo (`tt-flux3-1p150`)](https://github.com/TrevSpacer/tt-flux3-1p150)

Run **TWO cleanly selectable unified 4× P150 stacks on ONE `MeshDevice(1, 4)`** (switchable via [`scripts/h3-stack.sh`](scripts/h3-stack.sh)) — with **zero weight reloads within a stack**, **`10.12–11.06 GiB/card` FREE DRAM**, **`0` `allocator.cpp:142` warnings**, **zero wheel rebuilds**, and **zero edits to upstream `tt_dit`** on stock `ttnn==0.81.1` + `tt-metal v0.81.1`:

- **NEW in `v1.21.0` — Standalone 2K Video Upscalers (`SeedVR2-7B` Waves 1–8 + Zero-Stop `TT-USDU-Video`), Runtime LoRA Hot-Swap (`<0.8 s`, `0 MiB` Card DRAM, `0 B` NVMe) + 17 LoRA C++ L1 Kernels + `DP=4` VAE Prep, All-Model Queue Tracking & Floor 20 85-Refinement Sweep:** Published the complete 4× P150 `SeedVR2-7B` Hero 2K upscaler (`h3_seedvr2_{api,job,kernels,tp4,vae_fast}.py`, `h3_upscale.py`: `73.0 s` card `73f`, `0.37 s` `host_meta.safetensors`, `0.85–1.26 s` `ema_vae.safetensors`, `0.4 ms` 0-host-RAM 33-carry prealloc, decode-overlapped `qwen3vl` pre-warm, `<24 GiB` 15-min streaming, `PSNR=41.46 dB`, `PCC64=0.99937`) and zero-stop resident `TT-USDU-Video` Fast 2K (`video_usdu.py`: `46.0–54.2 s` `73f`, `cfg=1.0`, `steps=5 res_2m`, exact `-15.97 LUFS` `32 kHz`, templates `11..15`); added chunked 4-block runtime LoRA hot-swap (`h18_lora_merge.py`, `h6_stack_fast.py`, `h6_server_fast.py`: `<3 GiB` transient RSS, 3-slot RAM LRU, `0 MiB` extra card DRAM, `0 B` NVMe bloat, `GET/HEAD /v1/loras` `TORCH_MAPS=0`, live ComfyUI `lora_name` COMBO dropdowns across all 12 video templates), `DP=4` VAE dataset prep (`h3_lora_data.py`: `2.65 s` `F=5` [`270×`], `0.178 s` `F=1` [`4,016×`]), 17 fused Blackhole C++ L1 LoRA kernels (`h3_lora_kernels.py`), all-model queue tracking (`tt_card_run.py`, `h3_queue_scheduler.py`), and Floor 20 HTTP/framing/`HEAD`-parity/scheduler/cache/gate hardening (`385/385` Python pytest + Rust `clippy -D warnings` + `9/9` `cargo test` PASS).
- **`v1.19.0` — Fused L1 `pristine`/`pristine_hifi4`/`pristine_bf16_hifi4` Kernels, `54.02 dB` `HiFi4+BF16-act` 24L Image VAE, Multi-Tenant Fair Scheduler & Floor 18 50-Item Polish:** Added `FUSED_PIN_DB_TILES_BF16_DEST_REUSE = 152` BF16 L1-pinning (`<= 1,541,248 B`), canonical `cap_hifi4_mm_cfg()` FP32 `DST` guard, and silicon-swept bit-exact (`max_diff=0.000000`) TP=4 `HiFi4` matmul blockings across DiT (`QKV=(8,8,8,4,1)`, `OUT=(8,6,8,2,2)`, `FC1/FC2=(8,8,8,1,4)`, `-47.3 ms/eval`) and 24L Image VAE (`QKV/OUT=(8,8,8,2,2)` `-8.5%`, `FF1=(4,8,8,2,2)`); lifted `24L Image VAE` to **`54.02 dB` (`+6.06 dB`, `0.250 px` mean err, `0 B` extra DRAM)** and warm Image `:8199` to **`2.46–2.56 s` (`4 MP`, `+4.41 dB`, exact FP32 shadow depth `p50=44.85`) / `11.34 s` (`16 MP 4K`)**; added co-resident `pristine_hifi4` (`33.65 dB`, `0 B` extra DRAM, `3.4 ms` RPC switch, `62.79 s` `73f 10st` / `112.66 s` `16st` with `+11%..+18%` FG/BG optical depth) and Mode B `pristine_bf16` (`2.57×`) / `pristine_bf16_hifi4` (`35.31 dB`, `1.79×`); shipped hardened N-tenant `h3_queue_scheduler.py` + `comfyui/tt_minimax_h3/queue_gate.py` (strict fair-turn alternation, Rush 3:1 interleave, cross-service `mode==all` holds, bounded persistent WAL SQLite archive), `7/7` warmed shapes (`14.98 s` cold boot), `2048×1120` preset & `18/20` updated templates, unified precision telemetry, **`9/9` `--h3-family-gate` PASS**, and `/saudit` `10/10` hardening.
- **`v1.14.0` — Floor 13 MiniMax-H3 Latency, Live-Fix, Ergonomics & ComfyUI Host Memory Sweep:** Retained Qwen3-VL prefix KV up to `16,384` tokens (`H3_QWEN_PREFIX_KV_RETAIN_MAX`, `5,500 MiB/card` DRAM floor, heavy-Video `s_in >= 50,000` `max_retain_len=2048` eviction) + `allow_neg_trace=False` on Image PDD -> **`16-Ref @ 4 MP` prompt-only edit `qwen_s` drops `3.84–4.47 -> 0.134–0.137 s` (`28.6–32.5×`)**, `total_s` `20.36 -> 16.38 s`, `cond` `PRE max_abs=0.0 / ALL PCC=0.999997–1.000000`, `B1 -> B2 (S=111,535) -> 16-Ref 4K -> B2` `0` OOM / `0` `allocator.cpp:142`; added opt-in `H3_VAE_WEIGHTS=skip` scoped in `TTMiniMaxH3StackLoader` (with automatic encoder hydration fallback), skipping `548` Video VAE tensors (`~9.68 GiB` FP32 in `0.034 s`) and cutting ComfyUI host RSS **`13.61 -> 4.56 GiB` (`-9.05 GiB`)**; eliminated empty-body `200`/`204` ComfyUI cancel warnings (`h3_video_api.py`), migrated all ComfyUI HTTP calls to `/api/*` (`0` `DEPRECATION WARNING`s), and switched `_open_vae_shm_view` to `mmap.ACCESS_COPY` (`0` `not writable` warnings); added optional `quality_gate_retries` (`0..3`, default `0`) on `TTMiniMaxH3CinemaSampler`, shot-to-shot `TTMiniMaxH3ExtractFrame` node, optional `:8199` `output_format` (`png` default / `webp` `9.88×` smaller / `jpeg` `7.80×` smaller) + strict `output_quality`, **`8/8` `--h3-family-gate` PASS (`143.69 s`)**, and `/saudit` `VULN-1` red-first fix.
- **`v1.13.0` — Idle-Guarded `h3image <-> flux3` Stack Switch on `:8197`, Zero-Edit ComfyUI Auto-Switch & `h3-stack.sh lock/unlock`:** Added `GET /stack` (also mirrored in `/metrics`) and idle-guarded `POST /stack` (`{"stack": "h3image" | "flux3"}`) on `h3_video_api.py` (`:8197`) with strict allowlist (`400`), operator lock enforcement (`423`, fail-closed on symlink/corrupt lock), anti-thrash cooldown (`429`, `H3_STACK_SWITCH_COOLDOWN_S=60`), active-render refusal across `:8188`/`:8197`/`:8199` (`409`, fail-closed on non-refused `:8199` probe errors), and a loopback-gated `0600` owner-token sole-running-prompt self-exemption (`X-H3-Owner-Token`); added atomic `O_NOFOLLOW` `scripts/h3-stack.sh lock [reason]` / `unlock` + `:8199/health` idle gate; added zero-edit local `:8199` preflight auto-switch in `TTMiniMaxH3ImageGenerate` (and `tt_flux3_ultra` `TTFlux3Generate`/`TTFlux3UpsamplePrompt`) plus explicit `TTMiniMaxH3StackSwitch` (`OUTPUT_NODE = True`), hardened `/saudit` `VULN-1..2` red-first, and verified full live `h3image -> flux3 -> h3image` + video round-trip on 4× P150 K4.
- **`v1.12.0` — Floor 12 MiniMax-H3 Hardening, Latency & Polish Sweep (30 Verified Refinements): Passive Sysfs PCIe/AER/Fan Guardrails, Post-Restart `img_ref`/`ref_aud` NVMe Caching (`577×` `ref_enc`, `max_abs=0`), Lossless Rust PNG `tEXt` Provenance, Bounded Serial Image Dispatcher, `--warmup-extended` & `8/8` Gate (`133.87 s`):** Added 100% passive sysfs PCIe link-speed/width, AER & fan RPM telemetry (`collect_passive_pcie_telemetry`) in `:8197/:8199/metrics`, `scripts/h3-stack.sh status --deep`, and `h3_golden_compare.py --h3-family-gate` `hw_safety` (fails on `< 16.0 GT/s`, `< x16`, or `aer_nonfatal > 0`); backed `MiniMax-H3-Image` per-ref LRU (`img_ref`) and `ref2va` audio ref cache (`ref_aud`) with opt-in `NvmeTensorDiskCache` (**post-restart `16-Ref @ 4 MP` hits `16/16` in `0.0046 s` [`577×`], byte-exact `max_abs_rgb_diff=0`**), deferred PNG encoding on `quality_gate` retries, removed redundant host `.clone()`/`.copy()`, parallelized multi-ref/batch decode, reused persistent `h7_vae_enc_fast._prep_pool`, and added per-namespace NVMe byte caps (`8 GiB` `qwen_vit` / `2 GiB` others) + `h3-stack.sh cache [--prune-stale]`; hardened HTTP/concurrency (`_AsyncJobStore.cancel` terminal-state fix, `SIGTERM` drain + `O_NOFOLLOW` orphan sweep, `HTTP/1.1` + disconnect/timeout guards, bounded serial `h3-img-dispatcher`, strict non-bool int & `urlsplit` validation); added `0 ms`-delta lossless Rust `h3_fast_media` PNG `tEXt` metadata (`cargo clippy --all-targets -- -D warnings` clean), `ref_max_short_edge` on `TTMiniMaxH3ImageGenerate`, OpenAI `GET /v1/models` (`:8199`) + `GET /capabilities` (`:8197`), `--warmup-extended` (`10,049.4 MiB/card` free DRAM, `0` `allocator.cpp:142`), live `h6.sock stats` RPC, `h3-stack.sh verify-deploy` / `clean-tmp`, directory batch-scan `--json` on `h3_frame_gate.py`/`h3_audio_gate.py`, permanent 16-template workflow schema validator, **`8/8` `--h3-family-gate` PASS (`133.87 s`)**, and `/saudit` `VULN-1..3`.
- **`v1.11.0` — Floor 11 MiniMax-H3 Refinement: Per-Ref `16-Ref 4 MP` BLAKE2b Cache (`17.42 s` Prompt-Edit / `0.0001 s` VAE Enc), Opt-In `0o700` NVMe Ref/ViT Cache (`9.3×` Post-Restart `ref2va`), Sub-0.6 s Symmetric Hot-Swap (`0.571 s`), Live `:8199` Async `ProgressBar`/Cancel & `/metrics`:** Re-keyed `MiniMaxH3ImageEngine._ref_latent_lru` per individual reference `(blake2b_raw_bytes, target_w, target_h)` + Qwen `_vit_media_cache` key pass-through (**`16-Ref @ 4 MP` prompt edits hit `16/16` in `0.0001 s` VAE enc / `17.42 s` total; 1-ref swap hits `15/16` in `0.161 s` [`12.3×`] / `18.61 s` total; bit-exact `max_abs=0` warm `14.25 s`**); fixed ComfyUI `0.50.0` `NODE_CLASS_MAPPINGS` path-keyed patching (`h3_3card_nodes.py`), added pre-faulted ping-pong H2D/D2H (`h7_vae_enc_fast.py`), and added opt-in `0o700` `dir_fd`/`O_NOFOLLOW` zero-pickle `NvmeTensorDiskCache` (`H3_REF_NVME_CACHE=1`, cutting post-restart `141f` 3-video `ref2va` positive conditioning **`51.14 → 5.50 s` [`9.3×`]**, total **`236.71 → 161.39 s`**, `max_abs=0, PCC=1.00000000`); added preemptible post-ready `materialize_alt_ckpt_bundles` (`4.02 s` bg at `PRIO_WARMUP=10`, `0 s` added to `22.38 s` boot, `0.0 MiB` DRAM loss) eliminating the `+0.52 s` mmap fault so first post-boot swaps hit **`0.571 s` (`fl2va → ref2va`) / `0.596 s` (`ref2va → fl2va`)** while silicon A/B proved `4352 B` fabric packets beat `8192 B` across all 3 workloads (`+0.34–1.25%`); added bounded `/v1/images/jobs*` async step `ProgressBar`, clean mid-step cancel (`+0.0 MiB` DRAM delta, `410 GONE`), and overlapped Rust PNG encoding (`png_overlapped=True`) wired into `TTMiniMaxH3ImageGenerate` with `404` fallback; added read-only passive `/metrics` on `:8197`/`:8199` + `h3-stack.sh status --deep` (zero `tt-smi`), verified 3-way multi-user contention targeted cancel (`0.450 s`, `0` leaks, uninterrupted owner PASS), upgraded `h3_golden_compare.py --h3-family-gate` to **`7/7` PASS (`127.13 s`)**, and fixed `/saudit` `VULN-1..3` red-first.
- **`v1.10.0` — Floor 10 Lossless UX & Cold-Start Refinements: Remote Live `ProgressBar` + `0.26 s` Cancel, `0.19 s` NVMe `--alt-ckpt` Preload (`22.23 s` Boot), Full `9p+3v+3a` Remote + `n=1..4` Image Batch & Background `ProgramCache` Warmup:** Added pure-stdlib RFC 6455 WebSocket progress streaming (`_ComfyWsProgressMonitor`), targeted prompt-only cancellation (`_cancel_comfy_prompt`), and bounded async `/jobs` endpoints (`/jobs`, `/jobs/<id>`, `/jobs/<id>/result`, `/jobs/<id>/cancel`, preserving `POST /generate`) in `h3_video_api.py`, wired into `TTMiniMaxH3GenerateRemote` for live ComfyUI step progress + **`0.26 s`** safe mid-render cancel (`0` leaked temps); loaded `--alt-ckpt` host bundles straight from NVMe pre-tilized flatbuffers (`ttnn.load_tensor(..., device=None)` -> **`0.19 s` / `2.64 s` preload vs `34.68 s` [`13.1×`]**, slashing full `--alt-ckpt` service boot **`65.31 s -> 22.23 s` [`2.94×`]** with `0.59–1.12 s` immediate DMA hot-swaps and `0.0 MiB` DRAM loss); expanded `TTMiniMaxH3GenerateRemote` to full **`9p+3v+3a`** (`ref_image_1..9`, `ref_video_1..3`, `ref_audio_1..3`), added OpenAI-compatible `n=1..4` sequential seed sweep on `:8199` & `batch_count=1..4` on `TTMiniMaxH3ImageGenerate` + all 8 Image templates (**`4 MP n=2` `3.60 s` [`1.80 s/img`]**, `1-Ref 4 MP n=2` `6.66 s`, plus remote Image templates `08..11`); and added non-blocking post-ready `--warmup-h3-shapes` (`PRIO_WARMUP=10`, hydrating `img_2048_4mp` `1.14 s`, `img_16ref_4mp` `2.54 s`, `vid_fl2va_141f` `5.40 s` = `9.09 s` background, `10,449 MiB/card` free DRAM, `0 s` added to boot), plus `/saudit` hardening (`VULN-1..2` coalesced HTTP-101 WS frames & warmup `_ctx_cache`/Mode B offload safety).
- **`v1.9.0` — Floor 9 MiniMax-H3 Refinement: `16-Ref @ 4 MP` Hero (`15.88 s`), Sub-1s `fl2va <-> ref2va` DMA Hot-Swap, `5.28×` NVMe Flatbuffer Cold Boot & Production UX:** Cut 100%-`HiFi2` `MiniMax-H3-Image` `16-Ref @ 4 MP` (`2048×2048`) to **`15.88 s` warm / `28.62 s` cold** (`2.53×`/`2.98×` vs `40.21/85.34 s`), `2560×1600` to **`21.52 s`**, `2688×1536` to **`19.88 s`**, ComfyUI `WF07` to **`18.86 s`** (`2.31×`), and `16-Ref @ 4096×4096` to **`36.16 s`** via `1 MP` area-preserving ref scaling (`size_within_area(..., 1024×1024)`, `S 62,265 -> 33,217`), `/4`-aligned `group=4` sparse routing (`K=80/64`, all 16 refs protected, `p16 <= 1.14, p8 <= 1.30`, zero Bug #6 dots at `3×` zoom), single-pass parallel ref LRU, and Rust/parallel PNG encoding; added zero-restart in-place **`switch_ckpt` PCIe DMA hot-swap** (`h6_stack_fast.py` / `h6_server_fast.py` / `TTMiniMaxH3StackLoader` + `--alt-ckpt` preload: **`0.55–0.63 s` swaps**, `max_abs=0.000000, PCC=1.0000000` vs cold-booted `fl2va` & `ref2va`, `0.0 MiB` DRAM loss, 6-step co-residency torture `0` restarts); added security-hardened NVMe pre-tilized flatbuffer weight cache (`h3_weight_cache.py`, `0o700`, `O_NOFOLLOW`, zero pickle) cutting cold service boot **`106.2 s -> 20.1–29.8 s`** (`3.56–5.28×`); exposed `cfg_audio_override` (`-1.0` default = tier `2.5`) + `audio_mode` (`inherit`/`apg`/`cfg`), pure-NumPy ITU-R BS.1770-4 `-16 LUFS` loudness normalization (`0.02–0.08 LU` vs `ffmpeg ebur128`, `-1 dBTP` peak ceiling), `ProgressBar` + clean mid-render ComfyUI `/interrupt` cancellation (`1.00 s` drain, `0` temp leaks), permanent 1-command `h3_golden_compare.py --h3-family-gate` (`5/5` PASS), and `/saudit` hardening (`VULN-1..3`).
- **`v1.8.0` — Floor 8 Audio/Video Forensic Fixes, Permanent Audio Gate, `pristine_bf16` Auto-`ram_swap` & ComfyUI `0.50` Workflow Modernization:** Eliminated sparse audio attention starvation via Dense Audio Q-Chunks inside `sparse_sdpa_hifi2` (`H3_SPARSE_DENSE_AUDIO_Q=1`, `0 B` extra L1/DRAM, `~0.5 s` wall -> `A3_music` vs `pristine` `AUD PCC 0.865 -> 0.949`, `SI-SDR -1.92 -> +4.18 dB`, wide stereo restored `corr 0.826 -> 0.561`) + `ref_audio` 4-chunk force-all; fixed the dead 3D `TTMiniMaxH3AVGuider` `x.ndim == 2 -> 3` bug (`comfy.utils.pack_latents` returns `[B, 1, N]`) and locked **`DEFAULT_CFG_AUDIO = 2.5` (APG)** (`0 ms` extra DiT compute); verified BigVGAN Audio VAE CPU fast-path bit-exactness (`1.723 vs 2.257 s`, `max_abs=1.281e-06`, `SNR=124.34 dB`, `PCC=1.000000000`, `32000 Hz` stereo) and upgraded `stream-remux-av` AAC to **`256 kbps`** (`avdiff=0.000 s` across `141f`/`243f`); added permanent `h3_audio_gate.py` wired into `TTMiniMaxH3QualityGate` (with temp-stream leak cleanup) & `:8197` + `SPEECH_CUE_RE`/`MUSIC_CUE_RE` remote prompt fix; fixed `pristine_bf16` + co-resident `--image-ckpt` DRAM OOM via `_resolve_image_coresidency` auto-`ram_swap` (`11.14 GiB/card` free on both `fl2va` & `ref2va` Gold Masters); modernized all ComfyUI `0.50` workflows (`TTMiniMaxH3DecodeAV -> TTMiniMaxH3QualityGate -> CreateVideo -> SaveVideo`, 0-based `MiniMaxH3ReferenceToVideo` Autogrow keys) + `/saudit` hardening (`VULN-1..4` NaN/Inf/bool, corrupt PCM, C++ `active_k <= 1024u` L1 bound, 1D/empty ref-audio guards).
- **`v1.7.0` — Floor 7 Polish, Co-Residency DRAM Stability, `1.03 s` Warm 2.3 MP Image, Live Auto-Gate & Golden Harness:** Row-budgeted SP CCL LRU (`180k` rows) + symmetric cross-engine eviction (`evict_large_ccl_bufs`) eliminates `ref2va B1 -> B2 -> 16-Ref 4K -> B2` DRAM OOMs (`0` OOM, `0` `allocator.cpp:142` warnings, `<= 73.6 °C`, `0 UE`, `0` temp leaks); cached `txt_refined` in `_qwen_encode_lru` cuts warm native `2048×1120` `MiniMax-H3-Image` to **`1.032 s`** eng (`1.061 s` HTTP, `refiner_s=0.000 s`) + adaptive ref-VAE short-edge (`2048px` 1–4 refs / `1024px` 5–16 refs) + opt-in `:8199` `quality_gate`; live default-on auto-quality-gate (`>=39f`, up to 3 deterministic seed retries, venv subprocess fallback) + automatic native `<Picture 1>` multimodal schema formatting in `h3_video_api.py`; new ComfyUI `TTMiniMaxH3QualityGate` node + permanent 6-scene golden regression harness `h3_golden_compare.py` (`6/6` `141f` PASS `47.80–48.98 s`, `243f` exact parity) + `/saudit` hardening (`bool`/OOM/tensor guards).
- **`v1.6.0` — `Fast-48s Pristine` Default Tier (`shift_video=8.0`, APG `[0.75, 0.96] stride=1`), Lossless VAE `FF2` Win & `/saudit` Hardening:** Upgraded the default video sampler tier to **`fast48_pristine`** (`10st beta57 res_2m eta=0.25 bongmath=True, shift_video=8.0, APG [0.75, 0.96] stride=1, NegFF=YES, veryfast CRF 14`, `17` evals = **`47.9–49.9 s`** `fl2va 141f` passing `6/6` scenes on `s7919` & `s1001`, `186 s` `243f` `3/3`, **`87.0 s`** `ref2va` B1 FULL PASS, **`132.8 s`** `ref2va` B2 `9p+3v+3a` MAX-LOAD, `0%` clay, `3×` nearest-neighbor pixel-zoom verified with zero texture boiling or dot patterns; per-tier `shift_video` enforced inside `TTMiniMaxH3CinemaSampler` so `12st`/`16st` tiers keep `12.0`); added `smart12_cinema`, lossless 36L Video VAE `FF2 (8,8,8,2,4)` (`-2.3 ms/wave`, `PCC=1.000000`), `_detach_active_route_cache()` preserving `_sig`-keyed `_route_caches` across `set_context` cache hits, opt-in RPC `late_sigma`/`late_mode`, and `/saudit` hardening (`set_profile` RPC parse guard + finite `shift_video_override` guard; **`0` `allocator.cpp:142` warnings**, `<= 73.1 °C`, `0 UE`).
- **`v1.5.0` — Pristine Quality Fixes, Permanent Per-Frame Gate & Blind-Eye Finalization:** Fixed `MiniMax-H3-Image` Block-0 AdaLN `mod_blk0` UAF + pre-folded `w_blk0` + volatile `_MOD_EXPAND_ROWS_CPP` + `ck_hifi2` + `H6_IMAGE_LOFI_MID_SDPA=0` + `TOPK_MAX_K_ACTIVE=128` clamp (`PCC=1.0000024, relL2=0.0000000`, zero black dots, `16-Ref 4K` PASS); replaced 2D tile stitch with separable horizontal-then-vertical bilinear blending in Rust & Python (`36.37 → 0.67 px` corner jump, `54×` reduction); upgraded streaming H.264 to `veryfast CRF 14` (`deblock=1` at full micro-detail bitrate) while preserving blind-eye-preferred `10st` Draft default; freed `663 MiB/card` in `_run_final_dev` with OOM-safe `/saudit` leak guards; added permanent per-frame quality gate `h3_frame_gate.py` (`render_with_gate_retry`, up to 3 seeds) plus opt-in `Final Pristine 16st Full Guidance` (`APG s>=0.00 stride=1`) & co-resident `pristine` (`HiFi2` MM + `BF16` RS) profile.
- **NEW in `v1.4.0` (Floor 6) — Co-Resident `MiniMax-H3-Image` (16-Ref, 4–16 MP, `:8199` OpenAI-Compatible HTTP + ComfyUI `TTMiniMaxH3ImageGenerate` + Templates `05..08`):** Co-hosts Video DiT (`fl2va`/`ref2va`) + Image DiT (`20.114B`, 6-head PDD) + **Shared `TP=4` Qwen3-VL-32B (`0 GiB` duplicate encoder!)** + `DP=4` 36L Video VAE + `DP=4` 24L Image VAE + Shared `DP=4` VAE Encoder in **Mode A All-Resident** (`10,119.5 MiB/card` FREE idle / **`5,610–6,238 MiB/card` flat free** under simultaneous `16-Ref 4K + 243f + ref2va B2`, `<= 72.3 °C`, `0 UE`, `0.000 s` switch; opt-in `--dit-ram-swap` Mode B verified freeing `+4,880.9 MiB/card` with `0.499 s` zero-frag PCIe DMA reload):
  - **`2048×1120` (2.3 MP, 6st):** **`1.191 s`** eng (`1.225 s` HTTP; `1.129 s` opt-in `super_tid`, `vae 0.101 s`)
  - **`2048×2048` (4 MP, 6st):** **`1.815 s`** eng (`1.877 s` HTTP; `1.806 s` `super_tid`, `vae 0.155 s`)
  - **`4096×4096` (16 MP 4K, 6st):** **`7.656 s`** eng (`8.468 s` HTTP, `LoFi 2..47 + 1.0525× out_lofi`, `vae 0.478 s`)
  - **`1-Ref 4K` (`4096×4096`) Edit:** **`9.363 s`** eng (`9.558 s` HTTP, crisp typography & skin detail)
  - **`16-Ref (1K)` MAX-LOAD Edit:** **`19.944 s` (2K)** / **`28.185 s` (4K)** warm (all 16 `<Picture 1..16>` segments protected, `0` OOM)
- **NEW in `v1.4.0` (Floor 6) — Pristine 15-Eval `MiniMax-H3-Video` Roofline Push (NO MagCache, NO Turbo LoRAs):** `SPARSE_MCAST_SUB_W=2` (55 2-core slots, 110/110 cores), `H3_SPARSE_ADAPT_GROUP4=1` (`group=4, Sk=1024`, `PCC=1.000000`), **100% L1-pinned `FUSED_PIN_DB_TILES_DEST_REUSE=168`** (`dx=0, dh=0`), `CACHED_KD`, pre-faulted `copy_device_to_host_tensor` VAE D2H (`510.5 -> 465.7 ms/wave`, `4.28–4.37 s` Concurrent AV decode with Audio `2.17–2.26 s` 100% hidden), Rust `h3_fast_media` overlapped 17f H.264 + AAC `stream-remux-av` (`0.81 -> 0.33–0.39 s`) →
  - **`fl2va 141f` (`1280×704`, 24fps + 32 kHz stereo):** **`42.93 s`** hot (`43.41 s` E2E, `0` spikes, **`10.27×`** vs `440.9 s` BF16 gold, **`2.11×`** vs 3-card!) · **`fl2va 243f` `161.37 s`** hot (`0` spikes)
  - **`ref2va 141f` B1 (`4p+1v+1a` Blender):** **`60.26 s` hot** (`106.60 s` cold, **`-20.64 s` `1.34×` vs `v1.3.0`**, `0` spikes, `0%` clay!)
  - **`ref2va 141f` B2 MAX-LOAD (`9p+3v+3a`, `S=73,293`):** **`95.65 s` hot** (`136.92 s` cold, **`-20.72 s` hot / `-28.05 s` cold vs `v1.3.0`**, `0%` clay!)
- **Untouched Separate Stack (`h3-stack flux3`) — Co-Resident `TP=4` FLUX 3 2K `ultra` + 9B EAGLE-2 MTP `PUP` (`:8199`):** `2.123 s` hot (`2.203 s` HTTP) 2K T2I (`0.146 s` FastGN VAE, `12.3 ms` Rust PNG), `2.490 s` 1-ref, `5.749 s` dense / `4.684 s` sparse 10-ref, plus 9B `PUP` + 1L EAGLE-2 MTP depth-3 tree (`4.06 ms/tok` med, `0.807 s` T2I / `0.950 s` 1-ref / `1.247 s` 10-ref)
- **100% On-Card `TP=4` Qwen3-VL-32B LM + Exact FP32 27L ViT (`:8198`):** Shared across BOTH Video & Image (`Picture %d: `, `24576` bucket, zero-copy `/dev/shm` + prefix-delta): **`0.111 s` warm Pos**, **`34.2 ms` `fl2va` Neg**, **`3.295 s` `9p3v` LM**, **`float64 PCC=0.9998523`**, `0` `L43` flips, `0` NaNs
- **`/saudit`-Hardened & Verified:** Strict PDD step bounds (`[1..12]`), MIME header injection & `32 MP` decompression-bomb guards, `http://`/`https://`-only client URL checks, **`0` `allocator.cpp:142` warnings**, **`135/135` card-free Python tests + `5/5` Rust `h3_fast_media` unit tests**

| `MiniMax-H3-Image` `4096×4096` 16 MP T2I (`7.66 s`) | `MiniMax-H3-Image` `1-Ref 4K` Edit (`9.36 s`) |
|---|---|
| ![H3 Image 16MP 4K T2I](assets/h3_image_4k_16mp_t2i_4p150.jpg) | ![H3 Image 1-Ref 4K Edit](assets/h3_image_1ref_4k_edit_4p150.jpg) |

| `MiniMax-H3-Image` `16-Ref 4K` MAX-LOAD Edit (`28.19 s`) | `MiniMax-H3-Image` `2048×1120` 2.3 MP T2I (`1.19 s`) |
|---|---|
| ![H3 Image 16-Ref 4K Edit](assets/h3_image_16ref_4k_edit_4p150.jpg) | ![H3 Image 2K T2I](assets/h3_image_2k_t2i_4p150.jpg) |

| `fl2va 141f` Face (`42.93 s`, `0` Spikes) | `ref2va 141f` Blender (`60.26 s` hot, `0%` Clay) |
|---|---|
| ![FL2VA Face 141f](assets/fl2va_bible_141f_4p150.jpg) | ![Ref2VA Blender 141f](assets/ref2va_blender_141f_4p150.jpg) |

| `ref2va` 9-Pic + 3-Vid + 3-Aud MAX-LOAD (`95.65 s` hot, `0%` Clay) | Co-Resident FLUX 3 2K `ultra` (`2.12 s`) + 9B EAGLE-2 MTP `PUP` |
|---|---|
| ![Ref2VA 9p+3v+3a Max-Load](assets/ref2va_9p3v3a_maxload_4p150.jpg) | ![FLUX 3 2K Tokyo Rain](assets/flux3_2k_tokyo_rain_4p150.jpg) |

---

## Two Selectable Unified 4-Card Architectures on ONE `MeshDevice(1, 4)`

| Model / Engine | Stack | Precision & Key Floor 6 Silicon Features | Live Speed (`v1.8.0`) | DRAM / Card |
|---|---|---|---|---:|
| **`MiniMax-H3-Image` 20.11B 50-Block DiT + 24L Image VAE** (`h3_image_engine.py`, `:8199`) | `h3image` | `TP=4` BFP8, 6-head PDD (`audio_enabled=False`), `LoFi 2..47 + 1.0525×` (4K), 16-ref `image_mode` routing, `DP=4` 24L 2D VAE + pre-faulted D2H (`46.4 ms`), Rust `fdeflate` PNG | **`1.19 s` (2.3 MP) · `1.82 s` (4 MP) · `7.66 s` (16 MP) · `9.36 s` (1-Ref 4K) · `15.88 s` (16-Ref 4 MP `HiFi2`) · `36.16 s` (16-Ref 4K `HiFi2`)** | `~8.5 GiB` |
| **`MiniMax-H3-Video` 20.11B 50-Block DiT + `TokenRefiner` + 36L Video VAE** (`h6_stack_fast.py`, `h7_vae_fast.py`) | BOTH | `TP=4` BFP8, `SPARSE_MCAST_SUB_W=2` (110/110 cores), `H3_SPARSE_ADAPT_GROUP4=1` (`Sk=1024`), `100%` L1 `PIN_DB=168`, pre-faulted D2H (`4.31 s` AV), overlapped `stream-remux-av` (`0.33–0.39 s`) | **`42.93 s` (`fl2va 141f`) · `161.37 s` (`243f`) · `60.26 s` (`ref2va` B1) · `95.65 s` (`ref2va` B2 MAX-LOAD)** | `~8.5 GiB` |
| **Shared `TP=4` Qwen3-VL-32B 50L LM + Exact FP32 27L ViT** (`h3_qwen3vl_card2.py`, `:8198`) | BOTH | `0 GiB` duplicate encoder between Video & Image; `Picture %d: ` + `24576` bucket + `/dev/shm` prefix-delta + all-50 BF16 Attn `HiFi4` | **`0.111 s` warm Pos · `34.2 ms` Neg · `3.295 s` `9p3v` LM (`PCC=0.9998523`)** | `~7.3 GiB` |
| **FLUX 3 Image Klein 5.6B + 9B Qwen3.5 `PUP` (+ 1L EAGLE-2 MTP)** (`h3_flux3_tp4.py`, `:8199`) | `flux3` | `TP=4` BFP8 unified `super_tid` + 110-core FP32 `FastGN` VAE (`0.146 s`) + 1L EAGLE-2 MTP depth-3 tree (`acc=3.28`) | **`2.12 s` 2K T2I · `2.49 s` 1-ref · `5.75 s` (`4.68 s` sparse) 10-ref · PUP `4.06 ms/tok` (`0.807 s`)** | `~4.7 GiB` |
| **Total Unified Mesh (`MeshDevice(1, 4)`)** | `h3image` / `flux3` | Mode A All-Resident default (`--dit-ram-swap` opt-in frees `+4.88 GiB/card`, `0.499 s` DMA reload) | **`0` `allocator.cpp:142`**, `<= 72.3 °C` (`h3image`) / `<= 80.3 °C` (`flux3`), `0 UE` | **`10.12` / `11.06 GiB` FREE** |

---

## Measured Video Speed Progression (`1280×704 × 141f`, 24fps + 32 kHz Stereo Audio, Seed `7919`)

| Setup & Profile | Evals | DiT / Eval | AV Decode | MP4 Mux | **Total E2E** | vs BF16 Gold | vs 3-Card |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2× P150 `pristine_bf16` Gold (`16st`) | 29 | `~13.9 s` | `~11 s` | `~3.0 s` | `440.9 s` | `1.00×` | `0.21×` |
| 3× P150 `bfp8_sparse` v3 (`TP=2` + Card 2 Qwen) | 15 | `4.96–5.25 s` | `10.1–11.2 s` | `~3.0 s` | `89.0–91.7 s` (`90.48 s` avg) | `4.87×` | `1.00×` |
| 4× P150 K4 Floor 2 (`v1.0.0`) | 15 | `2.60–2.71 s` | `4.62–4.72 s` | `0.74 s` | `47.34–48.93 s` | `9.01×–9.31×` | `1.85×–1.91×` |
| 4× P150 K4 Floor 5 (`v1.3.0`) | 15 | `2.31–2.36 s` | `4.65 s` | `0.81 s` | `44.25–44.55 s` *(B1 `80.9 s` / B2 `116.4 s`)* | `9.90×–9.96×` | `2.03×–2.04×` |
| **4× P150 K4 Floor 6 (`v1.6.0`, Now)** | **15** | **`2.27–2.31 s`** | **`4.28–4.37 s`** | **`0.33–0.39 s`** | **`42.93 s` hot (`43.41 s` E2E)** *(B1 `60.26 s` / B2 `95.65 s`)* | **`10.27×`** | **`2.11×`** |

---

## Quickstart (4× Blackhole P150 K4 Ring)

### 1. Prerequisites
- **Hardware:** **4× Tenstorrent Blackhole P150** wired in a K4 / Ring QSFP-DD mesh (`MeshShape(1, 4)`), `1 GiB` hugepages (`>= 1 × 1 GiB` per card on `/dev/hugepages`), `128+ GiB` host RAM.
- **Software:** Python `3.10`, stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` (`d80d9482`), CPU PyTorch (`torch==2.7.0+`), `safetensors`, `numpy<2`, `pillow`, `transformers`, `tokenizers`, `av`, ComfyUI + `RES4LYF`.
- **Weights (download separately — not redistributed here):** MiniMax H3 Video DiT (`fl2va` / `ref2va`), Video VAE, Audio VAE, Qwen3-VL-32B, plus either **MiniMax-H3-Image DiT + Image VAE** (`h3image` stack) or **FLUX 3 Image Klein + 9B Qwen3.5 PUP** (`flux3` stack).

### 2. *(Optional)* Build the Zero-GIL Rust `h3_fast_media` Extension

```bash
cd rust/h3_fast_media
RUSTFLAGS="-C target-cpu=native" cargo build --release --features extension-module
cp target/release/libh3_fast_media.so /path/to/venv/lib/python3.10/site-packages/h3_fast_media.abi3.so
```

### 3a. Launch the Unified H3-Family Stack (MiniMax-H3-Video + MiniMax-H3-Image 16-Ref 4–16 MP + Shared Qwen3-VL)

```bash
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 checkout
export TT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8

python tt_minimax_h3/h6_server_fast.py \
  --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors \
  --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors \
  --profile bfp8_sparse --oncard both --tp 4 --num-links 2 \
  --qwen3vl-ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --qwen3vl-port 8198 --qwen3vl-vit-device card \
  --image-ckpt /path/to/minimax_h3_image_pruned_bf16.safetensors \
  --image-vae-ckpt /path/to/minimax_h3_image_vae_fp16.safetensors \
  --image-port 8199 \
  --sock /tmp/tt_minimax_h3_h6.sock \
  --ready /tmp/tt_minimax_h3_h6.ready
# Add --dit-ram-swap to pin inactive DiT BFP8 weights in host RAM (+4.88 GiB/card free, 0.499s PCIe DMA reload).
```

### 3b. Or Launch the Video + FLUX 3 + 9B EAGLE-2 MTP PUP Stack

```bash
python tt_minimax_h3/h6_server_fast.py \
  --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors \
  --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors \
  --profile bfp8_sparse --oncard both --tp 4 --num-links 2 \
  --qwen3vl-ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --qwen3vl-port 8198 --qwen3vl-vit-device card \
  --flux3-model-dir /path/to/flux3-image-klein \
  --flux3-pup-dir /path/to/flux3-image-klein-pup \
  --flux3-port 8199 --flux3-warmup --flux3-bfp4-pup \
  --sock /tmp/tt_minimax_h3_h6.sock \
  --ready /tmp/tt_minimax_h3_h6.ready
```

*(If running both stacks as systemd user services `h6-card-h3family.service` and `h6-card-fast.service`, use [`scripts/h3-stack.sh`](scripts/h3-stack.sh) `{h3image|flux3|status}` to switch cleanly at `refcnt == 0`.)*

### 4. Install ComfyUI Custom Nodes & Templates (`01..08`)

```bash
cp comfyui/h3_3card_nodes.py comfyui/h6_nodes.py /path/to/ComfyUI/custom_nodes/
cp -r comfyui/tt_minimax_h3 /path/to/ComfyUI/custom_nodes/
```

### 5. Run Card-Free Unit, Rust & License Tests

```bash
pytest -q tests/
cargo test --manifest-path rust/h3_fast_media/Cargo.toml -- --test-threads=1
```

---

## Engineering Deep Dives
- [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) — Custom Blackhole C++ `ttnn.generic_op` kernels, Floor 3–6 silicon laws (Mode A vs Mode B, 6-head PDD Image DiT, `SPARSE_MCAST_SUB_W=2`, `100%` L1 `PIN_DB=168`, pre-faulted D2H, EAGLE-2 MTP, FastGN), `ProgramCache` invariants, and verified dead ends.
- [`docs/STEERING_24FPS_PLAYBOOK.md`](docs/STEERING_24FPS_PLAYBOOK.md) — 24fps cinema prompt craft, `ref2va` Blender anti-clay rules, and multi-ref steering.

---

## License
- **This repository's code, kernels, servers, Rust crate, docs, workflows, and ComfyUI nodes:** [Apache License 2.0](LICENSE) (`Apache-2.0`, `Copyright 2026 TrevSpacer`).
- **Model weights:** Subject to upstream MiniMax, Black Forest Labs, and Qwen model licenses (not redistributed here). See [`NOTICE`](NOTICE).
