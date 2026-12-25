# Minimaxh3-Flux3-4p150 — Unified 4× Tenstorrent Blackhole P150 K4 Mesh Engine (MiniMax H3 20.11B + Co-Resident FLUX 3 + 9B EAGLE-2 MTP PUP)

**Created by [TrevSpacer](https://github.com/TrevSpacer)** · Licensed under [Apache-2.0](LICENSE) · Target Hardware: **4× Tenstorrent Blackhole P150 K4 Complete-Graph Ring (`MeshShape(1, 4)`, `FABRIC_1D_RING`, `num_links=2`, `150 W` stock TDP)**

**Live Links:** [GitHub `v1.3.0`](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150) · [Hugging Face (`tt-model-catalog`)](https://huggingface.co/TrevSpacer/Minimaxh3-Flux3-4p150) · [2×–3× P150 Repo (`tt-minimax-h3-3p150`)](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · [1× P150 FLUX 3 Repo (`tt-flux3-1p150`)](https://github.com/TrevSpacer/tt-flux3-1p150)

Run **all 11+ MiniMax H3 (`fl2va`, `t2va`, multi-ref `ref2va` + 3D Blender playblasts) AND FLUX 3 Image Klein 5.6B + 9B Qwen3.5 PUP (+ 1L EAGLE-2 MTP) models simultaneously on ONE unified `MeshDevice(1, 4)`** — with **zero weight reloads**, **`11.06 GiB/card` (`~44.2 GiB` total) FREE DRAM**, **`0` `allocator.cpp:142` warnings**, priority-arbitrated video/image scheduling (`PRIO_MINIMAX=0`, `PRIO_FLUX3=1`), **zero wheel rebuilds**, and **zero edits to upstream `tt_dit`** on stock `ttnn==0.81.1` + `tt-metal v0.81.1`:

- **NEW in `v1.3.0` (Floor 5) — MiniMax H3 `1280×704 × 141f` (`fl2va` & `ref2va` MAX-LOAD):** **`44.25–44.64 s`** (`bible_face_closeup`) / **`44.55–45.26 s`** (`anime_action_duel`, odd-tile cliff eliminated via unconditional `H3_SPARSE_ODD_LOFI=1`, **`0` spikes**, `SSIM=0.984`) — **`9.96×` faster** than `pristine_bf16` gold (`440.9 s`) and **`2.04×` faster** than 3-card (`90.48 s`)! Zero-JRot `qkv_nrs_halfsplit_bfp8` (`HGRP=7`), 3-op `route_sparse_indices` (`-144` launches/eval), pipelined `V[s]+K[s+1]` sparse SDPA, shape-invariant `prog_hash` (**`ref2va` B1 `80.90 s` hot / `119.33 s` cold [`-39.2 s` cold]**, **B2 `9p+3v+3a` MAX-LOAD `116.37 s` hot / `164.97 s` cold [`-30.9 s` cold]**, `0%` clay bleed, `2` spikes), 4× sharded `_run_final_dev` for `ref2va`, 16B `txt_key` wire skip, plus optional **Rust `PyO3` `h3_fast_media`** (zero-GIL 15-tile stitch `51.2 -> 31.0 ms` + AVX2 `141f` YUV420P `789 -> 366 ms` + `0.81 s` MP4 mux)
- **NEW in `v1.3.0` (Floor 5) — Co-Resident `TP=4` 9B Qwen3.5 `PUP` + Native 1L EAGLE-2 MTP Depth-3 Tree (`:8199/upsample`):** Exact WY-form FP32 GDN tree verification (`pup_gdn_verify_tree_tp4`) + winning-path KV commit (`pup_kv_commit_path`) + fused top-12 MTP draft (`(8, 10, 12)` 31-node tree, `acc=2.95–3.28` tok/iter) + bit-exact 4-part `lm_head` → **`4.06 ms/tok` median (`0.712 s` decode / `0.807 s` total T2I [`1.73×` vs `v1.2.0`])**, **`0.950 s` 1-ref (`1.49×`)**, **`1.247 s` 10-ref (`1.22×`)**
- **NEW in `v1.3.0` (Floor 5) — 100% On-Card `TP=4` Qwen3-VL-32B LM + Exact FP32 27L ViT (`:8198`):** Zero-copy `/dev/shm` raw BF16 + prefix-delta (`O_NOFOLLOW` + `fstat`), zero-initialized coarse-bucketed `bucket_prefix_kv_cap`, shape-invariant ViT/LM `prog_hash`, `k_chunk=512` + `mm_cfg_long`, sparse DeepStack/prefix slicing → **`fl2va_warm_pos 0.111 s` (`0.176 s` HTTP, `24.2×` vs `v1.2.0`!)**, **`fl2va_neg 34.2 ms` (`96 ms` HTTP)**, **`9p3v_pos` LM `3.295 s` (`4.27×` vs `14.08 s`!)**, **`9p3v_neg 90.8 ms` (`2.13×`)**; **`float64 PCC = 0.9998523` on BOTH `POS` & `NEG`**, `0` `L43` flips (`[56,41,89,0,169]`), `0` NaNs
- **NEW in `v1.3.0` (Floor 5) — Co-Resident `TP=4` FLUX 3 `2048×1120` `ultra` (`:8199`):** 110-core 2-pass FP32 `vae_groupnorm_silu_wpar` (`FastGN`, 2K `w_parallel=4` VAE **`0.146–0.149 s`** vs `0.206 s`), single unified **`super_tid`** (`TE(256)+txt_prep+16st+VAE+flatten`, **`PCC=1.0000000`**, **`0` `allocator.cpp:142` warnings**), Rust `fdeflate` 2K PNG (`197 -> 12.3 ms`, `16×`) → **`2.123–2.125 s` hot (`2.203 s` HTTP, `-354 ms`)** T2I, **`2.490–2.507 s` hot (`2.602 s` HTTP)** 1-ref, **`5.749 s` hot (`6.107 s` HTTP)** 10-ref dense, **`2.149 s` hot** post-`ref2va` B2 recapture, plus opt-in `ultra_sparse_ref` 10-ref **`4.684 s` hot (`-1.08 s`)**
- **`/saudit`-Hardened & Verified:** Zero `allocator.cpp:142` warnings across all 4 engines, peak card temperature **`80.3 °C <= 82 °C`** at stock `150 W` TDP (`0 UE`), **`123/123` card-free Python tests + `4/4` Rust `h3_fast_media` unit tests**

| `fl2va 141f` Face (`44.25 s`, `SSIM=0.981`) | `fl2va 141f` Anime (`44.55 s`, `0` Spikes) |
|---|---|
| ![FL2VA Face 141f](assets/fl2va_bible_141f_4p150.jpg) | ![FL2VA Anime 141f](assets/fl2va_anime_141f_4p150.jpg) |

| `ref2va 141f` Blender (`80.90 s` hot, `0%` Clay) | Co-Resident FLUX 3 2K + 9B EAGLE-2 MTP `PUP` |
|---|---|
| ![Ref2VA Blender 141f](assets/ref2va_blender_141f_4p150.jpg) | ![FLUX 3 2K Carpenter PUP](assets/flux3_2k_carpenter_pup_4p150.jpg) |

| Co-Resident FLUX 3 2K 10-Ref MAX-LOAD (`5.75 s` / `4.68 s` sparse) | MiniMax H3 `ref2va` 9-Pic + 3-Vid + 3-Aud MAX-LOAD (`116.4 s` hot, `0%` Clay) |
|---|---|
| ![FLUX 3 2K 10-Ref Max-Load](assets/flux3_2k_10ref_maxload_4p150.jpg) | ![Ref2VA 9p+3v+3a Max-Load](assets/ref2va_9p3v3a_maxload_4p150.jpg) |

![Co-Resident FLUX 3 2048x1120 Tokyo Rain 2.12s](assets/flux3_2k_tokyo_rain_4p150.jpg)

---

## Unified 11+-Model Architecture on ONE `MeshDevice(1, 4)`

All 11+ models stay permanently resident in GDDR6 across the 4× Blackhole P150 K4 Ring (`127.47 GiB` usable DRAM, **`~20.5 GiB/card` used**, **`11,062.3 MiB/card` FREE**, `L1_SMALL_BYTES=16384`, `--flux3-bfp4-pup`, stock `150 W` TDP):

| Model / Engine | Parallelism & Precision | Live Floor 5 Speed (`v1.3.0`) | Fidelity / Parity | DRAM / Card |
|---|---|---|---|---:|
| **MiniMax H3 20.11B 50-Block DiT** (`h6_stack_fast.py`) | `TP=4` BFP8 + LoFi MMs + unconditional `H3_SPARSE_ODD_LOFI=1` + Zero-JRot `qkv_nrs_halfsplit_bfp8` (`HGRP=7`) + 3-op `route_sparse_indices` + pipelined `V[s]+K[s+1]` Sparse HiFi2 + shape-invariant `prog_hash` + 4× sharded `FinalLayer` + 16B `txt_key` | **`44.25 s` `bible` / `44.55 s` `anime`** (`fl2va 141f`) · **`80.90 s` B1 / `116.37 s` B2** (`ref2va` hot; `-31 to -39 s` cold) | `bible` `ewarp=0.00755, SSIM=0.981`; `anime` `SSIM=0.984, 0 spk`; `ref2va` B1/B2 `0% clay` (`2` spk B2) | `~7.9 GiB` |
| **MiniMax H3 `TokenRefiner`** (`h6_stack_fast.py`) | `TP=4` BF16 `HiFi4 + fp32_dest_acc_en=True`, power-of-2 bucketed `cu_window_seqlens` | **`~15–25 ms`** (`fl2va`) | **`0.99997` PCC** vs FP32 CPU | included |
| **MiniMax H3 Video VAE Dec + Enc + Rust `h3_fast_media`** (`h7_vae_fast.py`, `rust/h3_fast_media/`) | Traced `DP=4` 1-wave `b_card=7` (`VAE_BATCH_MAX_S=2112`), 2-slot `/dev/shm` mmap, overlapped with `PAR-3RES` Audio VAE (`TTMiniMaxH3DecodeAV`) + zero-GIL Rust tile stitch (`31 ms`) & AVX2 YUV420P (`366 ms`) | **`4.65 s`** (`141f` AV overlapped) + **`0.81 s`** tmpfs MP4 (`0.00 s` audio tail) | Bit-exact `0.0` drift vs unfused (`56.14 dB` PSNR) | `~0.6 GiB` |
| **Qwen3-VL-32B 50L LM + 27L ViT** (`h3_qwen3vl_card2.py`, `:8198`) | `TP=4` LM (all-50 BF16 Attn `HiFi4`, 48 BFP8 MLPs `HiFi2`, `k_chunk=512`, `mm_cfg_long`, zero-init coarse `bucket_prefix_kv_cap`, zero-copy `/dev/shm` + prefix-delta) + shape-invariant exact FP32 L1 ViT | **`0.111 s` warm Pos (`24.2×`)** · **`34.2 ms` `fl2va` Neg** · **`3.295 s` `9p3v` LM (`4.27×`)** · **`90.8 ms` `9p3v` Neg** | **`float64 PCC=0.9998523`** (BOTH `POS` & `NEG`), **`0` `L43` flips**, `0` NaNs | `~7.3 GiB` |
| **FLUX 3 Image Klein 5.6B + Qwen3-VL-4B TE + FastGN VAE** (`h3_flux3_tp4.py`, `:8199`) | `TP=4` BFP8 + single unified **`super_tid`** (`TE+txt_prep+16st+VAE+flatten`, **`0` `allocator.cpp:142`**) + 110-core FP32 `FastGN` VAE (`0.146 s`) + Rust `fdeflate` PNG (`12.3 ms`) + opt-in `ultra_sparse_ref` | **`2.12 s` (`2.20 s` HTTP) T2I** · **`2.49 s` 1-ref** · **`5.75 s` (`4.68 s` sparse) 10-ref** · `2.15 s` post-B2 recapture | **`PCC=1.0000000`** dense `super_tid`; exact 1-ref & 10-ref fidelity | `~2.4 GiB` |
| **FLUX 3 9B Qwen3.5 PUP + 1L EAGLE-2 MTP + 27L ViT** (`h3_flux3_tp4.py`, `:8199/upsample`) | `TP=4` 100% on-card `FP32/HiFi4` `chunk_gated_delta_rule` prefill + 8-bank `DRAM_WIDTH_SHARDED` decode (`bfp4_mlp_range=(1,32)`) + native 1L EAGLE-2 MTP depth-3 `(8,10,12)` tree + exact WY FP32 GDN rollback + 4-part `lm_head` | **`4.06 ms/tok` med (`acc=3.28`)** · **`0.807 s` T2I / `0.950 s` 1-ref / `1.247 s` 10-ref** total | Exact WY FP32 GDN tree parity + crisp auto-PUP 2K renders | `~2.3 GiB` |
| **Total Unified 11+-Model Mesh** | `h6.sock` + `:8198` + `:8199` + `:8197` + `:8188` | Zero weight reload across video & image tasks (`0` `allocator.cpp:142`) | Flat `11,062.3 MiB/card` free DRAM (`<= 80.3 °C`, `0 UE`) | **`~20.5 GiB/card` (`11.06 GiB/card` FREE)** |

---

## Measured Speed Progression (`1280×704 × 141f`, 24fps + 32 kHz Stereo Audio, Seed `7919`)

| Setup & Profile | Evals | DiT / Eval | AV Decode | MP4 Mux | **Total E2E** | vs BF16 Gold | vs 3-Card |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2× P150 `pristine_bf16` Gold (`16st`) | 29 | `~13.9 s` | `~11 s` | `~3.0 s` | `440.9 s` | `1.00×` | `0.21×` |
| 3× P150 `bfp8_sparse` v3 (`TP=2` + Card 2 Qwen) | 15 | `4.96–5.25 s` | `10.1–11.2 s` | `~3.0 s` | `89.0–91.7 s` (`90.48 s` avg) | `4.87×` | `1.00×` |
| 4× P150 K4 Floor 1 (`TP=4` Unified Mesh) | 15 | `2.91 s` | `9.3 s` | `~3.0 s` | `61.31–65.11 s` | `7.19×` | `1.48×` |
| 4× P150 K4 Floor 2 (`v1.0.0`) | 15 | `2.60–2.71 s` | `4.62–4.72 s` | `0.74 s` | `47.34–48.93 s` | `9.01×–9.31×` | `1.85×–1.91×` |
| 4× P150 K4 Floor 4 (`v1.2.0`) | 15 | `2.48–2.53 s` | `4.62–4.72 s` | `0.74 s` | `47.12–49.59 s` *(+ `120.3 s` `ref2va` B2)* | `8.89×–9.36×` | `1.83×–1.92×` |
| **4× P150 K4 Floor 5 (`v1.3.0`, Now)** | **15** | **`2.31–2.36 s`** | **`4.65 s`** | **`0.81 s`** | **`44.25–44.55 s`** *(+ `80.9 s` B1 / `116.4 s` B2)* | **`9.90×–9.96×`** | **`2.03×–2.04×`** |

---

## Quickstart (4× Blackhole P150 K4 Ring)

### 1. Prerequisites
- **Hardware:** **4× Tenstorrent Blackhole P150** wired in a K4 / Ring QSFP-DD mesh (`MeshShape(1, 4)`), `1 GiB` hugepages (`>= 1 × 1 GiB` per card on `/dev/hugepages`), `128+ GiB` host RAM.
- **Software:** Python `3.10`, stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` (`d80d9482`), CPU PyTorch (`torch==2.7.0+`), `safetensors`, `numpy<2`, `pillow`, `transformers`, `tokenizers`, `av`, ComfyUI + `RES4LYF`.
- **Weights (download separately — not redistributed here):** MiniMax H3 DiT (`fl2va` / `ref2va`), Video VAE, Audio VAE, Qwen3-VL-32B, and optionally FLUX 3 Image Klein + 9B Qwen3.5 PUP (+ optional 1L Qwen3.5-9B MTP checkpoint via `FLUX3_PUP_MTP_CKPT`).

### 2. *(Optional)* Build the Zero-GIL Rust `h3_fast_media` Extension

Both FLUX 3 and MiniMax H3 automatically fall back to pure Python if `h3_fast_media` is not installed. To enable `12.3 ms` 2K PNGs, `31 ms` 15-tile Video VAE stitch, and `366 ms` AVX2 YUV420P encoding:

```bash
cd rust/h3_fast_media
RUSTFLAGS="-C target-cpu=native" cargo build --release --features extension-module
cp target/release/libh3_fast_media.so /path/to/venv/lib/python3.10/site-packages/h3_fast_media.abi3.so
```

### 3. Launch the Unified 11+-Model 4-Card Server

```bash
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 checkout
export TT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8

python tt_minimax_h3/h6_server_fast.py   --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors   --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors   --profile bfp8_sparse --oncard both --tp 4 --num-links 2   --qwen3vl-ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors   --qwen3vl-port 8198 --qwen3vl-vit-device card   --flux3-model-dir /path/to/flux3-image-klein   --flux3-pup-dir /path/to/flux3-image-klein-pup   --flux3-port 8199 --flux3-warmup --flux3-bfp4-pup   --sock /tmp/tt_minimax_h3_h6.sock   --ready /tmp/tt_minimax_h3_h6.ready
```

### 4. Install ComfyUI Custom Nodes & Templates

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
- [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) — Custom Blackhole C++ `ttnn.generic_op` kernels, Floor 3–5 silicon laws (EAGLE-2 MTP, FastGN, padded-KV zero-init, `sdpa_standard_v2` `2×4` stability), `ProgramCache` invariants, and verified dead ends.
- [`docs/STEERING_24FPS_PLAYBOOK.md`](docs/STEERING_24FPS_PLAYBOOK.md) — 24fps cinema prompt craft, `ref2va` Blender anti-clay rules, and multi-ref steering.

---

## License
- **This repository's code, kernels, servers, Rust crate, docs, workflows, and ComfyUI nodes:** [Apache License 2.0](LICENSE) (`Apache-2.0`, `Copyright 2026 TrevSpacer`).
- **Model weights:** Subject to upstream MiniMax, Black Forest Labs, and Qwen model licenses (not redistributed here). See [`NOTICE`](NOTICE).
