# Minimaxh3-Flux3-4p150 — Unified 4× Tenstorrent Blackhole P150 K4 Mesh Engine (MiniMax H3 20.11B + Co-Resident FLUX 3 + 9B PUP)

**Created by [TrevSpacer](https://github.com/TrevSpacer)** · Licensed under [TrevSpacer Source-Available License 1.0 (Apache-2.0 base, No Anthropic / Claude)](LICENSE) · Target Hardware: **4× Tenstorrent Blackhole P150 K4 Complete-Graph Ring (`MeshShape(1, 4)`, `FABRIC_1D_RING`, `num_links=2`)**

**Live Links:** [GitHub `v1.2.0`](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150) · [Hugging Face (`tt-model-catalog`)](https://huggingface.co/TrevSpacer/Minimaxh3-Flux3-4p150) · [2×–3× P150 Repo (`tt-minimax-h3-3p150`)](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · [1× P150 FLUX 3 Repo (`tt-flux3-1p150`)](https://github.com/TrevSpacer/tt-flux3-1p150)

Run **all 11 MiniMax H3 (`fl2va`, `t2va`, multi-ref `ref2va` + 3D Blender playblasts) AND FLUX 3 Image Klein 5.6B + 9B Qwen3.5 PUP models simultaneously on ONE unified `MeshDevice(1, 4)`** — with **zero weight reloads**, **`11.0 GiB/card` (`~44 GiB` total) FREE DRAM**, priority-arbitrated video/image scheduling (`PRIO_MINIMAX=0`, `PRIO_FLUX3=1`), **zero wheel rebuilds**, and **zero edits to upstream `tt_dit`** on stock `ttnn==0.81.1` + `tt-metal v0.81.1`:

- **`47.34 s` (`bible_face_closeup`) / `48.93 s` (`anime_action_duel`) E2E** for **`1280×704 × 141 frames`** (5.9 s @ 24fps + 32 kHz stereo audio, 15 DiT evals) — **`9.31×` faster** than `pristine_bf16` gold (`440.9 s`), **`1.91×` (`+91.1%`) faster** than 3-card (`90.48 s`), with **zero malformation**
- **`ref2va 141f` 3D Blender Playblast + Identity Ref (`S=56,966`):** **`0` temporal spikes**, `ewarp_mean=0.00795`, `ewarp_max=0.01094`, **`0%` grey clay bleed**, exact identity & 3D camera orbit
- **NEW in `v1.2.0` (Floor 4) — Co-Resident `TP=4` FLUX 3 `2048×1120` `ultra` (`:8199`):** **`2.15–2.20 s`** hot (`1.80×` vs `v1.0.0`, `denoise 1.94–2.00 s`, `w_parallel=4` sharded mid-attn VAE **`0.198–0.207 s`**, **`2.17 s` hot / `3.13 s` wall** post-`ref2va` B2 recapture), **`2.50–2.52 s`** hot 1-ref 2K I2I (`1.70×` vs `v1.1.0`), and **`5.65–5.66 s`** hot **10-ref MAX-LOAD 2K I2I** (`1.68×` vs `v1.1.0`, `0 B` hardware-masked `dense_sdpa_masked` + CPU-hoisted FP32 `temb` freeing `377 MiB/card`)
- **NEW in `v1.2.0` (Floor 4) — Co-Resident `TP=4` 9B Qwen3.5 `PUP` (`:8199/upsample`):** **`7.68–7.80 ms/tok` (`128–130 tok/s`, `2.83×` vs `v1.0.0`)** + **100% on-card `FP32/HiFi4` `chunk_gated_delta_rule` prefill** → **`0.093 s` T2I (`19×` vs `v1.1.0`) / `0.099 s` 1-ref (`30×`) / `0.193 s` 10-ref MAX-LOAD (`3,242` tok, `108×` vs `20.90 s` `v1.1.0`!)**, 8-bank `DRAM_WIDTH_SHARDED` on all remaining decode matmuls + fused L1 kernels + paired trace
- **NEW in `v1.2.0` (Floor 4) — 100% On-Card `TP=4` Qwen3-VL-32B LM + Exact FP32 27L ViT (`:8198`):** 3 new NaN-free FP32 L1 ViT kernels (`vit_exact_ln_fp32_v2`, `vit_qkv_rope_split_fp32`, `vit_flash_attn_fp32_split`) + single-pass L1 `qwen_swiglu_tilepairs` + DeepStack-aware traced `_neg_trace_cache` (`80–100c` 1D-mcast + `8×2` sharded RMSNorm, `PREFIX_KV_MAX_LEN=16384`, `HiFi4` Attn pinned) → **`0.214–0.242 s` ViT (`2.3–2.6×`)**, **`37.5–40.8 ms` `fl2va` Neg**, **`74–85 ms` 9-img Neg**, **`102.9 ms` LM (`0.194 s` total) `9p+3v` Neg (`12.8×` vs `2.49 s`)**, `0` `L43` flips, `0` NaNs
- **NEW in `v1.2.0` (Floor 4) — MiniMax H3 `fl2va` & `ref2va` MAX-LOAD (`10,854 MiB/card` FREE DRAM):** Target-video-gated `should_use_dense_early` (`ref2va` B2 `9p+3v+3a` **`120.33 s` hot** [`2.27×` / `-153.4 s` vs `v1.1.0`], `ewarp=0.00905` [2× better], `0%` clay), `fl2va bible` **`47.12 s` hot**, `anime` `0` spikes (`ewarp_max=0.07934`), BigVGAN `PAR-3RES` concurrent fix, overlapped Blocks `1..49` FP32 AdaLN, **`/saudit`-hardened**, and **`109/109` card-free unit & license tests**

| `fl2va 141f` Face (`47.34 s`, `SSIM=0.9806`) | `fl2va 141f` Anime (`48.93 s`, `0` Spikes) |
|---|---|
| ![FL2VA Face 141f](assets/fl2va_bible_141f_4p150.jpg) | ![FL2VA Anime 141f](assets/fl2va_anime_141f_4p150.jpg) |

| `ref2va 141f` Blender (`0` Spikes, `0%` Clay) | Co-Resident FLUX 3 2K `ultra` + 9B `PUP` |
|---|---|
| ![Ref2VA Blender 141f](assets/ref2va_blender_141f_4p150.jpg) | ![FLUX 3 2K Carpenter PUP](assets/flux3_2k_carpenter_pup_4p150.jpg) |

| Co-Resident FLUX 3 2K 10-Ref MAX-LOAD (`9.50 s` hot) | MiniMax H3 `ref2va` 9-Pic + 3-Vid + 3-Aud MAX-LOAD (`0%` Clay) |
|---|---|
| ![FLUX 3 2K 10-Ref Max-Load](assets/flux3_2k_10ref_maxload_4p150.jpg) | ![Ref2VA 9p+3v+3a Max-Load](assets/ref2va_9p3v3a_maxload_4p150.jpg) |

![Co-Resident FLUX 3 2048x1120 Tokyo Rain 2.50s](assets/flux3_2k_tokyo_rain_4p150.jpg)

---

## Unified 11-Model Architecture on ONE `MeshDevice(1, 4)`

All 11 models stay permanently resident in GDDR6 across the 4× Blackhole P150 K4 Ring (`127.47 GiB` usable DRAM, **`~21.1 GiB/card` used**, **`10,854.4 MiB/card` FREE**, `L1_SMALL_BYTES=16384`, `--flux3-bfp4-pup`):

| Model / Engine | Parallelism & Precision | Live Floor 4 Speed (`v1.2.0`) | Fidelity / Parity | DRAM / Card |
|---|---|---|---|---:|
| **MiniMax H3 20.11B 50-Block DiT** (`h6_stack_fast.py`) | `TP=4` BFP8 + LoFi MMs (`1..48`, FC1 `1,907.1 TFLOPS`) + `dim=2` Ring RS (`2.02 ms`) + `high_bw_all_gather` (`2.01 ms`) + 4× sharded `FinalLayer` (`13.0 ms`) + `ROW_MAJOR` AdaLN overlapped behind Blk 0 + crisp `Sq=256/Sk=256` Sparse HiFi2 (target-video-gated `should_use_dense_early`) | **`47.12 s` `bible` / `49.59 s` `anime`** (`fl2va 141f`) · **`87.62 s` B1 / `120.33 s` B2** (`ref2va 9p+3v+3a` hot) | `bible` `ewarp=0.00741, SSIM=0.9807`; `anime` `ewarp_max=0.07934, 0 spk`; `ref2va` B2 `ewarp=0.00905, 0% clay` | `~7.9 GiB` |
| **MiniMax H3 `TokenRefiner`** (`h6_stack_fast.py`) | `TP=4` BF16 `HiFi4 + fp32_dest_acc_en=True`, power-of-2 bucketed `cu_window_seqlens` | **`~15–25 ms`** (`fl2va`) | **`0.99997` PCC** vs FP32 CPU | included |
| **MiniMax H3 Video VAE Dec + Enc** (`h7_vae_fast.py`, `h7_vae_enc_fast.py`) | Traced `DP=4` 1-wave `b_card=7` (`VAE_BATCH_MAX_S=2112`), `pc_sdpa_q160`, on-device FP32 `z_embed`, 2-slot `/dev/shm` mmap, overlapped with `PAR-3RES` Audio VAE (`TTMiniMaxH3DecodeAV`) | **`0.52–0.58 s/wave`**, **`4.62–4.72 s`** (`141f` AV overlapped) + **`0.74 s`** tmpfs MP4 | Bit-exact `0.0` drift vs unfused (`56.14 dB` PSNR) | `~0.6 GiB` |
| **Qwen3-VL-32B 50L LM + 27L ViT** (`h3_qwen3vl_card2.py`, `:8198`) | `TP=4` LM (all-50 BF16 Attn `HiFi4`, 48 BFP8 MLPs `HiFi2`, L1 `qwen_swiglu_tilepairs`, DeepStack-aware traced `_neg_trace_cache`, `PREFIX_KV_MAX_LEN=16384`) + 3 NaN-free exact FP32 L1 ViT kernels | **`0.214–0.242 s` ViT** · **`37.5–40.8 ms` `fl2va` Neg** · **`0.194 s` `9p+3v` Neg** (`12.8×`) | `float64 PCC=0.99985` vs exact ref, **`0` `L43` flips**, `0` NaNs | `~7.3 GiB` |
| **FLUX 3 Image Klein 5.6B + Qwen3-VL-4B TE + Conv3d VAE** (`h3_flux3_tp4.py`, `:8199`) | `TP=4` BFP8 + `[img, txt, ref, pad]` `0 B` hardware-masked `dense_sdpa_masked` + CPU-hoisted FP32 `temb` (`-377 MiB/card`) + traced `txt_prep` + `w_parallel=4` sharded mid-attn VAE + atomic trace release on H3 handoff | **`2.15 s` T2I** · **`2.50 s` 1-ref** · **`5.65 s` 10-ref** (`vae 0.20 s`, `2.17 s` post-B2 recapture) | Crisp 2K fidelity + exact 1-ref & 10-ref identity | `~2.4 GiB` |
| **FLUX 3 9B Qwen3.5 PUP + 27L PUP ViT** (`h3_flux3_tp4.py`, `:8199/upsample`) | `TP=4` 100% on-card `FP32/HiFi4` `chunk_gated_delta_rule` prefill + 8-bank `DRAM_WIDTH_SHARDED` decode (`bfp4_mlp_range=(1,32)`) + 64B-aligned `pup_gdn_step_tp4` + fused L1 kernels + paired trace | **`7.68–7.80 ms/tok` (`128–130 tok/s`)** · prefill **`0.093 / 0.099 / 0.193 s`** (T2I / 1-ref / 10-ref) | 116-char exact greedy match on T2I; GDN **`out_pcc=0.999999`** | `~2.25 GiB` |
| **Total Unified 11-Model Mesh** | `h6.sock` + `:8198` + `:8199` + `:8197` + `:8188` | Zero weight reload across video & image tasks | Flat `10,854.4 MiB/card` free DRAM | **`~21.1 GiB/card` (`10.85 GiB/card` FREE)** |

---

## Measured Speed Progression (`1280×704 × 141f`, 24fps + 32 kHz Stereo Audio, Seed `7919`)

| Setup & Profile | Evals | DiT / Eval | AV Decode | MP4 Mux | **Total E2E** | vs BF16 Gold | vs 3-Card |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2× P150 `pristine_bf16` Gold (`16st`) | 29 | `~13.9 s` | `~11 s` | `~3.0 s` | `440.9 s` | `1.00×` | `0.21×` |
| 3× P150 `bfp8_sparse` v3 (`TP=2` + Card 2 Qwen) | 15 | `4.96–5.25 s` | `10.1–11.2 s` | `~3.0 s` | `89.0–91.7 s` (`90.48 s` avg) | `4.87×` | `1.00×` |
| 4× P150 K4 Floor 1 (`TP=4` Unified Mesh) | 15 | `2.91 s` | `9.3 s` | `~3.0 s` | `61.31–65.11 s` | `7.19×` | `1.48×` |
| 4× P150 K4 Floor 2 (`v1.0.0`) | 15 | `2.60–2.71 s` | `4.62–4.72 s` | `0.74 s` | `47.34–48.93 s` | `9.01×–9.31×` | `1.85×–1.91×` |
| **4× P150 K4 Floor 4 (`v1.2.0`, Now)** | **15** | **`2.48–2.53 s`** | **`4.62–4.72 s`** | **`0.74 s`** | **`47.12–49.59 s`** *(+ `120.3 s` `ref2va` B2 `2.27×`)* | **`8.89×–9.36×`** | **`1.83×–1.92×`** |

---

## Quickstart (4× Blackhole P150 K4 Ring)

### 1. Prerequisites
- **Hardware:** **4× Tenstorrent Blackhole P150** wired in a K4 / Ring QSFP-DD mesh (`MeshShape(1, 4)`), `1 GiB` hugepages (`>= 1 × 1 GiB` per card on `/dev/hugepages`), `128+ GiB` host RAM.
- **Software:** Python `3.10`, stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` (`d80d9482`), CPU PyTorch (`torch==2.7.0+`), `safetensors`, `numpy<2`, `pillow`, `transformers`, `tokenizers`, `av`, ComfyUI + `RES4LYF`.
- **Weights (download separately — not redistributed here):** MiniMax H3 DiT (`fl2va` / `ref2va`), Video VAE, Audio VAE, Qwen3-VL-32B, and optionally FLUX 3 Image Klein + 9B Qwen3.5 PUP.

### 2. Launch the Unified 11-Model 4-Card Server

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
  --flux3-model-dir /path/to/flux3-image-klein \
  --flux3-pup-dir /path/to/flux3-image-klein-pup \
  --flux3-port 8199 --flux3-warmup --flux3-bfp4-pup \
  --sock /tmp/tt_minimax_h3_h6.sock \
  --ready /tmp/tt_minimax_h3_h6.ready
```

### 3. Install ComfyUI Custom Nodes & Templates

```bash
cp comfyui/h3_3card_nodes.py comfyui/h6_nodes.py /path/to/ComfyUI/custom_nodes/
cp -r comfyui/tt_minimax_h3 /path/to/ComfyUI/custom_nodes/
```

### 4. Run Card-Free Unit & License Tests

```bash
pytest -q tests/   # 109/109 tests passing
```

---

## Engineering Deep Dives
- [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) — Custom Blackhole C++ `ttnn.generic_op` kernels, `sdpa_standard_v2` `2×4` stability law, `ProgramCache` RLE/hash invariants, and verified dead ends.
- [`docs/STEERING_24FPS_PLAYBOOK.md`](docs/STEERING_24FPS_PLAYBOOK.md) — 24fps cinema prompt craft, `ref2va` Blender anti-clay rules, and multi-ref steering.

---

## License
- **This repository's code, kernels, servers, docs, workflows, and ComfyUI nodes:** [TrevSpacer Source-Available License, Version 1.0](LICENSE) (`LicenseRef-TrevSpacer-NoAnthropic-1.0`, `Copyright 2026 TrevSpacer`) — full Apache-2.0-style copyright and patent permissions for **Tenstorrent** and all other compliant users; **zero license or permission of any kind for Anthropic, PBC, its affiliates, or Claude** (including Claude Code and third-party-hosted Claude endpoints), and feeding/submitting any part of this repository to Anthropic or Claude automatically terminates license rights (Section 10).
- **Model weights:** Subject to upstream MiniMax, Black Forest Labs, and Qwen model licenses (not redistributed here). See [`NOTICE`](NOTICE).
