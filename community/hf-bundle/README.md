---
license: other
license_name: trevspacer-no-anthropic-1.0
license_link: https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150/blob/main/LICENSE
tags:
  - tt-model-catalog
  - tenstorrent
  - blackhole
  - p150
  - ttnn
  - minimax-h3
  - flux-3
  - qwen3-vl
  - text-to-video
  - image-to-video
  - text-to-image
  - video-generation
  - image-generation
  - sparse-attention
base_model:
  - MiniMaxAI/MiniMax-H3
  - Comfy-Org/MiniMax-H3
---

# TrevSpacer/Minimaxh3-Flux3-4p150

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/Minimaxh3-Flux3-4p150](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150) · **Release:** [`v1.1.0`](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150/releases/tag/v1.1.0) · **Sister 2×–3× P150 Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150)

**Unified 4× Tenstorrent Blackhole P150 K4 Mesh Engine** co-hosting **all 11 MiniMax H3 + FLUX 3 + 9B Qwen3.5 PUP models simultaneously on ONE `MeshDevice(1, 4)`** (`FABRIC_1D_RING`, `num_links=2`, `4352 B` packets, **`11,234 MiB/card` / `~44 GiB` total FREE DRAM**, **zero weight reloads**, priority-arbitrated MiniMax H3 + FLUX 3 handoff) — built natively on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

## Live Uncontended Silicon Speeds (4× Blackhole P150 K4 Ring)

- **`47.34 s` E2E (`bible_face_closeup`) / `48.93 s` (`anime_action_duel`)** for `1280×704 × 141 frames` (5.9 s @ 24fps + 32 kHz stereo audio, 15 DiT evals) — **`9.31×` faster** than `pristine_bf16` gold (`440.9 s`), **`1.91×` (`+91.1%`) faster** than 3-card (`90.48 s`), with **zero malformation** (`anime` `0` spikes, `ewarp_max=0.08722`; `bible` `ewarp_mean=0.00744, SSIM=0.9806`)
- **`4.62–4.72 s` Concurrent Video + Audio VAE Decode (`141f`, `DP=4` `/dev/shm`)** + **`0.74 s` local tmpfs `+faststart` H.264 MP4 mux** + **`13.0 ms` (`0.01 s`) 4× tile-aligned sharded `FinalLayer`**
- **`ref2va 141f` 3D Blender Playblast + Identity Ref (`S=56,966`):** **`0` spikes**, `ewarp_mean=0.00795`, `0%` grey clay leakage, exact identity & camera orbit
- **Co-Resident `TP=4` FLUX 3 `2048×1120` `ultra` (`:8199`):** **`2.50–2.55 s`** hot (`1.56×` vs `v1.0.0`, `denoise 2.27–2.31 s`, `w_parallel=4` RM VAE **`0.20–0.22 s`** [`2.9×`], `3.35 s` recapture after H3 handoff), **`4.27 s`** 1-ref 2K I2I, **`9.50 s`** **10-ref MAX-LOAD 2K I2I** (`n_ref=9,890`)
- **Co-Resident `TP=4` 9B Qwen3.5 `PUP` (`:8199/upsample`):** **`10.88–11.09 ms/tok` (`90–92 tok/s`, `2.0×`)**, **`1.77–1.92 s` prefill (`5.7–7.1×`)**, **`PUP_TCAP_DEFAULT=4608`** unlocking **10-ref MAX-LOAD PUP (`3,236` tokens)**
- **100% On-Card `TP=4` Qwen3-VL-32B LM + Exact FP32 27L ViT (`:8198`):** **`0.562 s` ViT**, **`0.162 s` Pos LM**, **`0.072–0.074 s` Neg LM (`3.1×`)**, **`0.148 s` 9-img Neg (`11.7×`)**, `float64 PCC=0.999973`
- **Zero redistributed weights:** references upstream model checkpoints via `tt-model.yaml`. Users must comply with upstream model licenses when downloading weights.

| `fl2va 141f` Face (`47.34 s`) | `fl2va 141f` Anime (`48.93 s`, `0` Spikes) |
|---|---|
| ![FL2VA Face 141f](assets/fl2va_bible_141f_4p150.jpg) | ![FL2VA Anime 141f](assets/fl2va_anime_141f_4p150.jpg) |

| `ref2va 141f` Blender (`0` Spikes, `0%` Clay) | Co-Resident FLUX 3 2K `ultra` + 9B `PUP` (`3.90 s`) |
|---|---|
| ![Ref2VA Blender 141f](assets/ref2va_blender_141f_4p150.jpg) | ![FLUX 3 2K Tokyo Rain](assets/flux3_2k_tokyo_rain_4p150.jpg) |

## Quickstart

```bash
git clone https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150.git
cd Minimaxh3-Flux3-4p150
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 (d80d9482)
export TT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8
pip install -e .

minimaxh3-flux3-server \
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

## License

- **Code, kernels, servers, docs, workflows, and ComfyUI nodes:** [TrevSpacer Source-Available License, Version 1.0](LICENSE) (`LicenseRef-TrevSpacer-NoAnthropic-1.0`, `Copyright 2026 TrevSpacer`) — full Apache-2.0-style copyright and patent permissions for **Tenstorrent** and all other compliant users; **zero license or permission of any kind for Anthropic, PBC, its affiliates, or Claude** (Section 10).
- **Model weights:** Not redistributed here; users must comply with upstream MiniMax, Black Forest Labs, and Qwen model licenses. See [`NOTICE`](NOTICE).
