---
license: apache-2.0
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
  - speculative-decoding
base_model:
  - MiniMaxAI/MiniMax-H3
  - Comfy-Org/MiniMax-H3
---

# TrevSpacer/Minimaxh3-Flux3-4p150

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/Minimaxh3-Flux3-4p150](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150) · **Release:** [`v1.3.0`](https://github.com/TrevSpacer/Minimaxh3-Flux3-4p150/releases/tag/v1.3.0) · **Sister 2×–3× P150 Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150)

**Unified 4× Tenstorrent Blackhole P150 K4 Mesh Engine (Floor 5)** co-hosting **all 11+ MiniMax H3 + FLUX 3 + 9B Qwen3.5 EAGLE-2 MTP PUP models simultaneously on ONE `MeshDevice(1, 4)`** (`FABRIC_1D_RING`, `num_links=2`, `4352 B` packets, `150 W` stock TDP, **`11,062.3 MiB/card` / `~44.2 GiB` total FREE DRAM**, **`0` `allocator.cpp:142` warnings**, **zero weight reloads**) — built natively on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

## Live Uncontended Silicon Speeds (4× Blackhole P150 K4 Ring, `v1.3.0`)

- **MiniMax H3 `fl2va 141f` (`1280×704`, 24fps + 32 kHz stereo audio):** **`44.25–44.64 s`** (`bible_face_closeup`, `SSIM=0.981`) / **`44.55–45.26 s`** (`anime_action_duel`, `0` spikes, `SSIM=0.984`) — **`9.96×` faster** than `pristine_bf16` gold (`440.9 s`) and **`2.04×` faster** than 3-card (`90.48 s`)
- **MiniMax H3 `ref2va 141f` Multi-Ref & MAX-LOAD:** **B1 Blender (`4p+1v+1a`) `80.90 s` hot / `119.33 s` cold (`-39.2 s` cold)**, **B2 MAX-LOAD (`9p+3v+3a`) `116.37 s` hot / `164.97 s` cold (`-30.9 s` cold)**, `0%` grey clay bleed, only `2` spikes on B2
- **Co-Resident `TP=4` 9B Qwen3.5 `PUP` + Native 1L EAGLE-2 MTP Depth-3 Tree (`:8199/upsample`):** **`4.06 ms/tok` median (`acc=3.28`)**, **`0.807 s` T2I (`1.73×`) / `0.950 s` 1-ref (`1.49×`) / `1.247 s` 10-ref (`1.22×`)** with exact WY FP32 GDN tree rollback
- **100% On-Card `TP=4` Qwen3-VL-32B LM + Exact FP32 27L ViT (`:8198`):** **`0.111 s` warm Pos (`0.176 s` HTTP, `24.2×`!)**, **`34.2 ms` `fl2va` Neg**, **`3.295 s` `9p3v` LM (`4.27×`)**, **`90.8 ms` `9p3v` Neg (`2.13×`)**, **`float64 PCC = 0.9998523` on BOTH `POS` & `NEG`**, `0` `L43` flips, `0` NaNs
- **Co-Resident `TP=4` FLUX 3 `2048×1120` `ultra` (`:8199`):** **`2.123 s` hot (`2.203 s` HTTP)** T2I (`0.146 s` 110-core FP32 `FastGN` VAE, `12.3 ms` Rust `fdeflate` PNG, **`0` `allocator.cpp:142`**), **`2.490 s` 1-ref**, **`5.749 s` dense / `4.684 s` opt-in sparse 10-ref**, **`2.149 s` post-`ref2va` B2 recapture**
- **Zero redistributed weights:** references upstream model checkpoints via `tt-model.yaml`. Users must comply with upstream model licenses when downloading weights.

| `fl2va 141f` Face (`44.25 s`) | `fl2va 141f` Anime (`44.55 s`, `0` Spikes) |
|---|---|
| ![FL2VA Face 141f](assets/fl2va_bible_141f_4p150.jpg) | ![FL2VA Anime 141f](assets/fl2va_anime_141f_4p150.jpg) |

| `ref2va 141f` Blender (`80.90 s`, `0%` Clay) | Co-Resident FLUX 3 2K `ultra` (`2.12 s`) |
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

minimaxh3-flux3-server   --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors   --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors   --profile bfp8_sparse --oncard both --tp 4 --num-links 2   --qwen3vl-ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors   --qwen3vl-port 8198 --qwen3vl-vit-device card   --flux3-model-dir /path/to/flux3-image-klein   --flux3-pup-dir /path/to/flux3-image-klein-pup   --flux3-port 8199 --flux3-warmup --flux3-bfp4-pup   --sock /tmp/tt_minimax_h3_h6.sock   --ready /tmp/tt_minimax_h3_h6.ready
```

## License

- **Code, kernels, servers, Rust crate, docs, workflows, and ComfyUI nodes:** [Apache License 2.0](LICENSE) (`Apache-2.0`, `Copyright 2026 TrevSpacer`).
- **Model weights:** Not redistributed here; users must comply with upstream MiniMax, Black Forest Labs, and Qwen model licenses. See [`NOTICE`](NOTICE).
