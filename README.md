# ZONOS3-Small ASR · 56 experts per layer

![The ASR checkpoint shrank from 35.61 to 11.12 GiB. Word error rate rose from 12.64% to 13.56% on 688 English clips. Green dots show the 56 retained experts in the first routed layer.](assets/launch.png)

**v0.1.0-rc.1** · Independent transcription release candidate for local use. This project reduces the native ZONOS3-Small NVFP4 ASR checkpoint from **35.61 GiB to 11.12 GiB** by physically selecting experts and their matching router rows. It trades some accuracy for lower weight memory. No original model or external inference service is needed for normal use.

## Get the weights

From the root of this source tree, use Python 3.12 with FFmpeg on PATH. Download the matching [weights from Hugging Face](https://huggingface.co/LilDozi/ZONOS3-Small-ASR-56-NVFP4). The loader checks the exact checkpoint listed in [checkpoint.json](checkpoint.json). If you already have the six matching files, pass their directory via `--weights` and skip the download.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install huggingface_hub==1.33.0
MODEL_ID=LilDozi/ZONOS3-Small-ASR-56-NVFP4
hf download "$MODEL_ID" lm_dense.safetensors lm_experts_nvfp4.safetensors \
  refcomp.safetensors wave_encoder.safetensors tokenizer.json selection.json \
  --local-dir weights/wide-mass-56
```

## Install and transcribe

Install **one** runtime in the active environment. The Metal path was evaluated on a 24 GB Apple M5 Pro. The Linux CUDA path was evaluated on an A100 80 GB with PyTorch 2.14.1+cu130 and Triton 3.8.0. A CUDA 13 compatible driver is needed for that build.

```sh
# Apple Silicon
python -m pip install -r requirements.txt

# Linux with NVIDIA CUDA, instead of the Metal command
python -m pip install -r requirements-cuda.txt
```

Run the integrity check once after downloading. It reads all six files and verifies every SHA-256 digest, router dimension and routed tensor shape. Routine startup checks sizes and the selection manifest.

```sh
python checkpoint.py
python transcribe.py --input recording.wav
python transcribe.py --input video.mp4 --timestamps
python transcribe.py --input podcast.mp3 --format json > transcript.json
python transcribe.py --input video.mp4 --seconds 15 --format srt > captions.srt
```

Use `--device mps` or `--device cuda:0` to select a device explicitly. Decoding runs locally. The default 30-second chunks are independent. Shorter chunks reduce working memory but may split words. The optional `--speakers` prompt is experimental and labels can change between chunks. JSON and SRT use chunk boundaries. Word-level alignment and cross-chunk speaker identity are unavailable.

The decoder checks for sustained exact token cycles and can retry a window or split it. JSON exposes retried segments. Treat a final `repeat` or `length` stop as an incomplete transcript. Exact digital silence returns empty text. Noise, music, short loops and genuine repeated speech can still cause errors. Check the audio before relying on critical names, numbers or measurements.

## Measured English accuracy

Both checkpoints used the same greedy app decoder and fixed English normalization. Lower word error rate (WER) is better. The main comparison uses 10,705 reference words in 688 short public clips on Metal. An additional 32 Jamaican clips came from two speakers already seen in development, so they are reported separately.

| Audio | Clips | Full NVFP4 | 56 experts |
|---|---:|---:|---:|
| **Primary sample** | **688** | **12.64%** | **13.56%** |
| EdAcc conversations | 384 | 14.76% | 15.02% |
| AMI headsets | 96 | 12.70% | 12.22% |
| AMI room microphones | 96 | 20.25% | 21.89% |
| FLEURS read speech | 112 | 3.61% | 6.51% |
| Separate Jamaican follow-up | 32 | 18.43% | 18.20% |

The compact checkpoint added **99 word errors**, a 0.925 percentage point increase or **7.32% relative**. It made more errors on 94 primary clips and fewer on 46. A paired bootstrap over 46 source clusters gave a 95% interval from −0.025 to +1.688 percentage points. FLEURS has no speaker IDs in this release and was resampled as one cluster. The result does not establish equivalence.

The 18 clips with digits accounted for 51 net extra word errors, including number formatting. No examples were excluded for that reason. All 720 clips on both models reached a normal stop. None triggered repetition recovery, so this panel cannot measure its effectiveness on runaway loops.

On a smaller overlapping sample on an A100, WER rose from 13.97% to 15.40% on 245 primary clips. Eleven additional Jamaican turns were kept separate. The two models shared the GPU during that replication. Results across devices are not pooled. Use `python benchmarks/audit.py` to recompute the paired comparison and intervals from per-clip edit counts without downloading weights or speech. The CSVs contain counts, not audio or transcripts.

## What's inside

| Component | Release |
|---|---|
| Logical ASR parameters | 15,154,342,152 |
| Backbone | 48 layers, 47 with routed experts |
| Experts | 2,632 total, 56 per MoE layer, top 8 selected |
| Precision | Native packed NVFP4 experts with block and global scales |
| Model files | 11,935,321,619 bytes including tokenizer and selection manifest |
| Inference | Batch one, GPU-resident experts, no CPU expert offloading |

Selection used cumulative router mass on 24 public calibration recordings. Expert IDs are ranked within each layer. The retained rows, scales and routers are sliced together. No expert merging, recovery training or new quantization was applied. The release retains the waveform encoder and audio context compressor. Speech synthesis and voice cloning are unsupported.

## Measured VRAM on Google Colab

The physical 56-expert checkpoint ran on an **NVIDIA A100-SXM4 80 GB** at batch size 1 with all experts resident on the GPU. The 256 clips were up to 21.49 seconds long.

| Measurement | VRAM | How it was measured |
|---|---:|---|
| Peak tensor memory allocated | **11.54 GiB** | Highest PyTorch allocation in the compact model's process across all 256 clips |
| Peak memory reserved | **12.12 GiB** | Highest PyTorch allocator reservation in that process across all 256 clips |
| Whole-device memory in use | **13.38 GiB** | Reading at the end of each of the final 79 clips, after the full model exited |

These measurements overlap and should not be added. The full model shared the A100 for the first 177 clips, so those whole-device readings include both models. **13.38 GiB is an end-of-clip reading.** Memory use may have peaked higher during inference.

**Hardware limits.** A 16 GB consumer GPU fit, Windows compatibility and consumer Blackwell performance remain unverified. Longer chunks, temporary workspaces and display usage can affect memory requirements. Long recordings are supported through segmentation. Evaluation is English-only. Other languages and audio domains remain unverified.

## Sources and attribution

Based on [Zyphra's weights](https://huggingface.co/Zyphra/ZONOS3-Small/tree/39209811e793187767dc8cd633aee2314c5b44ae) and [pinned reference implementation](https://github.com/Zyphra/ZONOS3-Small/tree/99ff37c7be173d4f408ccf70aa843b8043643475). This independent release is unaffiliated with Zyphra. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [release notes](CHANGELOG.md).

Evaluation used selected, resampled examples from [EdAcc](https://groups.inf.ed.ac.uk/edacc/) (Sanabria et al., CC BY-SA 4.0), [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0) and [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., CC BY 4.0). Original corpus licenses apply to their respective materials. References came from the datasets and were not individually relistened to. Overlapping voices and differences between prompts and spoken words can affect these scores.

## Rebuild and test

The normal transcription path needs only the small checkpoint. To reproduce it from the original [pinned native weights](https://huggingface.co/Zyphra/ZONOS3-Small/tree/39209811e793187767dc8cd633aee2314c5b44ae), place the five files named in [base-files.json](configs/base-files.json) in a directory called `original`. This optional procedure needs around 50 GiB of disk for both copies and temporary work. It uses the supplied 47 × 256 mask calibrated for this release. Run from the repository root with a new output directory.

```sh
python -m unittest discover -s tests
python benchmarks/audit.py
python rebuild.py original rebuilt
python transcribe.py --weights rebuilt --input recording.wav
```

The exporter copies the selected rows from each expert matrix, its scales, the router bias and the router portion of the fused projection. It checks the copied tensors, verifies the retained IDs against the release and compares the output hashes. The included mask reproduces the export. Recalibrating it on different data may yield a different model.
