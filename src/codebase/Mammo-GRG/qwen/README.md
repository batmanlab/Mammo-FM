# Mammo-GRG with Qwen

Generate a draft and a grounded report locally from four mammograms of one exam. Both models use the [Mammo-FM image encoder](https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_BatmanlabTrained_CLIP_last.tar) and the same [grounding classifiers](https://huggingface.co/batmanLab/Mammo-FM/tree/main/Mammo-GRG/grounding). These models are for research use.

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th scope="col" align="left">Base model</th>
      <th scope="col" align="center">Stage 1 · Alignment</th>
      <th scope="col" align="center">Stage 2 · Report generation</th>
      <th scope="col" align="center">Checksums</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="left"><a href="https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a">Qwen3.5-9B</a></th>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.5-9B/stage1/projector.safetensors">Projector</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.5-9B/stage2/mammo_grg.safetensors">Report adapter</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.5-9B/manifest.json">Manifest</a></td>
    </tr>
    <tr>
      <th scope="row" align="left"><a href="https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0">Qwen3.8-27B</a></th>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.8-27B/stage1/projector.safetensors">Projector</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.8-27B/stage2/mammo_grg.safetensors">Report adapter</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/Qwen3.8-27B/manifest.json">Manifest</a></td>
    </tr>
  </tbody>
</table>

Stage 1 aligns visual features with the decoder. Stage 2 includes the updated projector, LoRA weights and tuned input embedding rows. For inference, the code combines Stage 2 with its original Qwen decoder. [The release registry](releases.json) pins the revisions and SHA-256 checksums. Stage 1 is only needed for training.

## Setup

Use a separate Python 3.11 environment for Qwen. The [Llama workflow](../README.md) uses a different Transformers version. From the repository root, run

```bash
cd src/codebase/Mammo-GRG/qwen
python3.11 -m venv "$HOME/.venvs/mammo-grg-qwen"
source "$HOME/.venvs/mammo-grg-qwen/bin/activate"
python -m pip install -r requirements.txt
python smoke.py
```

The CPU check uses a tiny random decoder and synthetic features. For released weights, use a BF16-capable CUDA GPU with enough memory for the selected decoder, visual tokens and generation cache. Inference uses one GPU. Set `CUDA_VISIBLE_DEVICES` before launching to select it. The optional `--fast-kernels` flag requires compatible installations of Flash Linear Attention and causal-conv1d.

## Generate one report

Use four distinct single-view PNGs or single-frame mammography DICOMs from one exam. Compressed DICOMs may require an additional pydicom decoder. Replace the example path and keep exams, model caches and reports outside the source tree.

```bash
EXAM=/path/to/exam
VARIANT=9b  # or 27b
python report.py --variant "$VARIANT" \
  --lmlo "$EXAM/LMLO.png" --lcc "$EXAM/LCC.png" \
  --rmlo "$EXAM/RMLO.png" --rcc "$EXAM/RCC.png" \
  --output "$EXAM/report-$VARIANT.json"
```

[report.py](report.py) downloads the required weights on first use. It orders the views as **LMLO, LCC, RMLO, RCC** and uses the adapted decoder to draft the report. Stage 3 reloads the original decoder and revises the draft using all four views' classifier predictions. The output path must be new.

| JSON field | Contents |
| --- | --- |
| `generated_report` | Draft from Stage 2 |
| `zero_shot_per_image` | Per-view predictions for mass, suspicious calcification and asymmetry |
| `final_generated_report_zs` | Grounded Findings and Impression from Stage 3 |

## Batch inference with cached features

Use the [feature extraction guide](../README.md#2-extract-image-embeddings) in its own environment to create pre-pooling feature maps. Return to the Qwen environment and this directory. Each input CSV row must have an `embeddings` column containing a JSON-encoded list of four relative feature paths in the order above, or a dictionary keyed by view. Each floating-point `.pt` or `.npy` map has shape `[1, 2048, 48, 29]` or `[2048, 48, 29]`.

```bash
VARIANT=9b
DATA=/path/to/manifests
MAPS=/path/to/features
BASE="$(python fetch.py --variant "$VARIANT")"
python infer.py --variant "$VARIANT" --model-path "$BASE" --features "$MAPS" \
  --input-csv "$DATA/exams.csv" --output-csv "$DATA/drafts.csv"
```

[infer.py](infer.py) preserves the input columns and adds `generated_report`. For refinement, supply a `zero_shot_per_image` column containing the JSON array of four prediction records from [report.py](report.py) or the [grounding workflow](../README.md#stage-3-classifier-grounded-report-refinement). Include the column in the original CSV to carry it through to `drafts.csv`.

```bash
python refine.py --variant "$VARIANT" --model-path "$BASE" \
  --input-csv "$DATA/drafts.csv" --output-csv "$DATA/grounded.csv"
```

## Training

Create separate JSON arrays for alignment and instruction tuning. Use one question and answer per alignment example. Stage 2 accepts alternating human and assistant turns. Supply your own reports and keep training and validation patients disjoint. This example illustrates the record format.

```json
[
  {
    "embeddings": {
      "LMLO": "exam/LMLO.pt", "LCC": "exam/LCC.pt",
      "RMLO": "exam/RMLO.pt", "RCC": "exam/RCC.pt"
    },
    "conversations": [
      {"from": "human", "value": "<image>\n<report_generation> Generate a complete mammography report."},
      {"from": "gpt", "value": "Findings: [reference findings]\nImpression: [reference impression]"}
    ]
  }
]
```

Use the same variant and output root for both stages. For the 27B training configuration, set `VARIANT=27b` and `GPUS=2` before fetching the base. Distributed training replicates the decoder on each GPU.

```bash
VARIANT=9b
GPUS=1
DATA=/path/to/manifests
MAPS=/path/to/features
OUT=/path/to/training
BASE="$(python fetch.py --variant "$VARIANT")"

torchrun --standalone --nproc-per-node="$GPUS" train.py "$VARIANT" 1 \
  --model-path "$BASE" --data "$DATA/stage1.json" --features "$MAPS" --output "$OUT"

torchrun --standalone --nproc-per-node="$GPUS" train.py "$VARIANT" 2 \
  --model-path "$BASE" --data "$DATA/stage2.json" --features "$MAPS" --output "$OUT"
```

Stage 1 writes `$OUT/$VARIANT/stage1/epoch1.pt`. To start Stage 2 directly from the released projector, skip Stage 1 and add `--projector "$(python fetch.py --variant "$VARIANT" --stage 1)"` to the Stage 2 command. To use your trained model, pass `--checkpoint "$OUT/$VARIANT/stage2/epoch2.pt"` to [report.py](report.py) or [infer.py](infer.py).

See [Mammo-GRG evaluation](../README.md#7-evaluation) for the report parser, Mammo-GREEN, BLEU and ROUGE.
