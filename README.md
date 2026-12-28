<p align="center">
  <a href="https://huggingface.co/batmanLab/Mammo-FM">
    <img src="docs/mammo-fm-icon.png" alt="Mammo-FM logo: a mammogram with a pink breast cancer awareness ribbon" width="220">
  </a>
</p>

# Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting

[![PyPI v0.4.1](https://img.shields.io/badge/PyPI-v0.4.1-blue.svg)](https://pypi.org/project/mammofm/0.4.1/)
[![PyPI downloads](https://static.pepy.tech/badge/mammofm)](https://pepy.tech/projects/mammofm)
[![Paper](https://img.shields.io/badge/Paper-9cf)](https://arxiv.org/pdf/2512.00198)
[![Hugging Face](https://img.shields.io/badge/Checkpoints-Hugging%20Face-yellow)](https://huggingface.co/batmanLab/Mammo-FM)
[🇻🇳 ![VinDr PNG](https://img.shields.io/badge/VinDr%20Mammogram%20png%20images-lightblue)](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png)
[🇺🇸 ![RSNA PNG](https://img.shields.io/badge/RSNA%20Mammogram%20png%20images-lightblue)](https://huggingface.co/datasets/shawn24/RSNA-Breast-Cancer-detection-from-mammograms-PNG)
[🇨🇳 ![CMMD PNG](https://img.shields.io/badge/CMMD%20Mammography%20PNG-lightblue)](https://www.kaggle.com/datasets/shantanughosh/cmmd-mammography-png)
[🇨🇦 ![NL-Breast PNG](https://img.shields.io/badge/NL--Breast%20Screen%20PNG-lightblue)](https://www.kaggle.com/datasets/shantanughosh/nl-breast-screen-png)
[🇹🇷 ![LUMINA PNG](https://img.shields.io/badge/LUMINA%20Mammography%20PNG-lightblue)](https://www.kaggle.com/datasets/shantanughosh/lumina-mammography-png)
![Visitor Badge](https://visitor-badge.laobi.icu/badge?page_id=batmanlab.FM&right_color=%23FFA500)

## ✨ New Additions

<table width="100%" border="1" frame="box" rules="all" cellpadding="10" cellspacing="0">
  <tbody>
    <tr>
      <th width="29%" align="left">1. 🗂️ New detection datasets</th>
      <td>
        🇵🇹 <a href="https://www.kaggle.com/datasets/shantanughosh/inbreast-mammo-fm-embeddings"><strong>INbreast</strong></a> and 🇺🇸 <a href="https://www.kaggle.com/datasets/shantanughosh/cbis-ddsm-mammo-fm-embeddings"><strong>CBIS-DDSM</strong></a> join VinDr-Mammo for mass detection.
        Both datasets also support pixel-level mass segmentation.<br>
        <a href="#inbreast-and-cbis-ddsm">Datasets and embeddings</a> · <a href="#localization-results">Results and checkpoints</a>
      </td>
    </tr>
    <tr>
      <th align="left">2. 🎯 New tasks</th>
      <td>
        🧩 <a href="#mass-segmentation"><strong>Mass segmentation</strong></a> · U-Net produces a pixel-level mask.<br>
        📦 <a href="#mass-detection"><strong>Mass detection</strong></a> · Faster R-CNN with FPN returns boxes and confidence scores.<br>
        Both models use the Mammo-FM encoder and adapt the <a href="https://github.com/fuxianghuang1/VersaMammo">VersaMammo</a> architectures.<br>
        <a href="#localization-results">Segmentation and detection results</a>
      </td>
    </tr>
    <tr>
      <th align="left">3. 📝 Stronger LLMs for report generation</th>
      <td>
        We are releasing <strong>2 new RRG models</strong>, <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/Mammo-GRG/Qwen3.5-9B"><strong>Qwen3.5-9B</strong></a> and <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/Mammo-GRG/Qwen3.8-27B"><strong>Qwen3.8-27B</strong></a>, for four-view mammography report generation alongside the <strong>LLaMA 3.1 8B</strong> model described in the <a href="https://arxiv.org/abs/2512.00198">Mammo-FM paper</a>.<br>
        <a href="#rrg-checkpoints">Checkpoints</a> · <a href="src/codebase/Mammo-GRG/qwen/README.md">Run or train Qwen</a> · <a href="src/codebase/Mammo-GRG/README.md">Llama 3.1 8B workflow</a>
      </td>
    </tr>
    <tr>
      <th align="left">4. 📊 New evaluation datasets</th>
      <td>
        🇹🇷&nbsp;<a href="https://www.kaggle.com/datasets/shantanughosh/breastmammo-mammography-png"><img src="https://img.shields.io/badge/BreastMammo-894%20PNGs-BE185D?style=for-the-badge&amp;logo=kaggle&amp;logoColor=white" alt="BreastMammo on Kaggle · 894 PNGs"></a>
        🇹🇷&nbsp;<a href="https://www.kaggle.com/datasets/shantanughosh/densemammo-mammography-png"><img src="https://img.shields.io/badge/DenseMammo-2%2C480%20PNGs-0E7490?style=for-the-badge&amp;logo=kaggle&amp;logoColor=white" alt="DenseMammo on Kaggle · 2,480 PNGs"></a><br>
        <strong>BreastMammo</strong> includes 447 diagnostic cases with two views of one breast.
        <strong>DenseMammo</strong> includes 620 screening cases with four views of both breasts.<br>
        Both support evaluation of mass, microcalcification and breast density. BreastMammo also supports malignant versus benign classification.<br>
        <a href="#breastmammo-and-densemammo-downloads">Download data</a> · <a href="#breastmammo-and-densemammo-evaluation">Run evaluation</a> · <a href="#paired-view-results">Compare results</a>
      </td>
    </tr>
  </tbody>
</table>

## OOD Detection Tasks

<p align="center">
  <strong>🌍 9 datasets</strong> &nbsp; · &nbsp; <img src="docs/mammo-fm-icon.png" alt="Mammography" width="28" height="28" align="middle"> Classification on 7 datasets &nbsp; · &nbsp; 🎯 Detection on 3 &nbsp; · &nbsp; 🧩 Segmentation on 2
</p>

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th scope="col" align="left" width="25%">Dataset</th>
      <th scope="col" align="left">Tasks and labels</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="left">🇺🇸 RSNA</th>
      <td><strong>Classification:</strong> Cancer, invasive vs. non-invasive cancer, breast density (A–D)</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇻🇳 VinDr-Mammo</th>
      <td>
        <strong>Classification:</strong> Abnormality (BI-RADS 4–5 vs. 1–2), breast density (A–D), mass, suspicious calcification, architectural distortion, asymmetry, focal asymmetry, global asymmetry, suspicious lymph node, nipple retraction, skin retraction, skin thickening<br>
        <strong>Detection:</strong> Mass, suspicious calcification
      </td>
    </tr>
    <tr>
      <th scope="row" align="left">🇨🇳 CMMD</th>
      <td><strong>Classification:</strong> Cancer, mass, calcification</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇨🇦 NL-Breast</th>
      <td><strong>Classification:</strong> Cancer</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇹🇷 LUMINA</th>
      <td><strong>Classification:</strong> Cancer, breast density (A–D)</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇹🇷 BreastMammo</th>
      <td><strong>Classification:</strong> Benign vs. malignant, mass, microcalcification, breast density (A–D)</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇹🇷 DenseMammo</th>
      <td><strong>Classification:</strong> Mass, microcalcification, breast density (A–D)</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇵🇹 INbreast</th>
      <td><strong>Detection:</strong> Mass<br><strong>Segmentation:</strong> Mass</td>
    </tr>
    <tr>
      <th scope="row" align="left">🇺🇸 CBIS-DDSM</th>
      <td><strong>Detection:</strong> Mass<br><strong>Segmentation:</strong> Mass</td>
    </tr>
  </tbody>
</table>

#### ⚠️ WARNING: Before running the commands in this README, replace `/restricted/projectnb/batmanlab/shawn24/PhD` with the path to your own project/data root. This is a lab-specific example path and will not exist on other systems.

#### ⚠️ Image preparation

Use the [preprocessed downloads](#data-download) or follow the [conversion instructions](#pre-processing-images) for RSNA and VinDr. For BreastMammo and DenseMammo, keep the original 16-bit PNGs. The paired-view loader resizes them at runtime.

#### ⚠️ WARNING: If you find the `punkt_tab` error, run the following command in the python environment:

```python
import nltk

nltk.download('punkt_tab')
```

## FAQ

We follow our previous code [Mammo-CLIP](https://github.com/batmanlab/Mammo-CLIP) strictly. The Mammo-FM pretraining
entry point, downstream diagnostic evaluation workflows (linear probing and full fine-tuning), public-dataset
zero-shot evaluation, five-year risk prediction and interpretation, and Mammo-GRG report-generation component are
included in this repository.

## Table of Contents

1. [Environment Setup](#environment-setup)
   1. [Setup for paired views and localization](#setup-for-paired-views-and-localization)
2. [Python package](#python-package)
   1. [Custom zero-shot prompts](#custom-zero-shot-prompts)
3. [CLI](#cli)
4. [Data Download](#data-download)
   1. [🇵🇹 INbreast and 🇺🇸 CBIS-DDSM](#inbreast-and-cbis-ddsm)
   2. [BreastMammo and DenseMammo downloads](#breastmammo-and-densemammo-downloads)
5. [Pre-processing Images](#pre-processing-images)
6. [Pretraining Mammo-FM](#pretraining-mammo-fm)
7. [Mammo-FM (image-text alignment) Contrastive Checkpoints](#mammo-fm-image-text-alignment-contrastive-checkpoints)
8. [Evaluation (Diagnosis)](#evaluation-diagnosis)
   1. [OOD Detection Tasks](#ood-detection-tasks)
   2. [Zero-shot evaluation of Mammo-FM](#zero-shot-evaluation-of-mammo-fm)
   3. [Linear probe/Full finetune scripts](#linear-probefull-finetune-scripts)
      1. [Released downstream classification checkpoints](#released-downstream-classification-checkpoints)
   4. [BreastMammo and DenseMammo evaluation](#breastmammo-and-densemammo-evaluation)
      1. [Paired-view results](#paired-view-results)
   5. [Mass localization](#mass-localization)
      1. [Mass segmentation](#mass-segmentation)
      2. [Mass detection](#mass-detection)
      3. [Evaluate annotated images](#evaluate-annotated-images)
      4. [Localization results](#localization-results)
9. [Risk Prediction (Prognosis)](#risk-prediction-prognosis)
10. [Radiology Report Generation (Mammo-GRG)](#radiology-report-generation-mammo-grg)
    1. [RRG checkpoints](#rrg-checkpoints)
    2. [Qwen report generation](#qwen-report-generation)
11. [Citation](#citation)
12. [License and Copyright](#license-and-copyright)
13. [Contact](#contact)
14. [Contributing](#contributing)
15. [Acknowledgement](#acknowledgement)

## Environment Setup

Use [environment.yml](environment.yml) to setup the environment.

```bash
git clone git@github.com:batmanlab/Mammo-FM.git
cd Mammo-FM
conda env create --name Mammo-FM -f environment.yml
conda activate Mammo-FM
```

Mammo-FM is implemented with following specification:

* Python version: 3.9+
* PyTorch version: 2.2.2
* CUDA version: 11.8

### Setup for paired views and localization

The new research scripts require Python 3.10+ and PyTorch 2.6+. From the repository root, create a separate environment for these scripts.

```bash
python3.11 -m venv ../mammo-fm-eval
source ../mammo-fm-eval/bin/activate
python -m pip install -e . \
  -r src/codebase/paired_mammo/requirements.txt \
  -r src/codebase/localization/requirements.txt
```

The scripts use CUDA when available and accept `--device cpu`. They download the selected [Hugging Face checkpoints](https://huggingface.co/batmanLab/Mammo-FM) and verify their [SHA-256 hashes](src/codebase/downstream_weights.json). For offline use, preserve the Hub folder structure and pass `--model-dir /path/to/models --local-files-only`.

## Python package

Use Mammo-FM for preprocessing, diagnosis, prognosis and report generation easily in **7 lines of Python**
(excluding comments and blank lines).

Install with `pip install 'mammofm[report,dicom]'` (Python 3.10+, PyTorch 2.6+).
Diagnosis and embeddings use one image; prognosis and reports use four views from the same exam.
Inference accepts DICOMs or preprocessed PNGs; standalone preprocessing accepts DICOMs only.

```python
import mammofm as mf
views = {"lmlo": "LMLO.dcm", "lcc": "LCC.dcm", "rmlo": "RMLO.dcm", "rcc": "RCC.dcm"}

## Preprocess a DICOM image:
image = mf.preprocess(views["lmlo"])

## Extract image embeddings:
embeddings = mf.features(views["lmlo"], "vindr")

## Diagnosis:
diagnosis = mf.diagnosis(views["lmlo"], "vindr")

## Prognosis:
risk = mf.prognosis(views)

## Report generation:
report = mf.report_gen(views)
```

`mf.preprocess(img)` returns an in-memory, 8-bit grayscale Pillow image, **1520 pixels high × 912 wide**,
using the unified converter. It runs on CPU without model downloads; save the result with
`image.save("preprocessed.png")`.

See the [Python package guide](docs/python-package.md) for supported datasets, outputs,
GPU settings, model access and offline use. For command-line inference, see [CLI](#cli).

### Custom zero-shot prompts

Install or upgrade with `pip install --upgrade 'mammofm>=0.4.0'`, then use your own
positive and negative prompts:

```python
import mammofm as mf

Pos_label = ["There is a mass in the breast."]
Neg_label = ["There is no mass in the breast."]
positive = mf.text_embeddings(Pos_label)
negative = mf.text_embeddings(Neg_label)
image = mf.image_embeddings("mammogram.dcm", dataset="rsna")
output = mf.zero_shot(image, positive, negative)
print(output)
```

`text_embeddings` returns one projected, normalized embedding per prompt;
`image_embeddings` returns the matching image embedding for a DICOM or preprocessed PNG.
Both use the image and text weights in `Mammo-FM_BatmanlabTrained_CLIP.tar`.
The output contains `positive_cosine`, `negative_cosine`, and `score` (positive minus
negative cosine), each a list with one value per image. No sigmoid, softmax, or
probability conversion is applied. Multiple prompts are averaged within each class
after row normalization, then the class average is normalized again.

Use `image_embeddings`, not the unprojected arrays from `mf.features`, for text comparison.
The existing `mf.diagnosis` scoring is unchanged. See the
[custom-prompt guide](docs/python-package.md#custom-zero-shot-prompts) for reusable
clients, cached embeddings, and input details.

## CLI

Run the complete report-generation and risk-prediction workflow on one
four-view DICOM examination. Supply exactly one correctly labeled DICOM from
the same examination for each canonical view. This section assumes the
`mammofm` command is already available in the active environment.

```bash
EXAM_DIR="/path/to/one/exam"
OUTPUT_DIR="./outputs/exam-001"

# Run both risk models and Mammo-GRG report generation:
mammofm exam \
  --lmlo "${EXAM_DIR}/LMLO.dcm" \
  --lcc  "${EXAM_DIR}/LCC.dcm" \
  --rmlo "${EXAM_DIR}/RMLO.dcm" \
  --rcc  "${EXAM_DIR}/RCC.dcm" \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda

# After every branch succeeds, expect:
# ./outputs/exam-001/report.json      Mammo-GRG reports
# ./outputs/exam-001/risk_mayo.json   Mayo-trained 1- to 5-year probabilities
# ./outputs/exam-001/risk_bu.json     BMC-trained 1- to 5-year probabilities
#
# The same three result objects are also printed together as JSON in the
# terminal; progress messages are printed separately.
```

The risk values are direct, uncalibrated model probabilities. The default BMC
risk model is the Stage 1 MIRAI KD → Stage 2 BU outcomes checkpoint. Use
`--only risk` to run only the two risk models, `--only report` to run only
Mammo-GRG report generation, and `--overwrite` to intentionally replace
existing requested JSON files. The `--device cuda` option requires an available
CUDA GPU; omit `--device` to let the CLI select CUDA when available and CPU
otherwise.

See the [CLI guide](docs/python-package.md#four-view-report-and-risk-cli) for options,
output files and setup. All outputs are for research use only.

## Data Download

Download the PNG images for OOD evaluation below. The first five datasets are preprocessed at **1520 × 912 pixels**. For BreastMammo and DenseMammo, keep the original 16-bit PNGs. The evaluation loader resizes them at runtime.

- [🇻🇳 VinDr](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png)
- [🇺🇸 RSNA](https://huggingface.co/datasets/shawn24/RSNA-Breast-Cancer-detection-from-mammograms-PNG)
- [🇨🇳 CMMD](https://www.kaggle.com/datasets/shantanughosh/cmmd-mammography-png)
- [🇨🇦 NL-Breast Screen](https://www.kaggle.com/datasets/shantanughosh/nl-breast-screen-png)
- [🇹🇷 LUMINA](https://www.kaggle.com/datasets/shantanughosh/lumina-mammography-png)
- [🇹🇷 BreastMammo](https://www.kaggle.com/datasets/shantanughosh/breastmammo-mammography-png)
- [🇹🇷 DenseMammo](https://www.kaggle.com/datasets/shantanughosh/densemammo-mammography-png)

The Kaggle downloads for 🇹🇷 BreastMammo and 🇹🇷 DenseMammo include the annotation workbooks. If you already have the PNGs, use the individual Excel links below. The other datasets use CSVs from [`OOD_CSV`](https://huggingface.co/batmanLab/Mammo-FM/tree/main/OOD_CSV).

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th align="left">Dataset / task</th>
      <th align="left">Evaluation labels</th>
      <th align="center">Split</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🇨🇳 CMMD classification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/CMMD/merged_final_cmmd.csv"><code>merged_final_cmmd.csv</code></a></td>
      <td align="center"><code>fold</code></td>
    </tr>
    <tr>
      <td>🇨🇦 NL-Breast classification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/NL-Breast/nlbs_image_labels_v2.csv"><code>nlbs_image_labels_v2.csv</code></a></td>
      <td align="center"><code>fold</code></td>
    </tr>
    <tr>
      <td>🇹🇷 LUMINA classification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/LUMINA/lumina_metadata.csv"><code>lumina_metadata.csv</code></a></td>
      <td align="center"><code>fold</code></td>
    </tr>
    <tr>
      <td>🇺🇸 RSNA classification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/RSNA/train_folds.csv"><code>train_folds.csv</code></a></td>
      <td align="center"><code>fold</code></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr finding classification and detection</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/VinDr/vindr_detection_v1_folds.csv"><code>vindr_detection_v1_folds.csv</code></a></td>
      <td align="center"><code>split</code></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr abnormal classification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/OOD_CSV/VinDr/vindr_detection_v1_folds_abnormal.csv"><code>vindr_detection_v1_folds_abnormal.csv</code></a></td>
      <td align="center"><code>split</code></td>
    </tr>
    <tr>
      <td>🇹🇷 BreastMammo classification</td>
      <td><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/breastmammo-mammography-png/BreastMammo%2FBenign_Cases.xlsx"><code>Benign_Cases.xlsx</code></a><br><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/breastmammo-mammography-png/BreastMammo%2FMalign_Cases.xlsx"><code>Malign_Cases.xlsx</code></a></td>
      <td align="center">5 patient-disjoint folds</td>
    </tr>
    <tr>
      <td>🇹🇷 DenseMammo classification</td>
      <td><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/densemammo-mammography-png/DenseMammo%2FBenign_Cases.xlsx"><code>Benign_Cases.xlsx</code></a><br><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/densemammo-mammography-png/DenseMammo%2FMalign_Cases.xlsx"><code>Malign_Cases.xlsx</code></a></td>
      <td align="center">5 patient-disjoint folds</td>
    </tr>
  </tbody>
</table>

If you download these preprocessed PNG datasets, skip the conversion commands below.

### 🇵🇹 INbreast and 🇺🇸 CBIS-DDSM

Choose a pooled embedding for image-level analysis. Use the [localization models](#mass-localization) with preprocessed mammograms to obtain masks and boxes. Pooling removes the spatial grid these models need.

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr><th align="left">Dataset</th><th align="left">Source</th><th align="left">Mammo-FM embeddings</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>🇵🇹 INbreast</td>
      <td><a href="https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset">Release 1.0 mirror</a> · <a href="https://doi.org/10.1016/j.acra.2011.09.014">Moreira et al.</a></td>
      <td><a href="https://www.kaggle.com/datasets/shantanughosh/inbreast-mammo-fm-embeddings">410 vectors on Kaggle</a></td>
    </tr>
    <tr>
      <td>🇺🇸 CBIS-DDSM</td>
      <td><a href="https://www.cancerimagingarchive.net/collection/cbis-ddsm/">Images and annotations at TCIA</a> · <a href="https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY">Sawyer-Lee et al.</a></td>
      <td><a href="https://www.kaggle.com/datasets/shantanughosh/cbis-ddsm-mammo-fm-embeddings">2,926 vectors on Kaggle</a></td>
    </tr>
  </tbody>
</table>

Download the two files from the same Kaggle dataset. Each row in **embeddings.npy** contains 2,048 float32 values from the [Mammo-FM encoder](https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_BatmanlabTrained_CLIP.tar) after global average pooling, before CLIP projection or L2 normalization. This matches the **after_pooling** output of [mf.features](#python-package).

Use **index.csv** to find a vector by its public source key. For 🇵🇹 INbreast, pass the numeric image number before the first underscore in the DICOM filename. For 🇺🇸 CBIS-DDSM, pass the series UID, the third component of the TCIA **image file path** field.

```python
import csv
import hashlib
import numpy as np

embeddings = np.load("embeddings.npy", allow_pickle=False)
with open("index.csv", newline="") as f:
    rows = {r["image_key"]: int(r["row"]) for r in csv.DictReader(f)}

def embedding_for(source_id):
    key = hashlib.sha256(str(source_id).strip().encode("ascii")).hexdigest()
    return embeddings[rows[key]]
```

The 🇺🇸 CBIS-DDSM download covers 1,484 mass images and 1,511 calcification images. The two sets share 69 identical images, so the index maps 2,995 source entries to 2,926 vectors. The [localization results](#localization-results) use the mass subset only.

To run localization, [convert full mammograms](#unified-dicom-to-png-preprocessing) to 8-bit grayscale PNGs at 1,520 pixels high by 912 pixels wide. Apply the same crop and resize to any [evaluation masks or boxes](#evaluate-annotated-images).

### BreastMammo and DenseMammo downloads

Each Kaggle download contains the original 16-bit PNGs and both Excel workbooks. Use the individual links only if you need the annotations separately.

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th align="left">Dataset</th>
      <th align="left">Kaggle download</th>
      <th align="left">Annotation workbooks</th>
      <th align="left">Five-fold checkpoints</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🇹🇷 BreastMammo</td>
      <td><a href="https://www.kaggle.com/datasets/shantanughosh/breastmammo-mammography-png">894 PNGs + annotations</a></td>
      <td><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/breastmammo-mammography-png/BreastMammo%2FBenign_Cases.xlsx"><code>Benign_Cases.xlsx</code></a><br><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/breastmammo-mammography-png/BreastMammo%2FMalign_Cases.xlsx"><code>Malign_Cases.xlsx</code></a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo">Linear probes</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/fullfinetune_mammo_FM_image_encoder/BreastMammo">Full fine-tuning</a></td>
    </tr>
    <tr>
      <td>🇹🇷 DenseMammo</td>
      <td><a href="https://www.kaggle.com/datasets/shantanughosh/densemammo-mammography-png">2,480 PNGs + annotations</a></td>
      <td><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/densemammo-mammography-png/DenseMammo%2FBenign_Cases.xlsx"><code>Benign_Cases.xlsx</code></a><br><a href="https://api.kaggle.com/v1/datasets/download/shantanughosh/densemammo-mammography-png/DenseMammo%2FMalign_Cases.xlsx"><code>Malign_Cases.xlsx</code></a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo">Linear probes</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/fullfinetune_mammo_FM_image_encoder/DenseMammo">Full fine-tuning</a></td>
    </tr>
  </tbody>
</table>

Extract both archives under the same data directory. Keep each dataset’s `Benign_Cases.xlsx` and `Malign_Cases.xlsx` beside its `Benign/` and `Malign/` folders. The [evaluation script](#breastmammo-and-densemammo-evaluation) builds five patient-disjoint folds from the workbooks and resizes each view to **1520 high × 912 wide**.

The [original authors](https://github.com/NUBagciLab/BreastMammo) released [BreastMammo](https://osf.io/n4yr2/) and [DenseMammo](https://osf.io/4azcr/) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Pre-processing images

If you want to download the original DICOM images and preprocess them yourself, obtain them from the dataset's official source and use the unified converter below. The default output size is **1520x912** pixels (height x width).

### Unified DICOM-to-PNG preprocessing

[`src/preprocessing/preprocess_images.py`](src/preprocessing/preprocess_images.py) works with any directory of single-frame grayscale DICOM images. It has no dataset names, fixed filesystem paths, label columns, or fold requirements. It runs on CPU using NumPy, OpenCV, and pydicom; CUDA, DALI, PyTorch, and pandas are not required.

For one image in Python, use [`mf.preprocess(img)`](docs/python-package.md#standalone-dicom-preprocessing).
It uses the same default pixel-processing pipeline and returns an image without writing a file.

```bash
python src/preprocessing/preprocess_images.py \
  --input-root /path/to/dicom_images \
  --output-root /path/to/preprocessed_png \
  --height 1520 --width 912 \
  --workers 4
```

The script recursively finds `.dcm` and `.dicom` files, preserving relative directories when writing PNGs. For other filename extensions, supply `--pattern`, for example `--pattern '*'` for extensionless DICOM files in a dedicated image directory. To select files from a CSV instead, add `--csv /path/to/images.csv --path-column image_path`; the column name is configurable, and paths may be absolute or relative to `--input-root` but must remain within that root. Duplicate CSV paths are processed once.

The default pipeline is: remove a five-pixel border, correct `MONOCHROME1`, apply min-max intensity scaling, convert to uint8, apply the existing NumPy breast-extraction heuristic, and resize with OpenCV `INTER_AREA`. Use `--border 0` or `--no-breast-crop` to disable those respective steps. This preserves the legacy CPU convention, not the old GPU implementation's rounding or decoding behavior.

Intensity processing is explicit rather than inferred from a dataset name:

- `--intensity minmax` (default): raw-pixel min-max scaling, as in the original RSNA/VinDr CPU converters.
- `--intensity window --fallback percentile`: the original Canada converter's linear window-center/window-width mapping after rescale slope/intercept, with 1st/99th-percentile fallback if window metadata is absent. The fallback can be changed to `minmax`, and the quantiles with `--p-lo`/`--p-hi`. This legacy mapping is not a complete implementation of DICOM VOI LUT/window-function semantics.

Compressed DICOMs require an appropriate pydicom decoding plugin for their transfer syntax; JPEG 2000 may require compatible `pylibjpeg` and `pylibjpeg-openjpeg` installations. Decode failures, missing files, and unsupported color/multiframe inputs are recorded in a timestamped CSV under the output directory and cause a nonzero exit status. Use `--report` to choose a different new report file. Existing PNGs are not overwritten by default: `--existing overwrite` explicitly replaces them, while `--existing skip` leaves them unchanged without revalidating their preprocessing settings.

This converter does not generate labels, change train/validation/test folds, transform detection bounding boxes, or anonymize images and filenames. Keep the local processing reports private. The dataset-specific converters below remain available for reference; matching historical evaluation requires choosing the same intensity settings and input pipeline.

### Convert to PNG: RSNA

```bash
python ./src/preprocessing/preprocess_image_to_png_kaggle.py \
  --phase="train" \
  --height=1520 \
  --width=912 \
  --base_folder="/restricted/projectnb/batmanlab/shawn24/PhD/RSNA_Breast_Imaging/Dataset/RSNA_Cancer_Detection"
```

### Convert to PNG: VinDr

```bash
python ./src/preprocessing/preprocess_image_to_png_vindr.py \
  --height=1520 \
  --width=912 \
  --base_folder="/restricted/projectnb/batmanlab/shawn24/PhD/RSNA_Breast_Imaging/Dataset/External/Vindr/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0"
```

The legacy RSNA converter writes to `<base_folder>/mammo_clip/train_images_png`, and the legacy VinDr converter writes to `<base_folder>/mammo_clip/images_png`. The unified converter writes to your explicit `--output-root`. Point `IMG_DIR` to the generated PNG directory when running an evaluation. Alternatively, use the preprocessed dataset downloads above.

## Pretraining Mammo-FM

The pretraining workflow uses the EfficientNet-B5 detector image encoder and a ModernBERT text encoder with a maximum
sequence length of 2,048 tokens. The configuration combines two image-text datasets and one image-label dataset. These
neutral dataset labels describe the type of supervision expected by the loader and do not identify an institution.

> **Text-encoder initialization:** Before starting pretraining, download the
> [ModernBERT checkpoint](https://huggingface.co/batmanLab/Mammo-FM/tree/main/text_encoders/modernbert_mlm_5epochs)
> used to initialize the Mammo-FM text encoder. This domain-adapted checkpoint was fine-tuned on in-house radiology
> reports. The reports themselves are not distributed with the checkpoint.

Keep checkpoints and other run artifacts outside the Mammo-FM source repository. For example, download the text
encoder into `Mammo-FM-Test-check`:

```bash
MAMMO_FM_ASSET_DIR="/restricted/projectnb/batmanlab/shawn24/PhD/Mammo-FM-Test-check"

huggingface-cli download batmanLab/Mammo-FM \
  --include "text_encoders/modernbert_mlm_5epochs/*" \
  --local-dir "${MAMMO_FM_ASSET_DIR}"

export MAMMO_FM_MODERNBERT_DIR="${MAMMO_FM_ASSET_DIR}/text_encoders/modernbert_mlm_5epochs"
```

Set the training-data locations and an external output directory. The image-label CSV is expected to contain the image
paths used by its records, so it does not require a separate image-root variable.

```bash
export MAMMO_FM_IMAGE_TEXT_1_IMAGE_DIR="/path/to/image-text-dataset-1/images"
export MAMMO_FM_IMAGE_TEXT_1_CSV="/path/to/image-text-dataset-1/training.csv"
export MAMMO_FM_IMAGE_LABEL_CSV="/path/to/image-label-dataset/training.csv"
export MAMMO_FM_IMAGE_TEXT_2_IMAGE_DIR="/path/to/image-text-dataset-2/images"
export MAMMO_FM_IMAGE_TEXT_2_CSV="/path/to/image-text-dataset-2/training.csv"
export MAMMO_FM_OUTPUT_DIR="${MAMMO_FM_ASSET_DIR}/pretraining/b5_modernbert_2048"
```

From the repository root and with the Mammo-FM environment activated, submit the two-GPU SGE job using the
[`b5_det_2048.sh`](src/scripts/breast-clip-train/mammo_fm/b5_det_2048.sh) launcher:

```bash
mkdir -p "${MAMMO_FM_OUTPUT_DIR}/logs"
qsub -V -o "${MAMMO_FM_OUTPUT_DIR}/logs" \
  src/scripts/breast-clip-train/mammo_fm/b5_det_2048.sh
```

On an interactive node where two GPUs have already been allocated, run the same launcher directly:

```bash
bash src/scripts/breast-clip-train/mammo_fm/b5_det_2048.sh
```

## Mammo-FM (image-text alignment) Contrastive Checkpoints

Following are the pre-training checkpoints of Mammo-FM:

<table border="1" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th align="left">Model architecture</th>
      <th align="left">Checkpoints (Hugging Face)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Best Checkpoint — Mammo-FM (4 institutions, 140k patients, 821k mammograms)</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_BatmanlabTrained_CLIP.tar">Mammo-FM_BatmanlabTrained_CLIP.tar</a></td>
    </tr>
    <tr>
      <td>Last Epoch checkpoint — Mammo-FM image encoder used by Mammo-GRG</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_BatmanlabTrained_CLIP_last.tar">Mammo-FM_BatmanlabTrained_CLIP_last.tar</a></td>
    </tr>
    <tr>
      <td>Checkpoint — Mammo-FM (Mayo only, 77k patients, 465k mammograms)</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_ASU_Trained_CLIP.tar">Mammo-FM_ASU_Trained_CLIP.tar</a></td>
    </tr>
  </tbody>
</table>

## Evaluation (Diagnosis)

### Zero-shot evaluation of Mammo-FM

For BreastMammo and DenseMammo, use [paired-view evaluation](#breastmammo-and-densemammo-evaluation) with `zs`.

The B5 zero-shot workflow evaluates the Mammo-FM checkpoint on CMMD, NL-Breast, 🇹🇷 LUMINA, RSNA, and the VinDr
finding and abnormality tasks. It uses the same prompt ensembles as the official evaluation and writes per-image scores
and JSON metrics outside the source repository.

First download both the [Mammo-FM checkpoint](#mammo-fm-image-text-alignment-contrastive-checkpoints) and the
[domain-adapted ModernBERT checkpoint](#pretraining-mammo-fm) into `Mammo-FM-Test-check`. Then set the public-dataset
roots. Each root must contain the preprocessed PNG directory and corresponding evaluation CSV described in
[Data Download](#data-download).

```bash
export MAMMO_FM_REPO_ROOT="$(pwd)"
export MAMMO_FM_ASSET_DIR="/restricted/projectnb/batmanlab/shawn24/PhD/Mammo-FM-Test-check"
export MAMMO_FM_CLIP_CKPT="${MAMMO_FM_ASSET_DIR}/Mammo-FM_BatmanlabTrained_CLIP.tar"
export MAMMO_FM_MODERNBERT_DIR="${MAMMO_FM_ASSET_DIR}/text_encoders/modernbert_mlm_5epochs"
export MAMMO_FM_ZERO_SHOT_DIR="${MAMMO_FM_ASSET_DIR}/zero_shot/b5"

export MAMMO_FM_CMMD_DATA_DIR="/path/to/ChineseMammoDataset"
export MAMMO_FM_NL_BREAST_DATA_DIR="/path/to/NL-Breast-Screen-data"
export MAMMO_FM_LUMINA_DATA_DIR="/path/to/LUMINA"
export MAMMO_FM_RSNA_DATA_DIR="/path/to/RSNA_Breast_Imaging/Dataset"
```

From the repository root, with the `Mammo-FM` environment activated, run the local
[`b5.sh`](src/scripts/zero_shot/mammo_fm/b5.sh) launcher:

```bash
bash src/scripts/zero_shot/mammo_fm/b5.sh
```

The evaluation uses fold 0 for CMMD, NL-Breast, and RSNA; the official `test` split for both VinDr tasks; and all
🇹🇷 LUMINA images, matching the original zero-shot workflow. Outputs are written to `${MAMMO_FM_ZERO_SHOT_DIR}` and
include `df_zs_<dataset>.csv`, `results-<dataset>.json`, the resolved configuration, and the evaluation log. No model
weights or evaluation outputs are stored inside the Mammo-FM repository.

### Linear probe/Full finetune scripts

For BreastMammo and DenseMammo, use the [paired-view launcher](#breastmammo-and-densemammo-evaluation) with `lp` or `ft`.

Dataset-specific bash entrypoints are available in [`src/scripts`](src/scripts). Set the shared environment variables
described below, then run the linked launcher for the required experiment. Completed checkpoints, SCC logs, prediction
tables, and release metadata are available in the [released downstream classification checkpoints](#released-downstream-classification-checkpoints).

#### Released downstream classification checkpoints

[Linear probing](https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder) freezes the Mammo-FM image encoder.
[Full fine-tuning](https://huggingface.co/batmanLab/Mammo-FM/tree/main/fullfinetune_mammo_FM_image_encoder) updates the encoder and classification head.

For RSNA, VinDr, CMMD, NL-Breast and 🇹🇷 LUMINA, we used the full training split, seed 10 and fold 0, and selected checkpoints by validation AUROC.
The RSNA and VinDr density, RSNA invasive subtype and CMMD models trained for 15 epochs. The remaining models for these five datasets trained for nine epochs.

**BreastMammo and DenseMammo** use five patient-disjoint test folds. Each fold has one linear probe per task and one fine-tuned model covering all listed tasks. The [paired-view launcher](#breastmammo-and-densemammo-evaluation) downloads the weights for all five folds automatically.

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th align="left">Dataset</th>
      <th align="left">Task</th>
      <th align="left">Linear-probe checkpoint</th>
      <th align="left">Full-finetuning checkpoint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🇺🇸 RSNA</td>
      <td>Cancer</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/rsna/cancer_classification/checkpoint/mammo_fm_rsna_cancer_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/rsna/cancer_classification/checkpoint/mammo_fm_rsna_cancer_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇺🇸 RSNA</td>
      <td>Density A/B/C/D</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/rsna/density_classification/portrait_15epochs/checkpoint/mammo_fm_rsna_density_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/rsna/density_classification/portrait_15epochs/checkpoint/mammo_fm_rsna_density_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇺🇸 RSNA</td>
      <td>Invasive vs non-invasive (cancer-positive cases)</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/rsna/invasive_cancer_classification/portrait_15epochs/checkpoint/mammo_fm_rsna_invasive_cancer_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/rsna/invasive_cancer_classification/portrait_15epochs/checkpoint/mammo_fm_rsna_invasive_cancer_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Density A/B/C/D</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/vindr/density_classification/portrait_15epochs/checkpoint/mammo_fm_vindr_density_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/vindr/density_classification/portrait_15epochs/checkpoint/mammo_fm_vindr_density_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Abnormality</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/vindr/abnormality_classification/checkpoint/mammo_fm_vindr_abnormality_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/vindr/abnormality_classification/checkpoint/mammo_fm_vindr_abnormality_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Mass</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/vindr/mass_classification/checkpoint/mammo_fm_vindr_mass_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/vindr/mass_classification/checkpoint/mammo_fm_vindr_mass_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Suspicious calcification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/vindr/suspicious_calcification_classification/checkpoint/mammo_fm_vindr_suspicious_calcification_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/vindr/suspicious_calcification_classification/checkpoint/mammo_fm_vindr_suspicious_calcification_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇨🇳 CMMD</td>
      <td>Cancer</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/cmmd/cancer_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_cancer_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/cmmd/cancer_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_cancer_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇨🇳 CMMD</td>
      <td>Mass</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/cmmd/mass_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_mass_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/cmmd/mass_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_mass_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇨🇳 CMMD</td>
      <td>Calcification</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/cmmd/calcification_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_calcification_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/cmmd/calcification_classification/portrait_15epochs/checkpoint/mammo_fm_cmmd_calcification_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇨🇦 NL-Breast</td>
      <td>Cancer</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/nl_breast/cancer_classification/checkpoint/mammo_fm_nl_breast_cancer_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/nl_breast/cancer_classification/checkpoint/mammo_fm_nl_breast_cancer_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇹🇷 LUMINA</td>
      <td>Cancer</td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/linear_probe_mammo_FM_image_encoder/lumina/cancer_classification/checkpoint/mammo_fm_lumina_cancer_linear_probe_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
      <td><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/lumina/cancer_classification/checkpoint/mammo_fm_lumina_cancer_full_finetune_seed10_fold0_best_validation_auroc.pth">Checkpoint</a></td>
    </tr>
    <tr>
      <td>🇹🇷 BreastMammo</td>
      <td>Benign vs. malignant<br>Mass<br>Microcalcification<br>Density A/B/C/D</td>
      <td>Folds <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo/fold_0">0</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo/fold_1">1</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo/fold_2">2</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo/fold_3">3</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/BreastMammo/fold_4">4</a></td>
      <td>Folds <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/BreastMammo/fold_0/best.pt">0</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/BreastMammo/fold_1/best.pt">1</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/BreastMammo/fold_2/best.pt">2</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/BreastMammo/fold_3/best.pt">3</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/BreastMammo/fold_4/best.pt">4</a></td>
    </tr>
    <tr>
      <td>🇹🇷 DenseMammo</td>
      <td>Mass<br>Microcalcification<br>Density A/B/C/D</td>
      <td>Folds <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo/fold_0">0</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo/fold_1">1</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo/fold_2">2</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo/fold_3">3</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/linear_probe_mammo_FM_image_encoder/DenseMammo/fold_4">4</a></td>
      <td>Folds <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/DenseMammo/fold_0/best.pt">0</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/DenseMammo/fold_1/best.pt">1</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/DenseMammo/fold_2/best.pt">2</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/DenseMammo/fold_3/best.pt">3</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/fullfinetune_mammo_FM_image_encoder/DenseMammo/fold_4/best.pt">4</a></td>
    </tr>
  </tbody>
</table>

For 🇵🇹 INbreast, 🇺🇸 CBIS-DDSM and 🇻🇳 VinDr-Mammo, see the [mass detection and segmentation checkpoints](#localization-results).

Download both released classifier collections to the external asset directory with:

```bash
MAMMO_FM_ASSET_DIR="/restricted/projectnb/batmanlab/shawn24/PhD/Mammo-FM-Test-check"

huggingface-cli download batmanLab/Mammo-FM \
  --include "linear_probe_mammo_FM_image_encoder/**" \
            "fullfinetune_mammo_FM_image_encoder/**" \
  --local-dir "${MAMMO_FM_ASSET_DIR}"
```

Download the primary Mammo-FM checkpoint into the external test directory:

```bash
MAMMO_FM_ASSET_DIR="/restricted/projectnb/batmanlab/shawn24/PhD/Mammo-FM-Test-check"

huggingface-cli download batmanLab/Mammo-FM \
  Mammo-FM_BatmanlabTrained_CLIP.tar \
  --local-dir "${MAMMO_FM_ASSET_DIR}"

export MAMMO_FM_CLIP_CKPT="${MAMMO_FM_ASSET_DIR}/Mammo-FM_BatmanlabTrained_CLIP.tar"
```

Both linear-probe and full-finetuning jobs request `-pe omp 4`. Linear probes request `-l mem_per_core=4G` (16 GB total host memory); full fine-tuning requests `-l mem_per_core=8G` (32 GB total).

All diagnosis classification inputs use **1520 pixels high × 912 pixels wide**, for every dataset and for
training, validation, testing, and zero-shot inference. 


#### Density and invasive versus non-invasive cancer

The [density/subtype launcher](src/scripts/submit_density_invasive.sh) trains both linear probes and fully fine-tuned
models from **`Mammo-FM_BatmanlabTrained_CLIP.tar`**, with 15 epochs,
seed 10, and all available training data. SGE requests `gpu_c=7.0` for linear probes and `gpu_c=8.0` for full fine-tuning;
each job requests one GPU, four CPU slots, and 24 hours. Linear probes request 4 GB RAM per slot (16 GB total), while full fine-tuning requests 8 GB per slot (32 GB total). 


```bash
export MAMMO_FM_EVAL_DIR="/path/to/Mammo-FM-Test-check/downstream_eval/portrait_density_invasive"
export LUMINA_DENSITY_METADATA="${MAMMO_FM_EVAL_DIR}/metadata/lumina_density.csv"
python src/scripts/prepare_lumina_density.py \
  --images-csv /path/to/LUMINA/lumina_metadata.csv \
  --benign-xlsx /path/to/LUMINA/Benign_Cases.xlsx \
  --malign-xlsx /path/to/LUMINA/Malign_Cases.xlsx \
  --output "${LUMINA_DENSITY_METADATA}"

export MAMMO_FM_CLIP_CKPT="/path/to/Mammo-FM-Test-check/Mammo-FM_BatmanlabTrained_CLIP.tar"
export MAMMO_FM_CONDA_ENV="/path/to/your/classification-conda-env"
bash src/scripts/submit_density_invasive.sh
```

Set the dataset roots in the launcher for your installation. It also submits new CMMD cancer/mass/calcification
LP/FT runs using the corrected portrait geometry; set `RERUN_CMMD=0` to omit those reruns. Use `DRY_RUN=1` to preview
jobs. Checkpoints, four-class probability CSVs, logs, and completion metadata stay in the external output directory.
These newly trained endpoints are not automatically added to the published Python package or Hugging Face release.

#### Downstream launcher table

<table border="1" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th align="left">Dataset</th>
      <th align="left">Task and default targets</th>
      <th align="left">Launcher</th>
      <th align="left">Run command</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🇺🇸 RSNA</td>
      <td>Classification: cancer</td>
      <td><a href="src/scripts/rsna_classification_run.sh"><code>rsna_classification_run.sh</code></a></td>
      <td><code>bash src/scripts/rsna_classification_run.sh</code></td>
    </tr>
    <tr>
      <td>🇨🇳 CMMD</td>
      <td>Classification: cancer, mass, calcification</td>
      <td><a href="src/scripts/cmmd_classification_run.sh"><code>cmmd_classification_run.sh</code></a></td>
      <td><code>bash src/scripts/cmmd_classification_run.sh</code></td>
    </tr>
    <tr>
      <td>🇨🇦 NL-Breast</td>
      <td>Classification: cancer</td>
      <td><a href="src/scripts/nl_breast_classification_run.sh"><code>nl_breast_classification_run.sh</code></a></td>
      <td><code>bash src/scripts/nl_breast_classification_run.sh</code></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Classification: abnormality</td>
      <td><a href="src/scripts/vindr_abnormal_classification_run.sh"><code>vindr_abnormal_classification_run.sh</code></a></td>
      <td><code>bash src/scripts/vindr_abnormal_classification_run.sh</code></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>Finding classification: mass, suspicious calcification, asymmetry</td>
      <td><a href="src/scripts/vindr_classification_run.sh"><code>vindr_classification_run.sh</code></a></td>
      <td><code>bash src/scripts/vindr_classification_run.sh</code></td>
    </tr>
    <tr>
      <td>🇻🇳 VinDr</td>
      <td>RetinaNet detection: mass, suspicious calcification</td>
      <td><a href="src/scripts/vindr_detection_run.sh"><code>vindr_detection_run.sh</code></a></td>
      <td><code>bash src/scripts/vindr_detection_run.sh</code></td>
    </tr>
    <tr>
      <td>🇹🇷 BreastMammo<br>🇹🇷 DenseMammo</td>
      <td>Paired-view classification</td>
      <td><a href="src/scripts/run_paired.py"><code>run_paired.py</code></a></td>
      <td><a href="#breastmammo-and-densemammo-evaluation">Prepare folds and run ZS, LP or FT</a></td>
    </tr>
    <tr>
      <td>🇵🇹 INbreast<br>🇺🇸 CBIS-DDSM</td>
      <td>U-Net mass segmentation</td>
      <td><a href="src/codebase/localization/run.py"><code>localization/run.py</code></a></td>
      <td><a href="#mass-segmentation">Predict a mask</a></td>
    </tr>
    <tr>
      <td>🇵🇹 INbreast<br>🇺🇸 CBIS-DDSM<br>🇻🇳 VinDr-Mammo</td>
      <td>Faster R-CNN/FPN mass detection</td>
      <td><a href="src/codebase/localization/run.py"><code>localization/run.py</code></a></td>
      <td><a href="#mass-detection">Predict bounding boxes</a></td>
    </tr>
  </tbody>
</table>

The blocks below are single-run examples that mirror those scripts. Update paths for your environment and pick the
checkpoint you want to evaluate. `_lp` and `_ft` denotes linear probing and full finetuning respectively for `--arch`
parameter. Run these commands from the Mammo-FM repository root. All Python entrypoints, configs, and qsub templates
used by the launchers are resolved from this repository; no separate downstream codebase is required.

Keep downloaded checkpoints and evaluation artifacts outside the source repository:

```bash
export MAMMO_FM_REPO_ROOT="$(pwd)"
export MAMMO_FM_ASSET_DIR="/restricted/projectnb/batmanlab/shawn24/PhD/Mammo-FM-Test-check"
export MAMMO_FM_CLIP_CKPT="${MAMMO_FM_ASSET_DIR}/Mammo-FM_BatmanlabTrained_CLIP.tar"
export MAMMO_FM_EVAL_DIR="${MAMMO_FM_ASSET_DIR}/evaluation"
export MAMMO_FM_CONDA_ENV="Mammo-FM"
```

#### RSNA classification

```bash
DATASET_NAME="RSNA"
CLIP_CKPT="${MAMMO_FM_CLIP_CKPT}"
DATA_DIR="/restricted/projectnb/batmanlab/shared/Data/RSNA_Breast_Imaging/Dataset"
IMG_DIR="RSNA_Cancer_Detection/train_images_png"
CSV_FILE="RSNA_Cancer_Detection/train_folds.csv"
EXTRA_ARGS="--label 'cancer' --n_folds 1"
LABEL="cancer"

python "${MAMMO_FM_REPO_ROOT}/src/codebase/train_classifier.py" \
  --tensorboard-path "${MAMMO_FM_EVAL_DIR}/tensorboard" \
  --checkpoints "${MAMMO_FM_EVAL_DIR}/checkpoints" \
  --output_path "${MAMMO_FM_EVAL_DIR}/outputs" \
  --data-dir "$DATA_DIR" \
  --img-dir "$IMG_DIR" \
  --csv-file "$CSV_FILE" \
  --data_frac "1.0" \
  --dataset "$DATASET_NAME" \
  --arch "breast_clip_det_b5_period_n_lp" \
  --clip_chk_pt_path "$CLIP_CKPT" \
  --epochs 15 \
  --batch-size 2 \
  --num-workers 2 \
  --lr 5e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 1 \
  --print-freq 500 \
  --log-freq 500 \
  --running-interactive 'y' \
  --weighted-BCE 'y' \
  --balanced-dataloader 'n' \
  --label "$LABEL" \
  --n_folds 1
```

#### VinDr classification (abnormal)

```bash
DATASET_NAME="VINDR"
CLIP_CKPT="${MAMMO_FM_CLIP_CKPT}"
DATA_DIR="/restricted/projectnb/batmanlab/shared/Data/RSNA_Breast_Imaging/Dataset"
IMG_DIR="External/Vindr/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/images_png"
CSV_FILE="External/Vindr/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/vindr_detection_v1_folds_abnormal.csv"
TASK_TYPE="classification"
WEIGHTED_BCE="n"
LABEL="abnormal"
EXTRA_ARGS="--label 'abnormal' --n_folds 1"

python "${MAMMO_FM_REPO_ROOT}/src/codebase/train_classifier.py" \
  --tensorboard-path "${MAMMO_FM_EVAL_DIR}/tensorboard" \
  --checkpoints "${MAMMO_FM_EVAL_DIR}/checkpoints" \
  --output_path "${MAMMO_FM_EVAL_DIR}/outputs" \
  --data-dir "$DATA_DIR" \
  --img-dir "$IMG_DIR" \
  --csv-file "$CSV_FILE" \
  --data_frac "1.0" \
  --dataset "$DATASET_NAME" \
  --arch "breast_clip_det_b5_period_n_lp" \
  --clip_chk_pt_path "$CLIP_CKPT" \
  --epochs 15 \
  --batch-size 2 \
  --num-workers 2 \
  --lr 5e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 1 \
  --print-freq 500 \
  --log-freq 500 \
  --running-interactive 'n' \
  --weighted-BCE 'y' \
  --balanced-dataloader 'n' \
  --label "$LABEL" \
  --n_folds 1
```

#### CMMD classification (cancer)

```bash
DATASET_NAME="CMMD"
CLIP_CKPT="${MAMMO_FM_CLIP_CKPT}"
DATA_DIR="/restricted/projectnb/batmanlab/shawn24/Additional_Breast_data/ChineseMammoDataset"
IMG_DIR="cmmd_png"
CSV_FILE="cmmd_png/merged_final_cmmd.csv"
TASK_TYPE="classification"
WEIGHTED_BCE="n"
LABEL="cancer"
EXTRA_ARGS="--label 'cancer' --n_folds 1"

python "${MAMMO_FM_REPO_ROOT}/src/codebase/train_classifier.py" \
  --tensorboard-path "${MAMMO_FM_EVAL_DIR}/tensorboard" \
  --checkpoints "${MAMMO_FM_EVAL_DIR}/checkpoints" \
  --output_path "${MAMMO_FM_EVAL_DIR}/outputs" \
  --data-dir "$DATA_DIR" \
  --img-dir "$IMG_DIR" \
  --csv-file "$CSV_FILE" \
  --data_frac "1.0" \
  --dataset "$DATASET_NAME" \
  --inference_mode "y" \
  --arch "breast_clip_det_b5_period_n_ft" \
  --clip_chk_pt_path "$CLIP_CKPT" \
  --epochs 15 \
  --batch-size 8 \
  --num-workers 2 \
  --lr 5e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 1 \
  --print-freq 500 \
  --log-freq 500 \
  --running-interactive 'n' \
  --weighted-BCE 'y' \
  --balanced-dataloader 'n' \
  --label "$LABEL" \
  --n_folds 1
```

#### NL-Breast classification (cancer)

```bash
DATASET_NAME="NLBreast"
CLIP_CKPT="${MAMMO_FM_CLIP_CKPT}"
DATA_DIR="/restricted/projectnb/batmanlab/shared/Data/NL-Breast-Screen-data"
IMG_DIR="NLBS_Data_png_v1"
CSV_FILE="nlbs_image_labels_v2.csv"
TASK_TYPE="classification"
WEIGHTED_BCE="n"
LABEL="cancer"
EXTRA_ARGS="--label 'cancer' --n_folds 1"

python "${MAMMO_FM_REPO_ROOT}/src/codebase/train_classifier.py" \
  --tensorboard-path "${MAMMO_FM_EVAL_DIR}/tensorboard" \
  --checkpoints "${MAMMO_FM_EVAL_DIR}/checkpoints" \
  --output_path "${MAMMO_FM_EVAL_DIR}/outputs" \
  --data-dir "$DATA_DIR" \
  --img-dir "$IMG_DIR" \
  --csv-file "$CSV_FILE" \
  --data_frac "1.0" \
  --dataset "$DATASET_NAME" \
  --arch "breast_clip_det_b5_period_n_ft" \
  --clip_chk_pt_path "$CLIP_CKPT" \
  --epochs 15 \
  --batch-size 8 \
  --num-workers 2 \
  --lr 5e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 1 \
  --print-freq 500 \
  --log-freq 500 \
  --running-interactive 'y' \
  --weighted-BCE 'y' \
  --balanced-dataloader 'n' \
  --label "$LABEL" \
  --n_folds 1
```

#### VinDr detection (Mass)

This example uses RetinaNet. For the VersaMammo-inspired Faster R-CNN/FPN checkpoints, see [mass detection](#mass-detection).

```bash
DATASET_NAME="ViNDr"
DATA_DIR="/restricted/projectnb/batmanlab/shared/Data/RSNA_Breast_Imaging/Dataset"
IMG_DIR="External/Vindr/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/images_png"
CSV_FILE="External/Vindr/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/vindr_detection_v1_folds.csv"
TASK_TYPE="Detection"


CLIP_CKPT="${MAMMO_FM_CLIP_CKPT}"
LABEL="Mass"
ARCH="breast_clip_det_b5"

python "${MAMMO_FM_REPO_ROOT}/src/codebase/train_detector.py" \
  --tensorboard-path "${MAMMO_FM_EVAL_DIR}/tensorboard" \
  --checkpoints "${MAMMO_FM_EVAL_DIR}/checkpoints" \
  --output_path "${MAMMO_FM_EVAL_DIR}/outputs" \
  --data-dir "$DATA_DIR" \
  --img-dir "$IMG_DIR" \
  --csv-file "$CSV_FILE" \
  --dataset "$DATASET_NAME" \
  --arch "$ARCH" \
  --epochs 120 \
  --batch-size 7 \
  --freeze_backbone "n" \
  --data_frac 1.0 \
  --concepts "$LABEL" \
  --clip_chk_pt_path "$CLIP_CKPT" \
  --print-freq 5000 \
  --log-freq 300 \
  --running-interactive 'n' \
  --focal-alpha 0.25 \
  --focal-gamma 2.0 \
  --score-threshold 0.2
```

### BreastMammo and DenseMammo evaluation

The [paired-view launcher](src/scripts/run_paired.py) uses the original Mammo-FM image encoder and averages CC and MLO features for each breast. BreastMammo provides the annotated breast. DenseMammo uses both breasts for density and only the annotated side for mass and microcalcification.

Complete the [environment setup](#setup-for-paired-views-and-localization) and [dataset downloads](#breastmammo-and-densemammo-downloads). Set `DATA` to the directory containing `BreastMammo/` and `DenseMammo/`. Run the following from the repository root to evaluate the released models without training.

```bash
DATA="/path/to/datasets"
OUT="../mammo-fm-results"

for name in BreastMammo DenseMammo; do
  dataset=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
  images="$DATA/$name"
  manifest="$OUT/$name/folds.json"
  if [ ! -f "$manifest" ]; then
    python src/scripts/run_paired.py prepare --dataset "$dataset" \
      --images "$images" --labels "$images" --manifest "$manifest" || break
  fi
  for mode in zs lp ft; do
    python src/scripts/run_paired.py "$mode" --dataset "$dataset" \
      --images "$images" --manifest "$manifest" --output "$OUT/$name/$mode" || break 2
  done
done
```

Use just `zs`, `lp` or `ft` in the inner loop to run one method. Each method writes `metrics.json` and per-fold predictions under its output directory. The released probes and fine-tuned models require the original patient assignments and labels. If you move the workbooks, point `--labels` to their directory.

#### Paired-view results

We pool zero-shot (ZS) and linear probing (LP) predictions across five patient-disjoint test folds. Each case contributes once per task with an available label.

Binary classification uses AUROC and average precision (AUPRC). BreastMammo has one missing microcalcification label. DenseMammo has finding labels for 89 of its 620 cases.

<table width="100%" border="1" frame="box" rules="all" cellpadding="10" cellspacing="0">
  <thead>
    <tr>
      <th scope="col" align="center">Dataset</th>
      <th scope="col" align="center">Task</th>
      <th scope="col" align="center">Cases</th>
      <th scope="col" align="center">ZS AUROC</th>
      <th scope="col" align="center">ZS AUPRC</th>
      <th scope="col" align="center">LP AUROC</th>
      <th scope="col" align="center">LP AUPRC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">🇹🇷 BreastMammo</td>
      <td align="left">Mass</td>
      <td align="right">447</td>
      <td align="right">0.8259</td>
      <td align="right">0.8349</td>
      <td align="right">0.8180</td>
      <td align="right">0.8295</td>
    </tr>
    <tr>
      <td align="left">🇹🇷 BreastMammo</td>
      <td align="left">Microcalcification</td>
      <td align="right">446</td>
      <td align="right">0.7508</td>
      <td align="right">0.5177</td>
      <td align="right">0.8422</td>
      <td align="right">0.6762</td>
    </tr>
    <tr>
      <td align="left">🇹🇷 BreastMammo</td>
      <td align="left">Malignant vs benign</td>
      <td align="right">447</td>
      <td align="right">0.3824</td>
      <td align="right">0.2954</td>
      <td align="right">0.9326</td>
      <td align="right">0.9231</td>
    </tr>
    <tr>
      <td align="left">🇹🇷 DenseMammo</td>
      <td align="left">Mass</td>
      <td align="right">89</td>
      <td align="right">0.7745</td>
      <td align="right">0.8249</td>
      <td align="right">0.6780</td>
      <td align="right">0.7128</td>
    </tr>
    <tr>
      <td align="left">🇹🇷 DenseMammo</td>
      <td align="left">Microcalcification</td>
      <td align="right">89</td>
      <td align="right">0.6456</td>
      <td align="right">0.6440</td>
      <td align="right">0.5364</td>
      <td align="right">0.5005</td>
    </tr>
  </tbody>
</table>

##### Breast density accuracy (classes A–D)

<table border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th scope="col" align="left" width="160">Dataset</th>
      <th scope="col" align="center" width="80">Cases</th>
      <th scope="col" align="center" width="140">Zero-shot</th>
      <th scope="col" align="center" width="140">Linear probe</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">🇹🇷 BreastMammo</td>
      <td align="center">447</td>
      <td align="center">62.86%</td>
      <td align="center">80.54%</td>
    </tr>
    <tr>
      <td align="left">🇹🇷 DenseMammo</td>
      <td align="center">620</td>
      <td align="center">51.77%</td>
      <td align="center">86.45%</td>
    </tr>
  </tbody>
</table>

### Mass localization

Motivated by [VersaMammo](https://github.com/fuxianghuang1/VersaMammo), we paired the Mammo-FM EfficientNet-B5 encoder with a U-Net decoder for segmentation and Faster R-CNN with FPN for detection. The [localization runner](src/codebase/localization/run.py) loads the complete model for the requested dataset and task.

Follow the [environment setup](#setup-for-paired-views-and-localization). For single-image prediction, use an **8-bit grayscale PNG, 1520 pixels high × 912 wide**. The [unified converter](#unified-dicom-to-png-preprocessing) accepts DICOM inputs. Choose a new output directory for each run.

#### Mass segmentation

Select 🇵🇹 `INbreast` or 🇺🇸 `CBIS-DDSM`. The [U-Net checkpoint](https://huggingface.co/batmanLab/Mammo-FM/tree/main/localization/segmentation) produces `mask.png`, a binary mask aligned with the input.

```bash
python src/codebase/localization/run.py --mode predict \
  --task segmentation --dataset INbreast \
  --image /path/to/mammogram.png --output-dir ../mammo-fm-results/inbreast-mask
```

#### Mass detection

Select 🇵🇹 `INbreast`, 🇺🇸 `CBIS-DDSM` or 🇻🇳 `VinDr`. The [Faster R-CNN/FPN checkpoint](https://huggingface.co/batmanLab/Mammo-FM/tree/main/localization/detection) writes `detections.json` with pixel coordinates in `boxes_xyxy` and a confidence score for each box in `scores`.

```bash
python src/codebase/localization/run.py --mode predict \
  --task detection --dataset VinDr \
  --image /path/to/mammogram.png --output-dir ../mammo-fm-results/vindr-boxes
```

For **YOLO-style coordinates**, convert each output box `[x1, y1, x2, y2]` to normalized center, width and height using the input image dimensions.

```python
from pathlib import Path
import json

detections = json.loads(Path("../mammo-fm-results/vindr-boxes/detections.json").read_text())
W, H = 912, 1520
for (x1, y1, x2, y2), score in zip(detections["boxes_xyxy"], detections["scores"]):
    cx, cy = (x1 + x2) / (2 * W), (y1 + y2) / (2 * H)
    print(0, cx, cy, (x2 - x1) / W, (y2 - y1) / H, score)  # class 0 = mass
```

#### Evaluate annotated images

Create a JSONL manifest with one object per image. Use paths relative to the manifest and apply the same crop, orientation and resize to each image and its annotations. For segmentation, supply one binary mask per mass. The loader can derive tight detection boxes from these masks.

```json
{"dataset":"INbreast","split":"test","image_id":"example","image_path":"images/example.png","mask_paths":["masks/example.png"]}
```

For box-only detection, replace `mask_paths` with `"bboxes": [[120, 320, 230, 480]]`. Use zero-based pixel coordinates with exclusive right and bottom edges. Set `split` to `train`, `val` or `test`. The following commands check the manifest and score its test images. Use `--task detection` for boxes.

```bash
MANIFEST="/path/to/inbreast.jsonl"
python src/codebase/localization/run.py --mode preflight \
  --task segmentation --dataset INbreast --manifest "$MANIFEST"
python src/codebase/localization/run.py --mode evaluate \
  --task segmentation --dataset INbreast --manifest "$MANIFEST" \
  --eval-split test --workers 0 --output-dir ../mammo-fm-results/inbreast-test
```

Read `evaluation.complete.json` for the mean score and `per_image.json` for individual scores.

#### Localization results

**Bold** marks the highest score in each column and <ins>underlining</ins> marks the second highest.

<table width="100%" border="1" frame="box" rules="all" cellpadding="8" cellspacing="0">
  <thead>
    <tr>
      <th scope="col" rowspan="2" align="left">Model</th>
      <th scope="colgroup" colspan="2" align="center">Segmentation · Dice</th>
      <th scope="colgroup" colspan="3" align="center">Detection · IoU</th>
    </tr>
    <tr>
      <th scope="col" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/localization/segmentation/INbreast/mass.pt">🇵🇹 INbreast</a></th>
      <th scope="col" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/localization/segmentation/CBIS-DDSM/mass.pt">🇺🇸 CBIS-DDSM</a></th>
      <th scope="col" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/localization/detection/INbreast/mass.pt">🇵🇹 INbreast</a></th>
      <th scope="col" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/localization/detection/CBIS-DDSM/mass.pt">🇺🇸 CBIS-DDSM</a></th>
      <th scope="col" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/localization/detection/VinDr/mass.pt">🇻🇳 VinDr-Mammo</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">MedSAM (ViT-B)</td>
      <td align="right">64.73%</td>
      <td align="right">47.98%</td>
      <td align="right">51.13%</td>
      <td align="right">37.92%</td>
      <td align="right">45.00%</td>
    </tr>
    <tr>
      <td align="left">LVM-Med (ViT-B)</td>
      <td align="right">67.43%</td>
      <td align="right">48.34%</td>
      <td align="right">60.85%</td>
      <td align="right">41.98%</td>
      <td align="right">46.18%</td>
    </tr>
    <tr>
      <td align="left">LVM-Med (R50)</td>
      <td align="right">71.35%</td>
      <td align="right">42.77%</td>
      <td align="right">51.03%</td>
      <td align="right">42.68%</td>
      <td align="right">38.88%</td>
    </tr>
    <tr>
      <td align="left">Mammo-CLIP (Enb2)</td>
      <td align="right">72.19%</td>
      <td align="right">45.78%</td>
      <td align="right">62.32%</td>
      <td align="right">38.06%</td>
      <td align="right">41.67%</td>
    </tr>
    <tr>
      <td align="left">Mammo-CLIP (Enb5)</td>
      <td align="right">68.46%</td>
      <td align="right">49.71%</td>
      <td align="right">60.32%</td>
      <td align="right">44.03%</td>
      <td align="right">45.57%</td>
    </tr>
    <tr>
      <td align="left">MAMA (ViT-B)</td>
      <td align="right">65.16%</td>
      <td align="right">47.91%</td>
      <td align="right">56.22%</td>
      <td align="right">48.18%</td>
      <td align="right">46.23%</td>
    </tr>
    <tr>
      <td align="left">VersaMammo</td>
      <td align="right"><ins>74.53%</ins></td>
      <td align="right"><ins>51.61%</ins></td>
      <td align="right"><ins>71.20%</ins></td>
      <td align="right"><ins>48.24%</ins></td>
      <td align="right"><strong>54.32%</strong></td>
    </tr>
    <tr>
      <td align="left">Mammo-FM</td>
      <td align="right"><strong>81.60%</strong></td>
      <td align="right"><strong>54.69%</strong></td>
      <td align="right"><strong>72.93%</strong></td>
      <td align="right"><strong>57.06%</strong></td>
      <td align="right"><ins>54.04%</ins></td>
    </tr>
  </tbody>
</table>

**Split limitations.** We used the [VersaMammo image assignments](https://github.com/fuxianghuang1/VersaMammo/blob/22c47132236545e5b94a49b4f8e8d0e38605b3a3/datapre/segdetdata/segdet_split.csv). Training and test sets share 16 patients in 🇵🇹 INbreast and 189 in 🇺🇸 CBIS-DDSM. We excluded 30 🇺🇸 CBIS-DDSM images with cropped or misaligned targets, including seven test images. VinDr-Mammo splits are study-disjoint and provide boxes only.

## Risk Prediction (Prognosis)

The prognostic component is available in [`src/codebase/risk`](src/codebase/risk). It includes Stage 1 knowledge
distillation from five MIRAI risk probabilities, Stage 2 supervised five-year risk training, SAE training, image
activation maps and mammogram overlays, per-exam risk intervention/Shapley analysis, and sentence-level text
attribution. BU and BUMC references are retained where they identify the original cohort or a required source field.

Use the [risk README](src/codebase/risk/README.md) for the complete data contract and runnable commands. The released
[BU risk heads](https://huggingface.co/batmanLab/Mammo-FM/tree/main/risk_checkpoints/BU_S1_KD_S2)
are the newly trained **S1 MIRAI KD → S2 BU outcomes** model and its **S2-only** comparison. The S1→S2 head is the
package and CLI default. Download links and exact release/source hashes are listed in the
[checkpoint documentation](src/codebase/risk/docs/HF_CHECKPOINTS.md).
Downloaded weights, images, reports, feature arrays, patient metadata, SAE checkpoints, and run outputs must remain
outside the source repository.

The heads were trained on 7,425 BU pretraining exams, selected on 2,475 validation exams, and evaluated on the exact
exam complement of 3,794 exams from 3,380 patients. This evaluation is exam-disjoint but **not patient-disjoint**:
every test patient has another pretraining exam. Each head produces five direct, independent sigmoid probabilities.
No fitted calibrator or cross-horizon monotonic correction is applied, so these research scores must not be described
as clinically validated absolute risks. The validation split was also used for checkpoint selection, and 853
validation patients recur in 942 test exams.

Both releases are inference-only risk heads. The package separately downloads and verifies the frozen
`Mammo-FM_BatmanlabTrained_CLIP.tar` encoder, then strictly loads the selected head. The cleaned training runner froze the
encoder and its BatchNorm state while training the risk aggregator and all five horizon heads.

## Radiology Report Generation (Mammo-GRG)

Mammo-GRG generates a draft from **LMLO, LCC, RMLO and RCC** views of one exam. In Stage 3, it revises the draft using per-view predictions for mass, suspicious calcification and asymmetry.

### RRG checkpoints

For inference, use the base model and Stage 2 checkpoint from the same row. All three models share the image encoder and grounding classifiers. The Stage 1 projector is for training.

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
      <th scope="row" align="left"><a href="https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659">Llama 3.1 8B Instruct</a></th>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/stage1/mm_projector.bin">Projector</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/tree/main/Mammo-GRG/stage2/checkpoint-5500">Checkpoint 5500</a></td>
      <td align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/manifest.json">Manifest</a></td>
    </tr>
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
    <tr>
      <th scope="row" align="left">Shared image encoder</th>
      <td colspan="3" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-FM_BatmanlabTrained_CLIP_last.tar">Mammo-FM · Last epoch</a></td>
    </tr>
    <tr>
      <th scope="row" align="left">Stage 3 · Grounding</th>
      <td colspan="3" align="center"><a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/grounding/mass_best.pth">Mass</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/grounding/calcification_best.pth">Suspicious calcification</a> · <a href="https://huggingface.co/batmanLab/Mammo-FM/blob/main/Mammo-GRG/grounding/asymmetry_best.pth">Asymmetry</a></td>
    </tr>
  </tbody>
</table>

- [Llama 3.1 8B guide](src/codebase/Mammo-GRG/README.md) covers the original Python package and CLI workflow, [instruction data preparation](src/codebase/Mammo-GRG/create_instruction_tuning_data), training, inference and a demo.
- [Qwen guide](src/codebase/Mammo-GRG/qwen/README.md) covers training and local report generation from four PNG or DICOM files.
- [Report evaluation](src/codebase/Mammo-GRG/README.md#7-evaluation) uses Qwen3-32B as the local parser and Mammo-GREEN judge. BLEU and ROUGE are also available.

### Qwen report generation

We trained **Qwen3.5-9B** and **Qwen3.8-27B** on the same BU and UPMC source cohorts as the Llama 3.1 8B model in the [Mammo-FM paper](https://arxiv.org/abs/2512.00198). For both Qwen runs, we excluded training exams from patients in the validation set.

Follow the [Qwen environment setup](src/codebase/Mammo-GRG/qwen/README.md#setup), then run this command from `src/codebase/Mammo-GRG/qwen`. Set `EXAM` to the directory containing the four views. Use `--variant 27b` to switch models.

```bash
python report.py --variant 9b \
  --lmlo "$EXAM/LMLO.png" --lcc "$EXAM/LCC.png" \
  --rmlo "$EXAM/RMLO.png" --rcc "$EXAM/RCC.png" \
  --output "$EXAM/report-9b.json"
```

The command downloads the matching base decoder, Stage 2 weights, image encoder and grounding classifiers. The JSON contains the draft, per-view findings and final grounded report in `final_generated_report_zs`. The [Qwen guide](src/codebase/Mammo-GRG/qwen/README.md) covers batch inference and both training stages.

## Citation

**Mammo-FM**

```bibtex
@article{ghosh2025mammo,
  title={Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting},
  author={Ghosh, Shantanu and Joshi, Vedant Parthesh and Syed, Rayan and Kassem, Aya and Varshney, Abhishek and Basak, Payel and Dai, Weicheng and Gichoya, Judy Wawira and Trivedi, Hari M and Banerjee, Imon and others},
  journal={arXiv preprint arXiv:2512.00198},
  year={2025}
}
```

**Mammo-CLIP (MICCAI 2024)**

```bibtex
@InProceedings{10.1007/978-3-031-72390-2_59,
author="Ghosh, Shantanu
and Poynton, Clare B.
and Visweswaran, Shyam
and Batmanghelich, Kayhan",
editor="Linguraru, Marius George
and Dou, Qi
and Feragen, Aasa
and Giannarou, Stamatia
and Glocker, Ben
and Lekadir, Karim
and Schnabel, Julia A.",
title="Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography",
booktitle="Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024",
year="2024",
publisher="Springer Nature Switzerland",
address="Cham",
pages="632--642",
isbn="978-3-031-72390-2"
}
```

## License and copyright

The source code is Licensed under [Apache License 2.0](LICENSE.txt).
Model weights is Licensed
under [Custom Academic License for Model Weights](LICENSE_WEIGHTS.txt).

Copyright © [Batman Lab](https://www.batman-lab.com/), 2026

## Contact

For any queries, contact [Shantanu Ghosh](https://shantanu-ai.github.io/) (email: **shawn24@bu.edu**)

## Contributing

Did you try Mammo-FM on other datasets containing 2D-Mammograms and want to report the results? Feel free to send
a [pull request](https://github.com/batmanlab/Mammo-FM/pulls).

## Acknowledgement

We thank the [VersaMammo authors](https://github.com/fuxianghuang1/VersaMammo) for their
[U-Net segmentation code](https://github.com/fuxianghuang1/VersaMammo/blob/22c47132236545e5b94a49b4f8e8d0e38605b3a3/downstream/Segment/UNetEfficientNetB5.py),
[Faster R-CNN/FPN detection code](https://github.com/fuxianghuang1/VersaMammo/blob/22c47132236545e5b94a49b4f8e8d0e38605b3a3/downstream/Detection/Faster_R_CNN_FPN.py)
and [image splits](https://github.com/fuxianghuang1/VersaMammo/blob/22c47132236545e5b94a49b4f8e8d0e38605b3a3/datapre/segdetdata/segdet_split.csv).
We adapted both architectures to the Mammo-FM EfficientNet-B5 encoder and 1520 × 912 mammograms.

We thank Pan et al. for releasing [BreastMammo and DenseMammo](https://github.com/NUBagciLab/BreastMammo). Please cite the [dataset paper](https://arxiv.org/abs/2608.10271) when using these data.

We thank the [CT-CHAT](https://github.com/ibrahimethemhamamci/CT-CHAT) repository for its contribution to the
report-generation component of Mammo-FM.
