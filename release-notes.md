# Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting

Initial GitHub release of the Mammo-FM research codebase, aligned with Python package version **0.4.1**.

## Included workflows

- Unified DICOM preprocessing to 1520-high × 912-wide PNG images.
- Image feature extraction before and after pooling.
- Diagnostic evaluation with zero-shot, linear-probe, and full-finetuning models.
- Custom zero-shot prompts with image/text embeddings and cosine-similarity scores.
- Five-year risk prediction from a four-view mammographic examination.
- Mammo-GRG report generation with classifier-grounded refinement.
- Python and command-line interfaces, plus pretraining and downstream training entrypoints.

Diagnosis and image embeddings accept a single image. Prognosis and report generation require four explicitly labeled views from the same examination: LMLO, LCC, RMLO, and RCC.

## Installation

```bash
pip install "mammofm[report,dicom]==0.4.1"
```

Python 3.10 or newer is required for the package. See the [Python package and CLI guide](https://github.com/batmanlab/Mammo-FM/blob/v0.4.1/docs/python-package.md) for dependencies, model access, device selection, caching, and offline use.

## Code, checkpoints, and data

- [Source documentation](https://github.com/batmanlab/Mammo-FM/blob/v0.4.1/README.md)
- [Python package on PyPI](https://pypi.org/project/mammofm/0.4.1/)
- [Model checkpoints](https://huggingface.co/batmanLab/Mammo-FM)
- [Evaluation CSVs](https://huggingface.co/batmanLab/Mammo-FM/tree/main/OOD_CSV)
- [Preprocessed dataset downloads](https://github.com/batmanlab/Mammo-FM/blob/v0.4.1/README.md#data-download)

Model weights and datasets are distributed separately; they are not bundled in the source release.

## Citation

When using this work, **cite both Mammo-FM and Mammo-CLIP**:

- [Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting](https://arxiv.org/abs/2512.00198)
- [Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography — MICCAI 2024](https://arxiv.org/abs/2405.12255)

[BibTeX entries for both papers](https://huggingface.co/batmanLab/Mammo-FM#citation) are provided in the model card. Follow the original datasets' citation requirements as well.

## Research use and licensing

This is research software, not a clinical device. Risk probabilities are uncalibrated, and generated reports require independent review. Code, third-party components, model weights, and datasets have their respective licenses; consult [LICENSE.txt](https://github.com/batmanlab/Mammo-FM/blob/v0.4.1/LICENSE.txt), [LICENSE_WEIGHTS.txt](https://github.com/batmanlab/Mammo-FM/blob/v0.4.1/LICENSE_WEIGHTS.txt), and the linked sources before use.