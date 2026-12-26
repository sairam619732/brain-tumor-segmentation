# Data credits and licences

This repository includes de-identified MRI scans, expert labels and pictures from two public datasets.

| Files named | Dataset | Licence |
|---|---|---|
| `BraTS-GLI-...` | [BraTS 2024, adult glioma after treatment](https://www.synapse.org/brats2024) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): share with credit, **non-commercial use only** |
| `BraTS-SSA-...` | [BraTS-Africa, The Cancer Imaging Archive](https://doi.org/10.7937/v8h6-8x67) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share with credit |

Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: syn53708249.

## Where the data is

- `test_scans/`: MRI scans and expert labels of two patients, copied from the datasets.
- `website/data/`: scans of four patients, converted for the web page, with this project's predictions added.
- `outputs/graphs/examples_swin.png`: pictures made from the same four patients.
- `outputs/predictions/`: masks and uncertainty maps made by this project's model.

The model was trained on BraTS 2024 data. Please use it for non-commercial purposes only.

## Papers to cite

- BraTS 2024 adult glioma after treatment: [arXiv:2405.18368](https://arxiv.org/abs/2405.18368)
- BraTS-Africa: Adewole M, and others. [arXiv:2305.19369](https://arxiv.org/abs/2305.19369)
- Karargyris A, and others. Federated benchmarking of medical artificial intelligence with MedPerf. Nature Machine Intelligence 5, 799-810 (2023). [doi:10.1038/s42256-023-00652-2](https://doi.org/10.1038/s42256-023-00652-2)
