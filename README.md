# Trustworthy Lightweight Brain Tumor Segmentation

A small 3D U-Net with **Swin Transformer blocks** and **attention gates** that marks brain tumors in MRI scans. It also shows where it is unsure (Monte Carlo dropout) and corrects its confidence (temperature scaling).

Trained on BraTS 2024 and tested on new patients and on hospitals it never saw (BraTS-Africa).

![Scan, expert label, prediction and uncertainty for four patients](outputs/graphs/examples_swin.png)

## Results

Average Dice score (1 = perfect overlap with the expert):

| Test group | Region | Plain 3D U-Net | Swin model | p-value |
|---|---|---|---|---|
| New patients (90) | Whole tumor | 0.878 | 0.878 | not significant |
| | Tumor core | 0.702 | 0.738 | not significant |
| | Enhancing tumor | 0.723 | 0.741 | not significant |
| | Resection cavity | 0.693 | 0.659 | not significant |
| Unseen hospitals (95) | Whole tumor | 0.850 | 0.779 | 0.013 |
| | Tumor core | 0.737 | 0.693 | 0.048 |
| | Enhancing tumor | 0.795 | 0.749 | 0.004 |

- On new patients the two models are about equal. In unseen hospitals the Swin model scored lower. The Swin blocks and attention gates did **not** improve accuracy.
- The Swin model has 7.10 million parameters and takes about 68 ms per 128³ block on a T4 GPU.
- Its uncertainty points to mistakes well: whole-tumor AUROC is 0.978 on new patients and 0.900 in unseen hospitals.
- Temperature scaling halved the whole-tumor calibration error on new patients (0.013 to 0.006), but helped little in unseen hospitals (0.071 to 0.067).

**Limits:** each model was trained once, and the Swin blocks and attention gates were added together, so their separate effects are unknown.

## What is in this repository

| Path | What it is |
|---|---|
| `brain_tumor_segmentation_kaggle.ipynb` | Main notebook: data, model, training, testing, graphs and tables |
| `export_swin_for_website_kaggle.ipynb` | Converts the trained Swin model for the website |
| `export_for_website_kaggle.ipynb` | The same step for the earlier transformer version |
| `make_3d_data_kaggle.ipynb` | Makes the 3D shapes shown on the website |
| `website/` | The website. The model runs inside the browser |
| `outputs/` | Final graphs and tables. Start with `outputs/READ ME FIRST.txt` |
| `outputs/predictions/` | The model's 3D tumor masks and uncertainty maps for four patients |
| `test_scans/` | Two patients for trying the website's upload |

The notebooks are saved without their run results. Those are in `outputs/`.

**Trained model:** the original PyTorch checkpoint, `ckpt_swin.pt` (114 MB), is on the [Releases page](https://github.com/sairam619732/brain-tumor-segmentation/releases/tag/v1.0), because GitHub does not allow normal files above 100 MB. The website's smaller copy is in `website/data/model_swin.js`.

**Not included:** the full BraTS datasets. Get them from their official source.

## Try the website

1. Run `git clone https://github.com/sairam619732/brain-tumor-segmentation.git`, or choose **Code > Download ZIP** and extract it.
2. Open the `website` folder and open `index.html` in an up-to-date Chrome or Edge. Nothing needs installing, but the page needs internet for its 3D library.
3. Choose **Check a scan** and add all the files of one patient from `test_scans/`. The `seg` file is optional and is used to compare with the expert.

A prediction takes one to two minutes on a PC with an NVIDIA graphics card, and longer on a basic laptop. The scans stay on your computer. Files must be `.nii` or `.nii.gz`, aligned with each other, with the skull removed.

## Run the training

Training runs on Kaggle with a free GPU. Upload the main notebook to Kaggle and follow the steps in its first cell. The Swin run took about 3.2 hours.

## Data

The data comes from the BraTS 2024 adult glioma (post-treatment) and BraTS-Africa datasets. It includes de-identified scans from both, shared under their licences. BraTS 2024 data is for **non-commercial use only**. See [DATA_CREDITS.md](DATA_CREDITS.md) for the credits and papers to cite.

This is a student project. It is not for medical use.
