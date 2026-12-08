# Gender Classification on UTKFace: Replicating Levi & Hassner (CVPRW 2015)

CSI 4140 final project. The assignment: pick a key paper, **replicate its experiment on a different dataset**, include learning curves and proper evaluation metrics, and write it up as an 8-page IEEE Transactions report plus a 10–15 minute slide deck (due **Dec 9, 2026**).

| | Original paper | This project |
|---|---|---|
| Paper | G. Levi and T. Hassner, *Age and Gender Classification using Convolutional Neural Networks*, CVPR Workshops 2015 | same architecture and training recipe |
| Dataset | Adience (unconstrained Flickr photos, 5-fold CV) | **UTKFace** (23,708 aligned and cropped 200×200 faces) |
| Task | gender (2-way) + age group (8-way) | **binary gender classification** |

Everything lives in one teaching-style notebook, [`gender_prediction.ipynb`](gender_prediction.ipynb). Every major code section is preceded by a markdown cell that explains the concept, with the math in LaTeX.

---

## What the notebook does

1. **Setup and config.** Seeds, device detection (CUDA / ROCm, then MPS, then CPU), and one config cell (`DATA_DIR`, `BATCH_SIZE`, `EPOCHS`, `LR`, `MIN_AGE`, `SMOKE_TEST`, …). Runs locally and on Google Colab.
2. **Data loading and EDA.** Parses `[age]_[gender]_[race]_[datetime].jpg` filenames, skipping and logging malformed ones (3 in the real dataset). Plots the gender, race and age distributions and a grid of sample faces.
3. **Preprocessing.** A stratified (by gender) 70/15/15 train/val/test split with a fixed seed. Resize to 256, random-crop 227 plus horizontal flip for training, center-crop for evaluation. Caffe-style mean subtraction for Model A and ImageNet normalization for Model B.
4. **Model A: the Levi–Hassner CNN**, trained from scratch exactly as in the paper: 3 conv layers (96/256/384 filters, LRN) and 2×512 fc layers with dropout 0.5, N(0, 0.01²) weight init, SGD, batch 50, lr 1e-3 divided by 10 after 10K iterations. About 11.4 M parameters.
5. **Training engine.** A shared train/eval loop with tqdm progress bars, per-epoch train/val loss and accuracy, best-checkpoint-by-val-accuracy, and early stopping (patience 5).
6. **Hyperparameter sweep.** Learning rate {1e-3, 3e-3, 1e-2} × batch size {32, 50, 128}, with short runs (4 epochs on 50% of train). The best config by val accuracy is used for the final Model A.
7. **Model B: ResNet-18 baseline.** ImageNet-pretrained, 224 input, new 2-class head, Adam lr 1e-4.
8. **Learning curves** for both models.
9. **Test evaluation.** Accuracy with a 95% Wilson CI, precision, recall, F1, confusion matrices, ROC/AUC, PR/AP, the paper's 10-crop "over-sampling" for Model A, and a comparison table against the paper's Adience numbers.
10. **Fairness and error analysis.** Accuracy by race and age group (bar charts with CIs), a grid of the most confidently misclassified faces, and a discussion of bias and the limits of binary gender labels.
11. **Summary.** An auto-generated Markdown block of key numbers (`results/summary.md`), ready to paste into the report.

## Repository layout

```
gender_prediction.ipynb   # the whole project
requirements.txt
data/                     # UTKFace goes here (git-ignored); notebook reads data/UTKFace/*.jpg
figures/                  # 300-dpi PNGs sized for an IEEE two-column page (generated)
results/                  # CSV/JSON metrics, sweep table, histories, summary.md (generated)
checkpoints/              # best model weights *.pt (git-ignored, generated)
.env                      # KAGGLE_API_TOKEN=... (git-ignored, create it yourself)
```

---

## Where to run it

**Run the full experiment on Google Colab** (a T4 GPU is free), driven from the browser on your Windows PC. It is the lowest-risk path: about 5 minutes of setup and no drivers. Running locally on the RX 7800 XT is optional. It may train faster once it works, but getting AMD's ROCm PyTorch working on Windows can take a while, so treat it as a later convenience, not the main plan.

| | Colab T4 (recommended) | Local RX 7800 XT (optional) |
|---|---|---|
| Setup | ~5 min, nothing to install | 20 min to several hours (ROCm build, driver and version support) |
| Full-run time (estimate) | ~45–90 min | ~30–60 min (WSL2) / ~45–90 min (native Windows) |
| Risks | session disconnects; `/content` is wiped when the session ends | ROCm may not support the card or your setup |

---

## Recommended: run on Google Colab

### 1. Open the notebook
On colab.research.google.com, go to **File → Open notebook → GitHub**, enter `kaeden-bryer/gender-prediction`, and pick `gender_prediction.ipynb`. If the repo is private, tick **Include private repos** and authorize GitHub. Then **Runtime → Change runtime type → T4 GPU**.

### 2. Add your Kaggle token
Open the **Secrets** panel (key icon in the left sidebar), add a secret named `KAGGLE_API_TOKEN` containing your token, and switch on **Notebook access**. Never paste the token into a cell.

### 3. Keep outputs on Drive and data on the local disk
By default on Colab the notebook writes everything to `/content/Gender_Prediction`, which is **wiped when the session ends**. Before running, edit two lines in the **config cell (1b)**:
```python
PROJECT_DIR = Path("/content/drive/MyDrive/Gender_Prediction") if IN_COLAB else Path.cwd()
DATA_DIR    = Path("/content/data/UTKFace") if IN_COLAB else PROJECT_DIR / "data" / "UTKFace"
```
- `PROJECT_DIR` on Drive means `figures/`, `results/` and `checkpoints/` survive disconnects. The Drive-mount cell (1a) runs before the config cell and asks you to authorize Drive.
- `DATA_DIR` on `/content` keeps the 23k images on Colab's fast local disk. Reading them from Drive would be many times slower.

### 4. Download the dataset (cell 1c)
Uncomment the two lines at the bottom of cell 1c, and point the download at `/content/data`:
```python
!pip -q install -U kaggle six
!kaggle datasets download -d jangedoo/utkface-new -p /content/data --unzip
```
The cell prints `Kaggle token source: Colab Secrets` when the token loads. The download takes under a minute. The data must be re-downloaded in every new Colab session; your results on Drive persist.

### 5. Smoke test, then the full run
1. Set `SMOKE_TEST = True` and choose **Runtime → Run all**. It takes a few minutes and uses 240 images with 1 epoch per stage. Then **delete the files it wrote** to `figures/`, `results/` and `checkpoints/` on Drive. They are not real results.
2. Set `SMOKE_TEST = False`, choose **Runtime → Restart session**, then **Run all**.
3. Keep the tab open: free Colab disconnects after ~90 minutes idle. Watch Model A's first 2–3 epochs. If val accuracy stays near ~52% (the majority class), set `LH_INIT = "kaiming"` and rerun (see Next steps).
4. When it finishes, the figures and results are in `MyDrive/Gender_Prediction/`. Use **File → Save a copy in GitHub** (or download the `.ipynb`) to keep the executed notebook.

---

## Optional: run locally on Windows with the RX 7800 XT

The notebook needs nothing AMD-specific. **ROCm builds of PyTorch expose an AMD GPU through the normal `torch.cuda` API**, so `torch.cuda.is_available()` is `True` and the notebook picks `DEVICE = cuda` automatically. The work is installing a ROCm build of PyTorch. First check that the RX 7800 XT (gfx1101) is on AMD's current support list for the route you choose.

### Native Windows (AMD's ROCm PyTorch wheels)

1. Install the latest **AMD Software: Adrenalin Edition** driver.
2. Install Python 3.12 (64-bit), then create a venv in the repo:
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install PyTorch **from AMD's instructions** ("PyTorch on Windows" in the ROCm docs). Do not install it from plain PyPI, which gives you a CPU-only build on Windows.
4. Install everything else. pip keeps the ROCm torch already installed, because `requirements.txt` only says `torch>=2.2`:
   ```powershell
   pip install -r requirements.txt
   ```
5. Verify the GPU is visible:
   ```powershell
   python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   You want `True` and `AMD Radeon RX 7800 XT`. If `torch.version.hip` is `None`, you have a CPU or NVIDIA build, so reinstall torch from AMD's index.

On native Windows the notebook runs with `NUM_WORKERS = 0`, i.e. JPEG decoding happens in the main process. This is deliberate: Windows *spawns* DataLoader workers, and those can't import classes defined inside a notebook. It is slower than Linux, but correct.

### WSL2 (Ubuntu) + ROCm (faster data loading)

Install WSL2 with Ubuntu, then follow AMD's "ROCm on WSL" guide and its PyTorch-for-ROCm install steps. Inside WSL, Linux *forks* workers, so the notebook automatically uses 4 DataLoader workers. Keep the repo and `data/` on the Linux filesystem (`~/…`), not `/mnt/c/…`, because cross-filesystem reads of 23k small files are slow.

> Avoid `torch-directml`: it would require code changes to device handling and only supports older torch versions.

### Getting the dataset locally

1. Create `.env` in the repo root (it is git-ignored):
   ```
   KAGGLE_API_TOKEN=<your token from kaggle.com → Settings → API → Create New Token>
   ```
2. Download and unzip (≈331 MB). In **PowerShell**:
   ```powershell
   Get-Content .env | ForEach-Object { $k, $v = $_ -split '=', 2; Set-Item "env:$k" $v }
   kaggle datasets download -d jangedoo/utkface-new -p data --unzip
   ```
   In bash/WSL:
   ```bash
   set -a; source .env; set +a; kaggle datasets download -d jangedoo/utkface-new -p data --unzip
   ```
   Alternatively, uncomment the two download lines in notebook section 1c. That cell already loads the token from `.env` without printing it.
3. Check: `data/UTKFace/` should contain **23,708** `.jpg` files, and the notebook should report 23,705 parsed / 3 malformed. The zip also creates `crop_part1/` and `utkface_aligned_cropped/`. These are duplicate copies that the notebook ignores on purpose, and you can delete them.

If `kaggle` fails with `No module named 'six'`, run `pip install six`.

Then run it like on Colab: a smoke test (`SMOKE_TEST = True`, delete its outputs), then the full run with `SMOKE_TEST = False`.

---

## Expected run time

Full run = sweep + Model A + ResNet-18 + evaluation. These are rough estimates; the laptop figure is measured, the GPU figures are extrapolated.

| Hardware | Estimate |
|---|---|
| **Colab T4 (recommended)** | ~45–90 min |
| RX 7800 XT, WSL2 + ROCm (4 workers) | ~30–60 min |
| RX 7800 XT, native Windows (0 workers, CPU-bound JPEG decoding) | ~45–90 min |
| Laptop CPU (Intel i7, measured ~27 img/s Model A, ~6 img/s ResNet-18) | 15+ hours (not practical) |

If you are short on time: lower `EPOCHS` (early stopping usually ends Model A around 15–25 epochs anyway), `SWEEP_EPOCHS`, or shrink `SWEEP_LRS` / `SWEEP_BATCH_SIZES`.

## Outputs

| File | Use in the report |
|---|---|
| `figures/fig_eda_distributions.png`, `fig_sample_faces.png` | Dataset section |
| `figures/fig_augmentation_examples.png` | Pre-processing |
| `figures/fig_hparam_sweep_heatmap.png`, `results/hparam_sweep_model_A.csv` | Training procedure / tuning |
| `figures/fig_learning_curves_both.png` (+ per-model) | Required learning curves |
| `figures/fig_confusion_matrix_*.png`, `fig_roc_*.png`, `fig_pr_*.png` (+ `_comparison` overlays) | Results and evaluation |
| `results/comparison_table.csv`, `results/test_metrics.json` | Results table |
| `figures/fig_fairness_by_race.png`, `fig_fairness_by_age.png`, `fig_misclassified_*.png` | Discussion |
| `results/summary.md`, `results/run_config.json` | Abstract / conclusion numbers, exact settings |

Figures are made at printed size (3.5 in single column, 7.16 in full width) at 300 dpi, so include them at 100% scale in LaTeX/Word.

---

## Status

- [x] Notebook written, with explanations and LaTeX math in every section
- [x] Smoke-tested end to end (on synthetic stand-in images, on CPU)
- [x] UTKFace download and filename parsing verified (23,708 files → 23,705 parsed, 3 malformed)
- [ ] **Full run on real data on a GPU (planned: Colab T4)**: no real results exist yet
- [ ] Report and slides

## Next steps

1. **Open the notebook in Colab** on a T4 runtime, add the `KAGGLE_API_TOKEN` secret, and make the two config-cell edits (outputs on Drive, data on `/content`). See "Recommended: run on Google Colab".
2. **Download the data** (cell 1c), then run the **smoke test** on the real images and delete its outputs.
3. **Full run.** Watch the first 2–3 epochs of Model A. If val accuracy stays near ~52% (the majority class), the paper's tiny weight init is stalling: set `LH_INIT = "kaiming"` and note it as a deviation in the report.
4. **Verify against the paper PDF** (marked "verify" in the notebook):
   - the Adience gender accuracy: 85.9 ± 1.4% single crop, 86.8 ± 1.4% over-sample. Also update `PAPER_RESULTS` in section 9 if needed.
   - momentum 0.9 and weight decay 5e-4, which come from the authors' released Caffe solver rather than the paper text.
5. **Optional ablation** if time allows: rerun with `MIN_AGE = 10` to quantify how much infants drag accuracy down. This is a good one-line finding for the discussion.
6. **Write the report** (IEEE Transactions template, max 8 pages). Map the notebook to the required sections:
   - *Dataset and pre-processing*: §2–3, including the UTKFace vs Adience comparison table in §3b
   - *Model selection and experimental setup*: §4 architecture table plus the **deviations table**, §7 ResNet comparison table
   - *Training procedure*: §5 (loss, optimizer), §6 sweep heatmap, §8 learning curves
   - *Results and evaluation*: §9 metrics, ROC/PR curves, confusion matrices, comparison table
   - *Discussion*: §10 fairness charts and the bias / binary-labels discussion
   - *Abstract and conclusion*: numbers from `results/summary.md`
   - *References*: listed at the end of the notebook
7. **Build the slides** (10–15 min) from the same figures: problem → paper → dataset → models → training curves → results vs paper → fairness → limitations.

## Known limitations (state these in the report)

- The split is image-level, not identity-level (UTKFace has no subject IDs), so the same person may appear in train and test.
- One held-out split with a 95% CI, versus the paper's 5-fold CV mean ± std. These are different quantities.
- UTKFace is aligned and tightly cropped, so it is easier than Adience. Higher accuracy here does not mean the replication "beats" the paper.
- Labels are perceived binary gender, which cannot represent non-binary people and sometimes contains annotation errors.

## References

- G. Levi and T. Hassner, "Age and Gender Classification using Convolutional Neural Networks," *CVPR Workshops*, 2015.
- Z. Zhang, Y. Song, H. Qi, "Age Progression/Regression by Conditional Adversarial Autoencoder," *CVPR*, 2017 (UTKFace).
- K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
- A. Krizhevsky et al., "ImageNet Classification with Deep Convolutional Neural Networks," *NeurIPS*, 2012.
- N. Srivastava et al., "Dropout," *JMLR*, 2014.
- D. Kingma and J. Ba, "Adam," *ICLR*, 2015.
- J. Buolamwini and T. Gebru, "Gender Shades," *FAT\**, 2018.
