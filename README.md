# Project 4 — Find Hidden Messages Inside Images

A CNN looks for the invisible changes that steganography tools leave behind
in JPEG photos, and says which hiding method was used, if any.

- **Task**: 4-class image classification — clean, or one of 3 hiding methods
- **Model**: EfficientNet-B0 pretrained on ImageNet, 4 outputs
- **Metric**: hidden-vs-clean AUC, scored as `1 - P(clean)`

This is the one project here whose data lives directly on **Kaggle**, so it's
also the easiest to run at full scale: open a Kaggle notebook, attach the
competition dataset, attach a free GPU, and go — no separate download step.

## 1. Quick correctness check (no download, ~20 seconds, CPU)

```bash
pip install torch timm numpy scikit-learn
python demo.py
```

Generates synthetic cover images plus 3 fake "stego" versions, each hiding a
faint class-specific pattern, and trains an **un-pretrained** EfficientNet on
them. It checks the id-split (a cover and its 3 stego versions never land on
different sides), the no-reencode / flips-and-rotations-only loader, the
`1 - P(clean)` scoring, and the per-JPEG-quality AUC breakdown all run
correctly. Real ALASKA2 traces are far subtler than this synthetic signal and
benefit hugely from ImageNet pretraining — don't expect this toy AUC to
predict the real one.

## 2. Full training on the real data (Kaggle notebook, free GPU)

1. Open https://www.kaggle.com/competitions/alaska2-image-steganalysis,
   join the competition (required to access the data), then create a new
   Kaggle Notebook with that dataset attached and a GPU accelerator turned on.
2. See `notebooks/train_on_kaggle_or_colab.ipynb` — clone this repo, point
   `--data_root` at `/kaggle/input/alaska2-image-steganalysis`, run
   `src/train.py`.

```bash
python src/train.py --data_root /kaggle/input/alaska2-image-steganalysis --epochs 10
```

## Build steps (what the code does)

1. **Split by image id** — `dataset.split_by_id()`: a clean photo and its 3
   steganographic versions share one id and must stay on the same side of
   the split, or the model could cheat by recognizing the cover image rather
   than the hidden data.
2. **Load without damage** — `dataset.load_image_no_reencode()`: no
   resizing, no re-saving as JPEG. `dataset.safe_augment()` only does flips
   and 90-degree rotations — anything else can destroy the fine pixel traces
   steganography leaves.
3. **Train 4 classes** — `train.build_model()`: EfficientNet-B0 from
   ImageNet weights, 4-way cross-entropy.
4. **Score** — `train.evaluate()`: hidden-data score = `1 - P(clean)`,
   reported as AUC overall and per JPEG quality (75/90/95).
5. **Look at the mistakes** — once you have a trained model, check whether
   the misses cluster on smooth, low-detail images, which carry the least
   hidden data and are the hardest case.

## Why remove the first layer's stride

`train.build_model(remove_first_stride=True)` (the default) replaces
EfficientNet's first conv's stride-2 with stride-1, so the network keeps the
fine pixel detail where steganographic traces actually live, instead of
immediately throwing half of it away. This is the trick the ALASKA Breakers
II team used in the original competition.

## Results to expect

The competition's own leaderboard metric was a weighted AUC that emphasizes
the low-false-positive region; plain AUC (as used here) is a perfectly fine
substitute for your own evaluation. A plain EfficientNet-B0 with the stride
fix is a solid start — expect it to clearly beat 0.5 within a few epochs on
real data, and to do worse at quality 95 (the highest-fidelity JPEGs hide the
least data per image).

## Deploy as a live demo (free, no credit card)

**Streamlit Community Cloud is the recommended option** — Hugging Face now
requires a paid PRO plan to create a Gradio Space, but Streamlit Community
Cloud is still free and deploys straight from this GitHub repo (no separate
clone/push step).

1. Train and commit `stego_classifier.pt` to this repo, next to `streamlit_app.py`
   (Git LFS if it's over ~50MB: `git lfs install && git lfs track "*.pt"`).
2. Go to https://share.streamlit.io, sign in with GitHub (free, no card).
3. Click **"New app"** → pick this repo and branch → set **Main file path**
   to `04_hidden_data_detection/streamlit_app.py` (or just `streamlit_app.py` if you pushed
   this folder as its own repo, which is what the rest of this README
   assumes) → **Deploy**.
4. A public URL appears in a minute or two — share that link instead of the
   GitHub code.

Without `stego_classifier.pt` committed, the app still runs but tells visitors
plainly that it has no trained weights yet.

### Alternative: Hugging Face Spaces (needs a paid PRO plan now)

`app.py` (the Gradio version) is also included if you'd rather use Hugging
Face and already have — or don't mind paying for — a PRO account ($9/mo),
which is required to create a Gradio or Docker Space as of late 2026 (free
accounts are limited to Static Spaces).

`app.py` is a ready-made Gradio app: upload a JPEG, get a hidden-data score
back. To put it online for free:

1. Train and get `stego_classifier.pt` onto your computer, next to this
   project's files.
2. Create a free account at https://huggingface.co (no credit card needed).
3. Click **New Space** → pick a name → SDK: **Gradio** → Hardware: **CPU basic
   (free)**.
4. Add everything from this project folder — `app.py`, `src/`,
   `requirements.txt`, and your trained `stego_classifier.pt` — to the Space
   (Git LFS for `stego_classifier.pt`: `git lfs install && git lfs track
   "*.pt"`).
5. The Space builds automatically and gives you a public URL to share.

Without `stego_classifier.pt` uploaded, the Space still runs but tells
visitors plainly that it has no trained weights yet.

## Data license

ALASKA2 is CC BY-NC-ND 4.0, released by the ALASKA team (alaska.utt.fr):
research and education use only, with credit, no redistribution of modified
versions.
