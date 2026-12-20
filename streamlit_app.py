"""
Streamlit demo for Streamlit Community Cloud. Upload a JPEG photo; scores
how likely it is to contain hidden (steganographic) data.

Needs `stego_classifier.pt` (from `python src/train.py --data_root ... --out
stego_classifier.pt`) committed to this repo, next to this file. See
README's "Deploy" section.
"""
import os
import sys

import numpy as np
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from dataset import CLASSES  # noqa: E402
from train import build_model  # noqa: E402

MODEL_PATH = "stego_classifier.pt"

st.set_page_config(page_title="Find Hidden Messages Inside Images")
st.title("Find Hidden Messages Inside Images")
st.write(
    "An EfficientNet-B0 trained on ALASKA2 to detect JMiPOD/J-UNIWARD/UERD "
    "steganography. Upload an **original, un-re-encoded** JPEG — any resize "
    "or re-save in between will wipe out the subtle traces this model looks for."
)


@st.cache_resource
def load_model():
    model = build_model(pretrained=False, remove_first_stride=True)
    loaded = False
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=False))
        loaded = True
    model.eval()
    return model, loaded


model, model_loaded = load_model()
if not model_loaded:
    st.warning(
        "No trained stego_classifier.pt found in this repo yet — train with "
        "src/train.py and commit stego_classifier.pt next to this file."
    )

image_file = st.file_uploader("JPEG photo", type=["jpg", "jpeg"])

if image_file is not None and st.button("Scan for hidden data"):
    with st.spinner("Scanning..."):
        image = Image.open(image_file).convert("RGB")
        arr = np.asarray(image).astype(np.float32) / 255.0
        x = torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0)
        with torch.no_grad():
            probs = model(x).softmax(-1)[0].numpy()
        clean_prob = float(probs[CLASSES.index("Cover")])
        hidden_score = 1.0 - clean_prob

    st.metric("Hidden-data score (1 - P(clean))", f"{hidden_score:.3f}")
    st.subheader("Per-class probabilities")
    for i, cls in enumerate(CLASSES):
        st.write(f"**{cls}**: {probs[i]:.3f}")
