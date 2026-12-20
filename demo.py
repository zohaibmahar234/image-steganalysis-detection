"""
Smoke test with synthetic cover images and 3 fake 'stego' versions, each
hiding a faint class-specific pattern. Trains an un-pretrained EfficientNet
for a few epochs to check the id-split (no leakage), the safe-augmentation-only
loader, the 1-minus-P(clean) scoring, and the per-quality AUC breakdown all
run correctly. The real ALASKA2 data is much subtler and benefits hugely
from ImageNet pretraining, so expect far better numbers there.
"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "src/train.py", "--synthetic", "--epochs", "4"], check=True)
