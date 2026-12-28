import numpy as np
from PIL import Image
from scipy.fft import dctn

POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def features(image):
    gray = image.convert("L").resize((32, 32), resample=getattr(Image, "Resampling", Image).LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    spectrum = dctn(pixels, norm="ortho")[:8, :8].ravel()
    mask = np.packbits(spectrum > np.median(spectrum[1:]))
    vector = pixels.ravel() - pixels.mean()
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm
    return mask, vector
