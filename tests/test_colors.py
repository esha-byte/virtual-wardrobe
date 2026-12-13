from PIL import Image
import numpy as np
from app import dominant_colors

def test_dominant_colors_basic():
    img = Image.fromarray(np.full((64,64,3), [200,50,50], dtype=np.uint8), 'RGB')
    colors = dominant_colors(img, k=3)
    assert len(colors) == 3
    assert all(isinstance(c, str) and c.startswith('#') for c in colors)
