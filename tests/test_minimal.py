from pathlib import Path
from PIL import Image
import numpy as np
from app import ClosetDB

def test_closetdb_paths(tmp_path: Path):
    db = ClosetDB(user_id="pytest_user", root=str(tmp_path))
    img = Image.fromarray(np.zeros((10,10,3), dtype=np.uint8), 'RGB')
    row = db.add_item(img, "black_square.png")
    assert Path(row["path"]).exists()
    assert (tmp_path / "pytest_user" / "closet.json").exists()
