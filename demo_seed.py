from pathlib import Path
from PIL import Image
import importlib.util

spec = importlib.util.spec_from_file_location("app", str(Path(__file__).parent / "app.py"))
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

def main():
    user = "demo"
    sample_dir = Path(__file__).parent / "sample_items"
    images = sorted(sample_dir.glob("*.png"))
    db = app.ClosetDB(user_id=user, root="data")
    added = 0
    for p in images:
        try:
            pil = Image.open(p).convert("RGB")
            db.add_item(pil, p.name)
            added += 1
        except Exception as e:
            print("skip", p, e)
    print(f"Seeded {added} items into data/{user}")

if __name__ == "__main__":
    main()
