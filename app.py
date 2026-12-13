import os
import json
import re
from pathlib import Path
from io import BytesIO
from uuid import uuid4
from typing import List, Dict, Any, Union

import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor, BlipForConditionalGeneration, BlipProcessor

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CATEGORIES = ["tops", "bottoms", "dress", "outerwear", "shoes", "bag", "accessories"]

CATEGORY_DESCRIPTIONS = {
    "tops": [
        "a shirt, blouse, t-shirt, sweater, hoodie or crop top worn on the upper body",
        "a photograph of a women's top or upper body clothing",
        "a fashion product photo of a top garment"
    ],
    "bottoms": [
        "trousers, jeans, pants, leggings, shorts or a skirt worn on the lower body",
        "a photograph of women's lower body clothing",
        "a fashion product photo of pants or a skirt"
    ],
    "dress": [
        "a one-piece dress, maxi dress, mini dress or gown",
        "a photograph of a women's dress",
        "a fashion product photo of a dress"
    ],
    "outerwear": [
        "a jacket, coat, blazer, cardigan or vest worn over clothing",
        "a photograph of outerwear",
        "a fashion product photo of a coat or jacket"
    ],
    "shoes": [
        "footwear such as shoes, sneakers, boots, heels, flats or sandals",
        "a photograph of a pair of shoes",
        "a fashion product photo of footwear"
    ],
    "bag": [
        "a handbag, purse, backpack, tote bag or shoulder bag",
        "a photograph of a fashion bag",
        "a fashion product photo of a handbag"
    ],
    "accessories": [
        "fashion accessories such as jewelry, a belt, scarf, hat or sunglasses",
        "a photograph of fashion jewelry or accessories",
        "a fashion product photo of an accessory"
    ]
}
CATEGORY_PROMPTS = [
    prompt for category in CATEGORIES
    for prompt in CATEGORY_DESCRIPTIONS[category]
]

_clip_model = None
_clip_processor = None
_blip_model = None
_blip_processor = None


def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model.eval()
    return _clip_model, _clip_processor


def get_blip():
    global _blip_model, _blip_processor
    if _blip_model is None or _blip_processor is None:
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(DEVICE)
        _blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _blip_model.eval()
    return _blip_model, _blip_processor


def _normalise_features(features):
    if not torch.is_tensor(features):
        if getattr(features, "pooler_output", None) is not None:
            features = features.pooler_output
        elif getattr(features, "image_embeds", None) is not None:
            features = features.image_embeds
        elif getattr(features, "text_embeds", None) is not None:
            features = features.text_embeds
        elif getattr(features, "last_hidden_state", None) is not None:
            features = features.last_hidden_state[:, 0, :]
        else:
            raise TypeError("The CLIP model did not return a usable feature tensor.")
    return torch.nn.functional.normalize(features, p=2, dim=-1)


def embed_image(pil_img: Image.Image) -> np.ndarray:
    model, processor = get_clip()
    inputs = processor(images=pil_img.convert("RGB"), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.vision_model(pixel_values=inputs["pixel_values"])
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[:, 0, :]
        features = _normalise_features(model.visual_projection(pooled))
    return features.cpu().numpy().astype("float32")


def embed_text(texts: Union[str, List[str]]) -> np.ndarray:
    model, processor = get_clip()
    if isinstance(texts, str):
        texts = [texts]
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        output = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask")
        )
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[
                torch.arange(output.last_hidden_state.shape[0], device=DEVICE),
                inputs["attention_mask"].sum(dim=-1) - 1
            ]
        features = _normalise_features(model.text_projection(pooled))
    return features.cpu().numpy().astype("float32")


def classify_category(pil_img: Image.Image) -> str:
    image_vector = embed_image(pil_img)
    text_vectors = embed_text(CATEGORY_PROMPTS)
    similarities = (image_vector @ text_vectors.T).reshape(-1)
    scores = {}
    offset = 0
    for category in CATEGORIES:
        scores[category] = float(similarities[offset:offset + 3].mean())
        offset += 3
    return max(scores, key=scores.get)


def dominant_colors(pil_img: Image.Image, k: int = 3):
    img = pil_img.convert("RGB").resize((128, 128))
    pixels = np.asarray(img).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(42)
    centers = pixels[rng.choice(len(pixels), min(k, len(pixels)), replace=False)]
    for _ in range(8):
        distances = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        for i in range(len(centers)):
            points = pixels[labels == i]
            if len(points):
                centers[i] = points.mean(axis=0)
    counts = np.bincount(labels, minlength=len(centers))
    result = []
    for i in np.argsort(-counts):
        r, g, b = centers[i].clip(0, 255).astype(int)
        result.append(f"#{r:02x}{g:02x}{b:02x}")
    return result


def hex_to_color_name(hex_color: str) -> str:
    try:
        value = hex_color.lstrip("#")
        r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return "Unknown"
    high, low = max(r, g, b), min(r, g, b)
    if high < 45: return "Black"
    if low > 220: return "White"
    if high - low < 22:
        if high < 115: return "Charcoal"
        if high < 190: return "Grey"
        return "Off-white"
    if r > 175 and g > 125 and b < 115 and r - b > 55:
        return "Beige" if r - g < 55 else "Camel"
    if r > 150 and g < 100 and b < 110: return "Red"
    if r > 145 and b > 125 and g < 135: return "Pink"
    if r > 130 and g > 90 and b < 85 and r > g: return "Brown"
    if g > r * 1.12 and g > b * 1.08: return "Green"
    if b > r * 1.12 and b > g * 1.04: return "Blue"
    if r > 140 and g > 105 and b < 100: return "Orange"
    if r > 140 and b > 110 and g < 125: return "Purple"
    if r > 125 and g > 105 and b > 75 and abs(r - g) < 55: return "Khaki"
    return "Mixed"


def get_item_color_names(item: Dict[str, Any]) -> List[str]:
    saved = item.get("color_names")
    return saved if saved else [hex_to_color_name(c) for c in item.get("colors", [])]


def image_to_caption(pil_img: Image.Image) -> str:
    model, processor = get_blip()
    inputs = processor(images=pil_img.convert("RGB"), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(output[0], skip_special_tokens=True)


def normalize_category(value: str) -> str:
    value = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    aliases = {
        "top": "tops", "shirt": "tops", "shirts": "tops", "blouse": "tops",
        "t shirt": "tops", "tee": "tops", "sweater": "tops", "hoodie": "tops",
        "bottom": "bottoms", "pant": "bottoms", "pants": "bottoms",
        "trouser": "bottoms", "trousers": "bottoms", "jeans": "bottoms",
        "shorts": "bottoms", "skirt": "bottoms",
        "jacket": "outerwear", "coat": "outerwear", "blazer": "outerwear",
        "cardigan": "outerwear", "shoe": "shoes", "footwear": "shoes",
        "sneaker": "shoes", "sneakers": "shoes", "heels": "shoes",
        "sandals": "shoes", "handbag": "bag", "purse": "bag", "backpack": "bag",
        "accessory": "accessories", "jewelry": "accessories"
    }
    return aliases.get(value, value)


def _occasion_item_score(item: Dict[str, Any], occasion: str, preferred_colors: str = "") -> float:
    text = " ".join([
        str(item.get("filename", "")), str(item.get("caption", "")),
        str(item.get("category", ""))
    ]).lower()
    occ = (occasion or "everyday").lower()
    score = 0.0
    formal = ("interview", "office", "work", "meeting", "business", "formal", "presentation")
    casual = ("university", "college", "campus", "class", "lecture", "school", "everyday")
    party = ("party", "date", "dinner", "wedding", "celebration", "event")
    sport = ("gym", "workout", "sport", "running", "hiking")
    if any(term in occ for term in formal):
        if any(w in text for w in ("blazer", "shirt", "trouser", "formal", "suit", "loafer", "heel", "coat")): score += 5
        if any(w in text for w in ("sneaker", "hoodie", "jogger", "shorts", "flip flop")): score -= 3
    elif any(term in occ for term in casual):
        if any(w in text for w in ("jeans", "sneaker", "t-shirt", "tee", "hoodie", "backpack", "flat", "casual")): score += 5
        if any(w in text for w in ("suit", "tuxedo", "stiletto", "formal gown")): score -= 3
    elif any(term in occ for term in party):
        if any(w in text for w in ("dress", "heel", "jacket", "skirt", "elegant", "party")): score += 4
    elif any(term in occ for term in sport):
        if any(w in text for w in ("athletic", "running", "sneaker", "legging", "shorts")): score += 5
    wanted = [x.strip().lower() for x in (preferred_colors or "").replace("/", ",").split(",") if x.strip()]
    item_colors = [x.lower() for x in get_item_color_names(item)]
    for color in wanted:
        if any(color in detected or detected in color for detected in item_colors):
            score += 2
    return score


def make_three_outfits(items: List[Dict[str, Any]], occasion: str, preferred_colors: str = ""):
    tops, bottoms, third_items = [], [], []
    for item in items:
        category = normalize_category(item.get("category"))
        if category == "tops": tops.append(item)
        elif category == "bottoms": bottoms.append(item)
        elif category in ("shoes", "outerwear", "bag", "accessories"): third_items.append(item)
    if not tops or not bottoms or not third_items:
        missing = []
        if not tops: missing.append("tops")
        if not bottoms: missing.append("bottoms")
        if not third_items: missing.append("shoes, outerwear, bags or accessories")
        return [], "I couldn't find all required clothing categories. Missing: " + ", ".join(missing) + ". Please correct the category labels in My wardrobe."
    candidates = []
    for top in tops:
        for bottom in bottoms:
            for third in third_items:
                ids = (top.get("id"), bottom.get("id"), third.get("id"))
                if None in ids or len(set(ids)) != 3: continue
                trio = (top, bottom, third)
                score = sum(_occasion_item_score(x, occasion, preferred_colors) for x in trio)
                candidates.append({"items": trio, "ids": frozenset(ids), "score": score})
    if not candidates:
        return [], "I couldn't form outfits. Please check your saved wardrobe items."
    selected, used_ids, used_combinations = [], set(), set()
    for _ in range(3):
        remaining = [c for c in candidates if c["ids"] not in used_combinations]
        if not remaining: break
        best = max(remaining, key=lambda c: (c["score"] - 4 * len(c["ids"] & used_ids), -len(c["ids"] & used_ids)))
        selected.append(best["items"])
        used_ids.update(best["ids"])
        used_combinations.add(best["ids"])
    cards, lines = [], ["## Your outfit recommendations", f"Occasion: **{occasion or 'Everyday'}**", ""]
    for number, trio in enumerate(selected, start=1):
        lines.append(f"### Outfit {number}")
        for role, item in zip(("Top", "Bottom", "Shoes / third piece"), trio):
            colors = ", ".join(get_item_color_names(item))
            category = normalize_category(item.get("category"))
            lines.append(f"- **{role}:** {item.get('filename', 'Wardrobe item')} ({category}; colors: {colors})")
            cards.append((item["path"], f"OUTFIT {number} · {role}\n{item.get('filename', '')}\n{item.get('caption', '')}\nCategory: {category}\nColors: {colors}"))
        lines.append("")
    if len(selected) < 3:
        lines.append(f"*Your closet currently supports {len(selected)} distinct combination(s). Add more items for more variety.*")
    else:
        lines.append("Recommendations use your saved clothing, occasion and preferred colors.")
    return cards, "\n".join(lines)


SUPABASE_BUCKET = "wardrobe-images"


def get_supabase_client():
    """Read Supabase credentials from Streamlit secrets or environment variables."""
    try:
        import streamlit as st
        url = st.secrets.get("SUPABASE_URL", "")
        key = st.secrets.get("SUPABASE_KEY", "") or st.secrets.get("SUPABASE_ANON_KEY", "")
    except Exception:
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_KEY", "") or os.getenv("SUPABASE_ANON_KEY", "")
    if not url or not key:
        raise RuntimeError("Supabase credentials are missing. Add SUPABASE_URL and SUPABASE_KEY to Streamlit Secrets.")
    try:
        from supabase import create_client
    except ImportError as exc:
        raise RuntimeError("The supabase package is missing. Add 'supabase' to requirements.txt and redeploy.") from exc
    return create_client(url, key)


class ClosetDB:
    """Supabase-backed wardrobe metadata and image storage."""

    def __init__(self, user_id: str, root: str = "data"):
        self.user_id = (user_id or "default").strip().replace("/", "_").replace("\\", "_")
        if not self.user_id:
            raise ValueError("Please enter a Wardrobe ID.")
        self.client = get_supabase_client()
        self.items: List[Dict[str, Any]] = []
        self._load()

    def _public_url(self, storage_path: str) -> str:
        result = self.client.storage.from_(SUPABASE_BUCKET).get_public_url(storage_path)
        if isinstance(result, dict):
            return result.get("data", {}).get("publicUrl") or result.get("publicUrl", "")
        return str(result)

    def _load(self):
        response = (
            self.client.table("wardrobe_items")
            .select("*")
            .eq("wardrobe_id", self.user_id)
            .execute()
        )
        self.items = []
        for record in (response.data or []):
            item = dict(record)
            item["category"] = normalize_category(item.get("category", ""))
            item["color_names"] = item.get("color_names") or [
                hex_to_color_name(c) for c in (item.get("colors") or [])
            ]
            item["path"] = (
                self._public_url(item.get("storage_path", ""))
                if item.get("storage_path") else ""
            )
            self.items.append(item)

    def update_category(self, item_id: int, category: str) -> bool:
        category = normalize_category(category)
        if category not in CATEGORIES:
            raise ValueError("Invalid clothing category.")
        response = (
            self.client.table("wardrobe_items")
            .update({"category": category})
            .eq("id", int(item_id))
            .eq("wardrobe_id", self.user_id)
            .execute()
        )
        self._load()
        return bool(response.data)

    def add_item(self, pil_img: Image.Image, original_name: str) -> Dict[str, Any]:
        pil_img = pil_img.convert("RGB")

        # Preserve the original filename for display in the app/database.
        original_filename = Path(original_name or "item.jpg").name

        # Create a Supabase-safe filename: ASCII letters, digits, underscores and hyphens.
        safe_stem = Path(original_filename).stem
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", safe_stem)
        safe_stem = safe_stem.strip("_-")[:80] or "clothing_item"

        # Sanitize the folder component as well.
        safe_user_id = re.sub(r"[^A-Za-z0-9_-]+", "_", self.user_id)
        safe_user_id = safe_user_id.strip("_-") or "default"

        # Unique path prevents filename collisions.
        storage_path = f"{safe_user_id}/{uuid4().hex}_{safe_stem}.jpg"

        # Run the existing AI analysis.
        colors = dominant_colors(pil_img, k=3)
        caption = image_to_caption(pil_img)
        category = normalize_category(classify_category(pil_img))
        vector = embed_image(pil_img)[0].tolist()

        # Convert image to JPEG for consistent storage.
        image_buffer = BytesIO()
        pil_img.save(image_buffer, format="JPEG", quality=90)
        image_bytes = image_buffer.getvalue()

        # Upload image to Supabase Storage.
        self.client.storage.from_(SUPABASE_BUCKET).upload(
            storage_path,
            image_bytes,
            {"content-type": "image/jpeg", "upsert": "true"}
        )

        # Save metadata in Supabase. Keep original filename for user display.
        payload = {
            "wardrobe_id": self.user_id,
            "filename": original_filename,
            "storage_path": storage_path,
            "caption": caption,
            "category": category,
            "colors": colors,
            "color_names": [hex_to_color_name(c) for c in colors],
            "vec": vector,
        }

        response = (
            self.client.table("wardrobe_items")
            .insert(payload)
            .execute()
        )
        if not response.data:
            raise RuntimeError(
                "Image uploaded, but Supabase did not return the saved wardrobe record."
            )

        row = dict(response.data[0])
        row["path"] = self._public_url(storage_path)
        row["category"] = normalize_category(row.get("category", category))
        row["color_names"] = row.get("color_names") or payload["color_names"]
        self.items.append(row)
        return row

    def all_items(self) -> List[Dict[str, Any]]:
        return list(self.items)

    def search_text(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        if not self.items or not query.strip():
            return []
        query_vector = embed_text(query)[0]
        scored = []
        for item in self.items:
            vector = item.get("vec")
            if vector is None:
                continue
            score = float(np.dot(query_vector, np.asarray(vector, dtype="float32")))
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def cluster_items(self, k: int = 3) -> Dict[str, Any]:
        if KMeans is None or len(self.items) < k:
            return {"clusters": [], "note": "Not enough items or sklearn is missing."}
        usable = [item for item in self.items if item.get("vec")]
        if len(usable) < k:
            return {"clusters": [], "note": "Not enough embedded items for clustering."}
        matrix = np.asarray([item["vec"] for item in usable], dtype="float32")
        model = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = model.fit_predict(matrix)
        clusters = []
        for cluster_id in range(k):
            members = [usable[i] for i, label in enumerate(labels) if label == cluster_id]
            clusters.append({
                "cluster": cluster_id,
                "count": len(members),
                "items": [
                    {
                        "filename": x["filename"],
                        "category": x["category"],
                        "colors": x.get("colors", [])
                    }
                    for x in members
                ]
            })
        return {"clusters": clusters, "note": ""}


def ensure_db(user_id: str) -> ClosetDB:
    return ClosetDB(user_id=user_id, root="data")


def set_item_category(user_id: str, item_id: int, category: str) -> bool:
    return ensure_db(user_id).update_category(item_id, category)


def ui_upload(user_id: str, upload_files):
    if not user_id:
        return "Please enter a user name/ID first.", []
    if not upload_files:
        return "No images uploaded.", []

    db = ensure_db(user_id)
    cards, errors = [], []

    for file in upload_files:
        try:
            # Streamlit UploadedFile is file-like; use it directly.
            if hasattr(file, "getvalue"):
                image_bytes = file.getvalue()
                with Image.open(BytesIO(image_bytes)) as image_file:
                    pil_img = image_file.convert("RGB")
                original_name = getattr(file, "name", "item.jpg")
            else:
                file_path = getattr(file, "name", file)
                with Image.open(file_path) as image_file:
                    pil_img = image_file.convert("RGB")
                original_name = os.path.basename(str(file_path))

            row = db.add_item(pil_img, original_name)
            names = ", ".join(get_item_color_names(row))
            caption_text = (
                f"{row['filename']}\n"
                f"Description: {row['caption']}\n"
                f"Category: {row['category']}\n"
                f"Detected colors: {names}\n"
                f"Color codes: {', '.join(row['colors'])}"
            )
            cards.append((row["path"], caption_text))
        except Exception as exc:
            errors.append(f"{getattr(file, 'name', str(file))}: {exc}")

    message = f"Added {len(cards)} item(s) to closet '{user_id}'."
    if errors:
        message += "\n\nSome files could not be processed:\n" + "\n".join(errors[:5])
    return message, cards


def ui_browse(user_id: str, filter_cat: str, text_query: str):
    if not user_id:
        return []
    db = ensure_db(user_id)
    items = db.search_text(text_query, top_k=24) if text_query else db.all_items()

    if filter_cat and filter_cat.lower() != "all":
        wanted = normalize_category(filter_cat)
        items = [
            item for item in items
            if normalize_category(item.get("category")) == wanted
        ]

    cards = []
    for item in items:
        names = ", ".join(get_item_color_names(item))
        caption_text = (
            f"{item.get('filename', '')}\n"
            f"Description: {item.get('caption', '')}\n"
            f"Category: {normalize_category(item.get('category'))}\n"
            f"Detected colors: {names}\n"
            f"Color codes: {', '.join(item.get('colors', []))}"
        )
        if item.get("path"):
            cards.append((item["path"], caption_text))
    return cards


def ui_stylist(
    user_id: str,
    event_desc: str,
    weather: str,
    style_level: str,
    pref_colors: str,
    retrieval_query: str
):
    if not user_id:
        return "Please enter a user name/ID first.", []
    closet = ensure_db(user_id).all_items()
    if not closet:
        return "Your closet is empty. Upload items first.", []

    occasion = " · ".join(
        x for x in [
            event_desc or "Everyday",
            weather or "Any weather",
            style_level or "Any style"
        ] if x
    )
    cards, answer = make_three_outfits(
        closet,
        occasion=occasion,
        preferred_colors=pref_colors or ""
    )
    return answer, cards


def ui_insights(user_id: str, k: int):
    if not user_id:
        return "Please enter a user name/ID first."

    result = ensure_db(user_id).cluster_items(k=int(k))
    if result.get("note"):
        return result["note"]

    lines = ["### Wardrobe Clusters"]
    for cluster in result["clusters"]:
        lines.append(f"Cluster {cluster['cluster']} — {cluster['count']} items")
        for item in cluster["items"][:10]:
            lines.append(
                f"- {item['filename']} | {item['category']} | {', '.join(item['colors'])}"
            )
        lines.append("")
    return "\n".join(lines)


def check_pin(pin_input: str) -> bool:
    required = os.getenv("PIN_CODE", "").strip()
    if not required:
        return True
    return (pin_input or "").strip() == required
