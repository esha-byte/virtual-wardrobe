import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union
import numpy as np
from PIL import Image
import gradio as gr

import torch
from transformers import CLIPProcessor, CLIPModel, BlipForConditionalGeneration, BlipProcessor
from transformers import pipeline
from huggingface_hub import InferenceClient

# Optional vector backends
try:
    import faiss  # faiss-cpu
except Exception:
    faiss = None

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import VectorParams, Distance, PointStruct
except Exception:
    QdrantClient = None

try:
    from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
except Exception:
    connections = None
    Collection = None

# Clustering (optional insights tab)
try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_clip_model = None
_clip_processor = None
_blip_model = None
_blip_processor = None
_flan_pipe = None

CATEGORIES = ["tops", "bottoms", "dress", "outerwear", "shoes", "bag", "accessories"]
CATEGORY_PROMPTS = [f"a photo of {c}" for c in CATEGORIES]

def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor

def get_blip():
    global _blip_model, _blip_processor
    if _blip_model is None or _blip_processor is None:
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(DEVICE)
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    return _blip_model, _blip_processor

def get_flan():
    global _flan_pipe
    if _flan_pipe is None:
        _flan_pipe = pipeline("text2text-generation", model="google/flan-t5-large", device=0 if DEVICE == "cuda" else -1)
    return _flan_pipe

def dominant_colors(pil_img: Image.Image, k: int = 3):
    img = pil_img.convert("RGB").resize((128, 128))
    arr = np.array(img).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(42)
    centers = arr[rng.choice(arr.shape[0], k, replace=False)]
    for _ in range(8):
        dists = ((arr[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = dists.argmin(axis=1)
        for i in range(k):
            pts = arr[labels == i]
            if len(pts) > 0:
                centers[i] = pts.mean(axis=0)
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    hexes = []
    for i in order:
        r, g, b = centers[i].clip(0, 255).astype(int)
        hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    return hexes


def hex_to_color_name(hex_color: str) -> str:
    """Convert a detected HEX color into a simple human-readable color label."""
    try:
        value = hex_color.lstrip("#")
        r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return "Unknown"

    # Handle near-neutral colors first.
    high, low = max(r, g, b), min(r, g, b)
    if high < 45:
        return "Black"
    if low > 220:
        return "White"
    if high - low < 22:
        if high < 115:
            return "Charcoal"
        if high < 190:
            return "Grey"
        return "Off-white"

    # Map saturated colors to readable basic fashion color names.
    if r > 175 and g > 125 and b < 115 and r - b > 55:
        return "Beige" if r - g < 55 else "Camel"
    if r > 150 and g < 100 and b < 110:
        return "Red"
    if r > 145 and b > 125 and g < 135:
        return "Pink"
    if r > 130 and g > 90 and b < 85 and r > g:
        return "Brown"
    if g > r * 1.12 and g > b * 1.08:
        return "Green"
    if b > r * 1.12 and b > g * 1.04:
        return "Blue"
    if r > 140 and g > 105 and b < 100:
        return "Orange"
    if r > 125 and g > 105 and b > 75 and abs(r-g) < 55:
        return "Khaki"
    if r > 140 and b > 110 and g < 125:
        return "Purple"
    return "Mixed"


def get_item_color_names(item: Dict[str, Any]) -> List[str]:
    """Support both new records and older wardrobe records containing HEX only."""
    saved = item.get("color_names")
    if saved:
        return saved
    return [hex_to_color_name(c) for c in item.get("colors", [])]


def _occasion_item_score(item: Dict[str, Any], occasion: str, preferred_colors: str = "") -> float:
    """Lightweight occasion-aware ranking using item filename/caption/category."""
    text = " ".join([
        str(item.get("filename", "")),
        str(item.get("caption", "")),
        str(item.get("category", "")),
    ]).lower()
    occ = (occasion or "everyday").lower()
    score = 0.0

    formal_terms = ("interview", "office", "work", "meeting", "business", "formal", "presentation")
    campus_terms = ("university", "college", "campus", "class", "lecture", "school", "everyday")
    party_terms = ("party", "date", "dinner", "wedding", "celebration", "event")
    sport_terms = ("gym", "workout", "sport", "running", "hiking")

    if any(term in occ for term in formal_terms):
        if any(w in text for w in ("blazer", "shirt", "trouser", "formal", "suit", "loafer", "heel", "coat")):
            score += 5
        if any(w in text for w in ("sneaker", "hoodie", "jogger", "shorts", "flip flop")):
            score -= 3
    elif any(term in occ for term in campus_terms):
        if any(w in text for w in ("jeans", "sneaker", "t-shirt", "tee", "hoodie", "backpack", "flat", "casual")):
            score += 5
        if any(w in text for w in ("suit", "tuxedo", "stiletto", "formal gown")):
            score -= 3
    elif any(term in occ for term in party_terms):
        if any(w in text for w in ("dress", "heel", "jacket", "skirt", "elegant", "party")):
            score += 4
    elif any(term in occ for term in sport_terms):
        if any(w in text for w in ("sports", "athletic", "running", "sneaker", "legging", "shorts")):
            score += 5

    wanted = [w.strip().lower() for w in (preferred_colors or "").replace("/", ",").split(",") if w.strip()]
    item_colors = [c.lower() for c in get_item_color_names(item)]
    for color in wanted:
        if any(color in detected or detected in color for detected in item_colors):
            score += 2
    return score


def make_three_outfits(items: List[Dict[str, Any]], occasion: str,
                       preferred_colors: str = ""):
    """Build three unique outfits; rank pieces for the requested occasion."""
    tops = [x for x in items if x.get("category") == "tops"]
    bottoms = [x for x in items if x.get("category") == "bottoms"]
    third_groups = [
        [x for x in items if x.get("category") == "shoes"],
        [x for x in items if x.get("category") == "outerwear"],
        [x for x in items if x.get("category") in ("bag", "accessories")],
    ]
    third_items = next((group for group in third_groups if group), [])

    if not tops or not bottoms or not third_items:
        missing = []
        if not tops: missing.append("tops")
        if not bottoms: missing.append("bottoms")
        if not third_items: missing.append("shoes, outerwear, or accessories")
        return [], ("I need at least one **top**, one **bottom**, and one "
                    "**shoe / outerwear / accessory** item to make a 3-picture outfit. "
                    "Missing: " + ", ".join(missing) + ". Add items or check their category labels.")

    candidates = []
    seen = set()
    for top in tops:
        for bottom in bottoms:
            for third in third_items:
                ids = (top["id"], bottom["id"], third["id"])
                if len(set(ids)) != 3 or ids in seen:
                    continue
                seen.add(ids)
                color_set = set(get_item_color_names(top) + get_item_color_names(bottom) + get_item_color_names(third))
                occasion_score = sum(_occasion_item_score(x, occasion, preferred_colors) for x in (top, bottom, third))
                # Color variety is a small tie-breaker; occasion fit matters more.
                score = occasion_score + 0.35 * len(color_set)
                candidates.append({"items": (top, bottom, third), "ids": frozenset(ids), "score": score})

    if not candidates:
        return [], "I couldn't form complete outfits. Please check that your wardrobe has different items in the required categories."

    # Greedy selection: prioritize occasion relevance, then strongly penalize reuse.
    # A signature set prevents the same exact combination appearing twice.
    selected = []
    used_ids = set()
    used_signatures = set()
    for _ in range(3):
        remaining = [c for c in candidates if c["ids"] not in used_signatures]
        if not remaining:
            break
        best = max(
            remaining,
            key=lambda c: (
                c["score"] - 100 * len(c["ids"] & used_ids),
                -sum(int(i) for i in c["ids"]),
            ),
        )
        selected.append(best["items"])
        used_ids.update(best["ids"])
        used_signatures.add(best["ids"])

    if len(selected) < 3:
        return [], (f"I found only {len(selected)} distinct complete outfit(s) in this wardrobe. "
                    "Add more tops, bottoms, and shoes/accessories to create three different outfits without repeating the same pieces.")

    cards = []
    lines = ["## Your 3 outfit combinations", f"Occasion: **{occasion or 'Everyday'}**", ""]
    for number, trio in enumerate(selected, start=1):
        lines.append(f"### Outfit {number}")
        for role, item in zip(("Top", "Bottom", "Shoes / third piece"), trio):
            names = ", ".join(get_item_color_names(item))
            lines.append(f"- **{role}:** {item['filename']} — {item.get('caption', '')} ({item['category']}; colors: {names})")
            cards.append((item["path"], f"OUTFIT {number} · {role}\n{item['filename']}\n{item.get('caption', '')}\nCategory: {item['category']}\nColors: {names}"))
        lines.append("")
    lines.append("All three combinations use different wardrobe pieces. Occasion and preferred-color matches are used when item descriptions provide enough clues.")
    return cards, "\n".join(lines)

def image_to_caption(pil_img: Image.Image) -> str:
    blip_model, blip_processor = get_blip()
    inputs = blip_processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=30)
    return blip_processor.decode(out[0], skip_special_tokens=True)

def embed_image(pil_img: Image.Image) -> np.ndarray:
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_feat = clip_model.get_image_features(**inputs)
        # Newer Transformers versions may return a model-output object
        # instead of a tensor. Prefer the pooled embedding when available.
        if not torch.is_tensor(img_feat):
            if getattr(img_feat, "pooler_output", None) is not None:
                img_feat = img_feat.pooler_output
            elif getattr(img_feat, "last_hidden_state", None) is not None:
                img_feat = img_feat.last_hidden_state[:, 0, :]
            else:
                raise TypeError("CLIP image encoder did not return a usable feature tensor")
        img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
    return img_feat.detach().cpu().numpy().astype("float32")

def embed_text(texts: Union[str, List[str]]) -> np.ndarray:
    clip_model, clip_processor = get_clip()
    if isinstance(texts, str):
        texts = [texts]
    inputs = clip_processor(text=texts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        txt_feat = clip_model.get_text_features(**inputs)
        # Handle both tensor and ModelOutput return types across Transformers versions.
        if not torch.is_tensor(txt_feat):
            if getattr(txt_feat, "pooler_output", None) is not None:
                txt_feat = txt_feat.pooler_output
            elif getattr(txt_feat, "last_hidden_state", None) is not None:
                txt_feat = txt_feat.last_hidden_state[:, 0, :]
            else:
                raise TypeError("CLIP text encoder did not return a usable feature tensor")
        txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
    return txt_feat.detach().cpu().numpy().astype("float32")

def classify_category(pil_img: Image.Image) -> str:
    img_vec = embed_image(pil_img)
    txt_vecs = embed_text(CATEGORY_PROMPTS)
    sims = (img_vec @ txt_vecs.T).squeeze(0)
    idx = int(np.argmax(sims))
    return CATEGORIES[idx]

class VectorBackendBase:
    def add(self, vectors, ids): ...
    def search(self, query, top_k): ...
    def dim(self): ...

class FaissBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, index_path: Path | None = None):
        self.dim_ = dim
        self.index_path = index_path
        self.index = None
        if faiss is not None and index_path is not None and index_path.exists():
            try:
                self.index = faiss.read_index(str(index_path))
            except Exception:
                self.index = None
    def _ensure(self):
        if faiss is None:
            return None
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dim_)
        return self.index
    def add(self, vectors, ids):
        idx = self._ensure()
        if idx is None:
            return
        idx.add(vectors.astype("float32"))
    def search(self, query, top_k):
        if self.index is None:
            return [], []
        D, I = self.index.search(query.astype("float32"), top_k)
        return D[0].tolist(), I[0].tolist()
    def save(self, path: Path):
        if self.index is not None and faiss is not None:
            faiss.write_index(self.index, str(path))
    def dim(self):
        return self.dim_

class QdrantBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, user_id: str = "default"):
        if QdrantClient is None:
            raise RuntimeError("qdrant-client not installed")
        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        api_key = os.getenv("QDRANT_API_KEY", None)
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = f"virtual_closet_{user_id}"
        if not self.client.collection_exists(self.collection):
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        self.dim_ = dim
    def add(self, vectors, ids):
        payloads = [{"row_id": int(i)} for i in ids]
        points = [PointStruct(id=int(i), vector=vec.tolist(), payload=payloads[j])
                  for j, (i, vec) in enumerate(zip(ids, vectors))]
        self.client.upsert(collection_name=self.collection, points=points)
    def search(self, query, top_k):
        res = self.client.search(collection_name=self.collection, query_vector=query[0].tolist(), limit=top_k)
        return [float(p.score) for p in res], [int(p.id) for p in res]
    def dim(self):
        return self.dim_

class MilvusBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, user_id: str = "default"):
        if connections is None or Collection is None:
            raise RuntimeError("pymilvus not installed")
        host = os.getenv("MILVUS_HOST", "localhost")
        port = os.getenv("MILVUS_PORT", "19530")
        connections.connect(alias="default", host=host, port=port)
        self.collection_name = f"virtual_closet_{user_id}"
        self.dim_ = dim
        if not utility.has_collection(self.collection_name):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
                FieldSchema(name="row_id", dtype=DataType.INT64),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
            ]
            schema = CollectionSchema(fields, description="virtual closet vectors")
            self.col = Collection(self.collection_name, schema)
            self.col.create_index("vector", {"index_type": "IVF_FLAT", "metric_type": "COSINE", "params": {"nlist": 1024}})
        else:
            self.col = Collection(self.collection_name)
    def add(self, vectors, ids):
        self.col.insert([ids, ids, vectors.tolist()])
        self.col.flush()
    def search(self, query, top_k):
        self.col.load()
        res = self.col.search(
            data=query.tolist(),
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {"nprobe": 16}},
            limit=top_k,
            output_fields=["row_id"],
        )
        scores, ids = [], []
        for hits in res:
            if len(hits) > 0:
                scores.append(float(hits[0].distance))
                ids.append(int(hits[0].id))
        if not scores:
            scores, ids = [0.0], [-1]
        return scores, ids
    def dim(self):
        return self.dim_

class ClosetDB:
    def __init__(self, user_id: str, root: str = "data"):
        self.user_id = (user_id or "default").strip().replace("/", "_")
        self.root = Path(root) / self.user_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "closet.json"
        self.index_path = self.root / "index.faiss"
        self.items: List[Dict[str, Any]] = []
        backend_choice = os.getenv("VECTOR_BACKEND", "faiss").lower()
        if backend_choice == "qdrant":
            try:
                self.backend = QdrantBackend(dim=512, user_id=self.user_id)
            except Exception:
                self.backend = None
        elif backend_choice == "milvus":
            try:
                self.backend = MilvusBackend(dim=512, user_id=self.user_id)
            except Exception:
                self.backend = None
        else:
            self.backend = FaissBackend(dim=512, index_path=self.index_path if faiss is not None else None)
        self._load()

    def _load(self):
        if self.meta_path.exists():
            self.items = json.loads(self.meta_path.read_text())
        else:
            self.items = []

    def _save_meta(self):
        self.meta_path.write_text(json.dumps(self.items, indent=2))

    def add_item(self, pil_img: Image.Image, original_name: str) -> Dict[str, Any]:
        safe_name = (original_name or "item.jpg").replace("/", "_")
        img_id = len(self.items)
        filename = f"{img_id:05d}_{safe_name}"
        img_path = self.root / filename
        pil_img.save(img_path)
        colors = dominant_colors(pil_img, k=3)
        caption = image_to_caption(pil_img)
        category = classify_category(pil_img)
        vec = embed_image(pil_img)[0].tolist()
        if self.backend is not None:
            try:
                self.backend.add(np.array([vec], dtype="float32"), [img_id])
                if isinstance(self.backend, FaissBackend):
                    self.backend.save(self.index_path)
            except Exception:
                pass
        row = {
            "id": img_id,
            "path": str(img_path),
            "filename": filename,
            "caption": caption,
            "colors": colors,
            "color_names": [hex_to_color_name(c) for c in colors],
            "category": category,
            "vec": vec,
        }
        self.items.append(row)
        self._save_meta()
        return row

    def search_text(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        if len(self.items) == 0:
            return []
        q = embed_text(query)
        if self.backend is not None:
            try:
                scores, ids = self.backend.search(q, min(top_k, max(1, len(self.items))))
                hits = []
                for idx in ids:
                    if idx == -1:
                        continue
                    if 0 <= idx < len(self.items):
                        hits.append(self.items[idx])
                return hits
            except Exception:
                pass
        return []

    def all_items(self) -> List[Dict[str, Any]]:
        return list(self.items)

    def cluster_items(self, k: int = 3) -> Dict[str, Any]:
        if KMeans is None or len(self.items) < k:
            return {"clusters": [], "note": "Not enough items or sklearn missing."}
        X = np.array([it["vec"] for it in self.items], dtype="float32")
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = km.fit_predict(X)
        clusters = []
        for c in range(k):
            idxs = np.where(labels == c)[0].tolist()
            items = [self.items[i] for i in idxs]
            clusters.append({
                "cluster": int(c),
                "count": len(items),
                "items": [{"filename": it["filename"], "category": it["category"], "colors": it["colors"]} for it in items]
            })
        return {"clusters": clusters, "note": ""}

SYSTEM_STYLE = """You are a seasoned personal stylist and wardrobe planner.
You must produce practical, cohesive outfits from the user's existing closet.
Be explicit about which pieces you're using (reference filename), why they work together (colors, silhouette, occasion), and what gaps to fill.
Keep suggestions concise and structured.
"""

def call_llm(prompt: str) -> str:
    model_id = os.getenv("LLM_MODEL_ID", "").strip()
    token = os.getenv("HF_TOKEN", "").strip()
    if model_id and token:
        try:
            client = InferenceClient(model=model_id, token=token)
            resp = client.text_generation(
                prompt,
                max_new_tokens=600,
                temperature=0.6,
                do_sample=True,
                repetition_penalty=1.05,
            )
            return resp
        except Exception:
            pass
    flan = get_flan()
    out = flan(prompt, max_new_tokens=400)
    return out[0]["generated_text"]

def build_stylist_prompt(event_desc: str, weather: str, style_level: str, pref_colors: str,
                         closet_items: List[Dict[str, Any]], retrieved: List[Dict[str, Any]]) -> str:
    closet_summary = []
    for it in closet_items[:40]:
        closet_summary.append(f"- {it['filename']}: {it['caption']} | {it['category']} | colors={','.join(it['colors'])}")
    retrieved_summary = []
    for it in retrieved[:8]:
        retrieved_summary.append(f"- {it['filename']}: {it['caption']} | {it['category']} | colors={','.join(it['colors'])}")
    instructions = f"""
{SYSTEM_STYLE}

User context:
- Occasion/Event: {event_desc}
- Weather: {weather}
- Dress code / style level: {style_level}
- Preferred colors: {pref_colors}

Closet (subset):
{os.linesep.join(closet_summary) if closet_summary else "(closet empty)"} 

Relevant pieces (retrieval):
{os.linesep.join(retrieved_summary) if retrieved_summary else "(none)"} 

Task:
1) Propose 2–3 complete outfits using only items from the closet. Reference items by filename.
2) For each outfit, explain briefly why it works (color harmony, silhouette, season).
3) Identify 3 concrete gaps (missing items to buy) with color/material suggestions.
4) Keep the answer concise and structured with headings and bullet points.
"""
    return instructions.strip()

def ensure_db(user_id: str) -> ClosetDB:
    return ClosetDB(user_id=user_id, root="data")

def ui_upload(user_id: str, upload_files: List[str]):
    if not user_id:
        return "Please enter a user name/ID first.", []
    if not upload_files:
        return "No images uploaded.", []
    db = ensure_db(user_id)
    cards = []
    for f in upload_files:
        try:
            pil = Image.open(f).convert("RGB")
        except Exception:
            continue
        row = db.add_item(pil, os.path.basename(f))
        names = ", ".join(get_item_color_names(row))
        caption = (
            f"{row['filename']}\n"
            f"Description: {row['caption']}\n"
            f"Category: {row['category']}\n"
            f"Detected colors: {names}\n"
            f"Color codes: {', '.join(row['colors'])}"
        )
        cards.append((row["path"], caption))
    msg = f"Added {len(cards)} item(s) to closet '{user_id}'."
    return msg, cards


def ui_browse(user_id: str, filter_cat: str, text_query: str):
    if not user_id:
        return []
    db = ensure_db(user_id)
    items = db.all_items()
    if text_query:
        items = db.search_text(text_query, top_k=24)
    if filter_cat and filter_cat != "all":
        items = [it for it in items if it["category"] == filter_cat]
    cards = []
    for it in items:
        names = ", ".join(get_item_color_names(it))
        caption = (
            f"{it['filename']}\n"
            f"Description: {it['caption']}\n"
            f"Category: {it['category']}\n"
            f"Detected colors: {names}\n"
            f"Color codes: {', '.join(it.get('colors', []))}"
        )
        cards.append((it["path"], caption))
    return cards


def ui_stylist(user_id: str, event_desc: str, weather: str, style_level: str,
               pref_colors: str, retrieval_query: str):
    if not user_id:
        return "Please enter a user name/ID first.", []
    db = ensure_db(user_id)
    closet = db.all_items()
    if len(closet) == 0:
        return "Your closet is empty. Upload items first.", []

    cards, answer = make_three_outfits(
        closet,
        occasion=f"{event_desc or 'Everyday'} · {weather or 'Any weather'} · {style_level or 'Any style'}",
        preferred_colors=pref_colors or "",
    )
    return answer, cards

def ui_insights(user_id: str, k: int):
    if not user_id:
        return "Please enter a user name/ID first."
    db = ensure_db(user_id)
    res = db.cluster_items(k=k)
    if res.get("note"):
        return res["note"]
    lines = ["### Closet Clusters"]
    for cl in res["clusters"]:
        lines.append(f"Cluster {cl['cluster']} — {cl['count']} items")
        for it in cl["items"][:10]:
            lines.append(f"- {it['filename']} | {it['category']} | {', '.join(it['colors'])}")
        lines.append("")
    return "\n".join(lines)

def check_pin(pin_input: str) -> bool:
    required = os.getenv("PIN_CODE", "").strip()
    if not required:
        return True
    return (pin_input or "").strip() == required

CUSTOM_CSS = """
:root {
    --vw-ink: #292820;
    --vw-muted: #77766d;
    --vw-cream: #f6f5f0;
    --vw-card: #ffffff;
    --vw-line: #e8e6dd;
    --vw-olive: #59634d;
    --vw-olive-dark: #414a38;
}
.gradio-container {
    background: var(--vw-cream) !important;
    color: var(--vw-ink) !important;
    max-width: 1440px !important;
}
.gradio-container .main {
    background: transparent !important;
}
#vw-header {
    background: linear-gradient(120deg, #e9e9df 0%, #f4eee5 58%, #e6ebe3 100%);
    border: 1px solid #e2e1d7;
    border-radius: 24px;
    padding: 30px 34px;
    margin: 8px 0 22px 0;
}
#vw-header .eyebrow {
    color: #59634d;
    text-transform: uppercase;
    letter-spacing: .16em;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 10px;
}
#vw-header h1 {
    color: #292820;
    font-size: clamp(30px, 4vw, 46px);
    line-height: 1.08;
    margin: 0 0 10px 0;
    font-weight: 700;
}
#vw-header p {
    color: #68685f;
    font-size: 15px;
    margin: 0;
    max-width: 720px;
}
.vw-panel {
    background: #fff;
    border: 1px solid var(--vw-line);
    border-radius: 18px;
    padding: 18px;
}
.vw-section-title {
    color: var(--vw-ink);
    font-weight: 650;
}
.gradio-container .tabs {
    border-bottom: 1px solid var(--vw-line);
    gap: 8px;
}
.gradio-container button[role="tab"] {
    border-radius: 12px 12px 0 0 !important;
    padding: 12px 18px !important;
    color: #66675e !important;
    font-weight: 600 !important;
}
.gradio-container button[role="tab"][aria-selected="true"] {
    color: var(--vw-olive-dark) !important;
    border-bottom: 3px solid var(--vw-olive) !important;
    background: #eeefe8 !important;
}
.gradio-container .primary {
    background: var(--vw-olive) !important;
    border: 1px solid var(--vw-olive) !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: 650 !important;
    min-height: 44px;
}
.gradio-container .primary:hover {
    background: var(--vw-olive-dark) !important;
}
.gradio-container .secondary {
    border-radius: 12px !important;
    min-height: 42px;
}
.gradio-container input, .gradio-container textarea,
.gradio-container .wrap, .gradio-container select {
    border-radius: 10px !important;
}
.gradio-container .block {
    border-color: var(--vw-line) !important;
}
.gradio-container .gallery {
    border-radius: 14px !important;
}
#vw-auth {
    background: #fff;
    border: 1px solid var(--vw-line);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 18px;
}
#vw-footer {
    color: #85847b;
    text-align: center;
    font-size: 12px;
    padding: 20px 8px 8px;
}
"""

if __name__ == "__main__":
    with gr.Blocks(
        title="Virtual Wardrobe | AI Personal Stylist",
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="stone",
            neutral_hue="slate",
            radius_size="lg",
            spacing_size="md",
        ),
        css=CUSTOM_CSS,
    ) as demo:
        gr.HTML("""
        <div id="vw-header">
            <div class="eyebrow">Your personal fashion space</div>
            <h1>Virtual Wardrobe</h1>
            <p>Build your digital closet, discover fresh outfit combinations,
            and make getting dressed a little easier with your AI stylist.</p>
        </div>
        """)

        with gr.Group(elem_id="vw-auth"):
            gr.Markdown("### Welcome back")
            gr.Markdown("Enter your wardrobe ID and unlock your personal closet.")
            with gr.Row(equal_height=True):
                user_id = gr.Textbox(
                    label="Wardrobe ID",
                    value="demo",
                    placeholder="Enter your user ID",
                    scale=2,
                )
                pin = gr.Textbox(
                    label="PIN (optional)",
                    type="password",
                    placeholder="Enter PIN if enabled",
                    scale=2,
                )
                auth_ok = gr.Checkbox(
                    label="Unlocked",
                    value=False,
                    interactive=False,
                    scale=1,
                )
                auth_btn = gr.Button("Unlock wardrobe", variant="primary", scale=1)

        def do_auth(pin_val):
            return check_pin(pin_val)

        auth_btn.click(do_auth, inputs=[pin], outputs=[auth_ok])

        with gr.Tabs():
            with gr.Tab("＋  Add clothes"):
                gr.Markdown("## Add to your wardrobe")
                gr.Markdown(
                    "Upload clear photos of your clothing. The AI will analyze each "
                    "item and save it to your digital closet."
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        upload = gr.File(
                            label="Choose clothing photos",
                            file_types=["image"],
                            file_count="multiple",
                        )
                        add_btn = gr.Button("Analyze & save items", variant="primary")
                    with gr.Column(scale=2):
                        gr.Markdown(
                            """
                            **For the best results**
                            - Use one clothing item per photo.
                            - Choose clear, well-lit images.
                            - Keep the item fully visible.
                            - Upload different categories for more outfit choices.
                            """
                        )
                add_status = gr.Markdown()
                gr.Markdown("### Recently added")
                gallery_add = gr.Gallery(
                    label="New wardrobe items",
                    columns=4,
                    height=390,
                    show_download_button=False,
                )
                add_btn.click(
                    fn=lambda ok, u, f: (
                        ("Authentication required. Please unlock your wardrobe.", [])
                        if not ok else ui_upload(u, f)
                    ),
                    inputs=[auth_ok, user_id, upload],
                    outputs=[add_status, gallery_add],
                )

            with gr.Tab("▦  My wardrobe"):
                gr.Markdown("## Your clothing collection")
                gr.Markdown("Browse everything you've saved or narrow your collection by category.")
                with gr.Row():
                    cat = gr.Dropdown(
                        choices=["all"] + CATEGORIES,
                        value="all",
                        label="Clothing category",
                        scale=1,
                    )
                    query = gr.Textbox(
                        label="Search your closet",
                        placeholder="Try: cream sweater, blue jeans, black shoes",
                        scale=2,
                    )
                    browse_btn = gr.Button("Show my clothes", variant="primary", scale=1)
                gallery_browse = gr.Gallery(
                    label="Wardrobe items",
                    columns=4,
                    height=560,
                    show_download_button=False,
                )
                browse_btn.click(
                    fn=lambda ok, u, c, q: (
                        [] if not ok else ui_browse(u, c, q)
                    ),
                    inputs=[auth_ok, user_id, cat, query],
                    outputs=gallery_browse,
                )

            with gr.Tab("✧  AI stylist"):
                gr.Markdown("## Let your AI stylist create an outfit")
                gr.Markdown(
                    "Tell us where you're going and what the weather is like. Your stylist will create exactly three combinations, each using three pictures from your saved wardrobe."
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        event_desc = gr.Textbox(
                            label="What's the occasion?",
                            placeholder="e.g. university day, dinner with friends, interview",
                        )
                        with gr.Row():
                            weather = gr.Dropdown(
                                choices=["hot", "mild", "cool", "cold", "rainy"],
                                value="mild",
                                label="Weather",
                            )
                            style_level = gr.Dropdown(
                                choices=["casual", "smart casual", "business", "formal"],
                                value="smart casual",
                                label="Dress code",
                            )
                        pref_colors = gr.Textbox(
                            label="Colors you like",
                            placeholder="e.g. black, beige, navy blue",
                        )
                        with gr.Accordion("Advanced search (optional)", open=False):
                            retrieval_query = gr.Textbox(
                                label="Search override",
                                placeholder="Leave blank to use your occasion and preferences",
                            )
                        go_btn = gr.Button("✧  Generate 3 outfits", variant="primary")
                    with gr.Column(scale=2):
                        gr.Markdown(
                            """
                            ### A little styling inspiration
                            **Casual day** — comfortable pieces with easy color combinations.

                            **Smart casual** — polished, relaxed looks for everyday plans.

                            **Formal event** — coordinated pieces with a more refined feel.
                            """
                        )
                out_md = gr.Markdown()
                gr.Markdown("### Your 3 outfits · 3 pictures each")
                related = gr.Gallery(
                    label="Relevant wardrobe items",
                    columns=4,
                    height=390,
                    show_download_button=False,
                )
                go_btn.click(
                    fn=lambda ok, u, a, b, c, d, e: (
                        ("Authentication required. Please unlock your wardrobe.", [])
                        if not ok else ui_stylist(u, a, b, c, d, e)
                    ),
                    inputs=[
                        auth_ok, user_id, event_desc, weather, style_level,
                        pref_colors, retrieval_query
                    ],
                    outputs=[out_md, related],
                )

            with gr.Tab("▤  Wardrobe insights"):
                gr.Markdown("## Understand your wardrobe")
                gr.Markdown(
                    "Explore groups of similar clothing items. Add more items to "
                    "your closet for more useful insights."
                )
                with gr.Row():
                    k_clusters = gr.Slider(
                        2, 6, value=3, step=1, label="Number of clothing groups"
                    )
                    insights_btn = gr.Button("Analyze my wardrobe", variant="primary")
                insights_md = gr.Markdown()
                insights_btn.click(
                    fn=lambda ok, u, k: (
                        "Authentication required. Please unlock your wardrobe."
                        if not ok else ui_insights(u, int(k))
                    ),
                    inputs=[auth_ok, user_id, k_clusters],
                    outputs=insights_md,
                )

        gr.HTML("""
        <div id="vw-footer">
            VIRTUAL WARDROBE · Your closet, thoughtfully organized.
        </div>
        """)

    demo.launch()
