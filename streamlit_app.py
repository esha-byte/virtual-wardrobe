import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

import app as backend

st.set_page_config(page_title="Virtual Wardrobe AI", page_icon="👗", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f6f5f0; }
    h1, h2, h3 { color: #292820; }
    div.stButton > button {
        background: #59634d; color: white; border-radius: 10px;
        border: 0; min-height: 2.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("👗 Virtual Wardrobe")
st.write("Build your digital closet, explore your clothing, and create outfit combinations.")

with st.sidebar:
    st.header("Your wardrobe")
    user_id = st.text_input("Wardrobe ID", value="demo")
    pin = st.text_input("PIN (if enabled)", type="password")
    unlocked = st.button("Unlock wardrobe", use_container_width=True)
    if unlocked:
        st.session_state["wardrobe_unlocked"] = backend.check_pin(pin)
    if "wardrobe_unlocked" not in st.session_state:
        st.session_state["wardrobe_unlocked"] = False
    if st.session_state["wardrobe_unlocked"]:
        st.success("Wardrobe unlocked")
    else:
        st.info("Unlock your wardrobe to use its features.")


def require_unlock():
    if not st.session_state.get("wardrobe_unlocked", False):
        st.warning("Please unlock your wardrobe in the sidebar first.")
        return False
    if not user_id.strip():
        st.warning("Enter a Wardrobe ID in the sidebar.")
        return False
    return True


tab_add, tab_browse, tab_stylist, tab_insights = st.tabs(
    ["＋ Add clothes", "▦ My wardrobe", "✧ AI stylist", "▤ Wardrobe insights"]
)

with tab_add:
    st.subheader("Add clothing photos")
    st.write("Upload clear photos. The AI will generate a caption, classify each item, and detect its dominant colours.")
    uploads = st.file_uploader(
        "Choose clothing photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if st.button("Analyze and save items", key="add_items"):
        if require_unlock():
            if not uploads:
                st.warning("Choose at least one image.")
            else:
                added, errors = 0, []
                db = backend.ensure_db(user_id.strip())
                progress = st.progress(0)
                for index, uploaded in enumerate(uploads):
                    try:
                        image = Image.open(uploaded).convert("RGB")
                        db.add_item(image, uploaded.name)
                        added += 1
                    except Exception as exc:
                        errors.append(f"{uploaded.name}: {exc}")
                    progress.progress((index + 1) / len(uploads))
                st.success(f"Saved {added} clothing item(s) to wardrobe '{user_id}'.")
                for error in errors:
                    st.error(error)

with tab_browse:
    st.subheader("Your clothing collection")
    if require_unlock():
        wardrobe_items = backend.ensure_db(user_id.strip()).all_items()
        if wardrobe_items:
            st.markdown("**Correct an AI category (for existing photos)**")
            st.caption("If an item is classified incorrectly, choose its correct category and save. This also fixes outfit generation.")
            item_options = {
                f"{item.get('filename', 'Item')} — currently {backend.normalize_category(item.get('category'))}": item
                for item in wardrobe_items
            }
            selected_label = st.selectbox("Select clothing item", list(item_options.keys()), key="category_item")
            selected_item = item_options[selected_label]
            current_category = backend.normalize_category(selected_item.get("category"))
            default_index = backend.CATEGORIES.index(current_category) if current_category in backend.CATEGORIES else 0
            new_category = st.selectbox(
                "Correct category",
                backend.CATEGORIES,
                index=default_index,
                key=f"new_category_{selected_item.get('id')}",
            )
            if st.button("Save category correction", key="save_category"):
                backend.set_item_category(user_id.strip(), selected_item["id"], new_category)
                st.success(f"Updated {selected_item.get('filename')} to {new_category}.")
                st.rerun()
            st.divider()
        else:
            st.info("Your wardrobe is empty. Add clothing photos first.")

    col1, col2 = st.columns([1, 2])
    with col1:
        category = st.selectbox("Category filter", ["all"] + backend.CATEGORIES)
    with col2:
        query = st.text_input("Search your closet", placeholder="e.g. cream sweater, blue jeans")
    if st.button("Show my clothes", key="browse"):
        if require_unlock():
            items = backend.ui_browse(user_id.strip(), category, query)
            if not items:
                st.info("No matching clothing items found. Add some clothes first.")
            else:
                cols = st.columns(3)
                for i, (image_path, caption) in enumerate(items):
                    with cols[i % 3]:
                        if Path(image_path).exists():
                            st.image(image_path, use_container_width=True)
                        st.caption(caption)

with tab_stylist:
    st.subheader("Generate outfit combinations")
    event = st.text_input("Occasion", placeholder="University, dinner, interview...")
    c1, c2 = st.columns(2)
    with c1:
        weather = st.selectbox("Weather", ["hot", "mild", "cool", "cold", "rainy"], index=1)
    with c2:
        style = st.selectbox("Dress code", ["casual", "smart casual", "business", "formal"], index=1)
    colors = st.text_input("Preferred colours", placeholder="black, beige, navy blue")
    retrieval = st.text_input("Advanced search (optional)")
    if st.button("✧ Generate 3 outfits", key="generate"):
        if require_unlock():
            with st.spinner("Creating outfit combinations..."):
                answer, cards = backend.ui_stylist(
                    user_id.strip(), event, weather, style, colors, retrieval
                )
            st.markdown(answer)
            if cards:
                cols = st.columns(3)
                for i, (image_path, caption) in enumerate(cards):
                    with cols[i % 3]:
                        if Path(image_path).exists():
                            st.image(image_path, use_container_width=True)
                        st.caption(caption)

with tab_insights:
    st.subheader("Wardrobe insights")
    clusters = st.slider("Number of clothing groups", 2, 6, 3)
    if st.button("Analyze my wardrobe", key="insights"):
        if require_unlock():
            st.markdown(backend.ui_insights(user_id.strip(), clusters))

st.divider()
st.caption("VIRTUAL WARDROBE · AI-assisted clothing organization and outfit planning.")
st.caption("AI-generated classifications and recommendations may be incorrect. Please review suggestions.")
