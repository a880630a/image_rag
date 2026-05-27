"""Streamlit UI for Multimodal Photo RAG — Memoria with all features."""

import json
import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

import config
from indexer import index_directory, index_single_image, get_genai_client, get_chroma_collection
from searcher import (
    search_photos, search_by_image, generate_ai_answer,
    delete_photo, get_all_photos_sorted_by_date,
)

st.set_page_config(
    page_title="Memoria — 智慧圖片檢索",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Block Streamlit telemetry ---
st.markdown("""
<script>
const _origFetch = window.fetch;
window.fetch = function(url, opts) {
    if (typeof url === 'string' && (url.includes('fivetran.com') || url.includes('data.streamlit.io/metrics'))) {
        return Promise.resolve(new Response('{}', {status: 200}));
    }
    return _origFetch.apply(this, arguments);
};
</script>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@300;400;500;700&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,700;1,9..40,300&family=Playfair+Display:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">

<style>
:root { color-scheme: light !important; }

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: #FDFBF7 !important;
    color: #2D2A26 !important;
}

.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.03'/%3E%3C/svg%3E");
    pointer-events: none;
    z-index: 0;
}

/* ─── SIDEBAR ─── */
[data-testid="stSidebar"] {
    background: #F5F0E8 !important;
    border-right: 1px solid #E8E0D4 !important;
}
[data-testid="stSidebar"] * { color: #4A4540 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8C8478 !important;
    margin-top: 1.5rem !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: #C4956A !important;
    color: #FFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.6rem 1rem !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #B07D52 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(196, 149, 106, 0.3) !important;
}
[data-testid="stSidebar"] .stTextInput > div > div > input {
    background: #FDFBF7 !important;
    border: 1px solid #DDD5C8 !important;
    border-radius: 8px !important;
    color: #2D2A26 !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    color: #C4956A !important;
    font-size: 2.4rem !important;
}
[data-testid="stSidebar"] .stButton:last-of-type > button {
    background: transparent !important;
    color: #C4956A !important;
    border: 1px solid #DDD5C8 !important;
}
[data-testid="stSidebar"] .stButton:last-of-type > button:hover {
    background: #FFF0E6 !important;
    border-color: #C4956A !important;
    box-shadow: none !important;
    transform: none !important;
}

/* ─── TYPOGRAPHY ─── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Playfair Display', 'Noto Sans TC', serif !important;
    color: #2D2A26 !important;
}
p, span, div, label, li, a {
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif !important;
    color: #4A4540 !important;
}

/* ─── MAIN ─── */
[data-testid="stMainBlockContainer"] {
    max-width: 1100px !important;
    padding-top: 2rem !important;
}

/* ─── HEADER ─── */
.memoria-header {
    text-align: center;
    padding: 2.5rem 0 1rem;
}
.memoria-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.6rem !important;
    font-weight: 600 !important;
    color: #2D2A26 !important;
    letter-spacing: -0.02em;
    margin-bottom: 0.3rem !important;
    line-height: 1.2;
}
.memoria-header h1 em { font-style: italic; color: #C4956A; }
.memoria-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.95rem;
    color: #8C8478;
    font-weight: 300;
}
.header-line {
    width: 60px;
    height: 2px;
    background: linear-gradient(90deg, transparent, #C4956A, transparent);
    margin: 1.2rem auto 0;
}

/* ─── TABS ─── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    justify-content: center;
    border-bottom: 1px solid #E8E0D4;
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 400 !important;
    color: #8C8478 !important;
    padding: 0.8rem 1.6rem !important;
    border: none !important;
    background: transparent !important;
    transition: color 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: #C4956A !important; }
.stTabs [aria-selected="true"] {
    color: #2D2A26 !important;
    font-weight: 500 !important;
    border-bottom: 2px solid #C4956A !important;
}
.stTabs [data-baseweb="tab-highlight"] { background-color: #C4956A !important; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ─── INPUTS ─── */
[data-testid="stMainBlockContainer"] .stTextInput > div > div > input {
    background: #FFFFFF !important;
    border: 1.5px solid #E8E0D4 !important;
    border-radius: 16px !important;
    padding: 1rem 1.5rem !important;
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif !important;
    font-size: 1.05rem !important;
    color: #2D2A26 !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.04) !important;
    transition: all 0.3s ease !important;
}
[data-testid="stMainBlockContainer"] .stTextInput > div > div > input:focus {
    border-color: #C4956A !important;
    box-shadow: 0 4px 20px rgba(196, 149, 106, 0.15) !important;
}
[data-testid="stMainBlockContainer"] .stTextInput > div > div > input::placeholder {
    color: #B8B0A4 !important;
    font-weight: 300 !important;
}
[data-testid="stMainBlockContainer"] .stNumberInput > div > div > input {
    background: #FFFFFF !important;
    border: 1.5px solid #E8E0D4 !important;
    border-radius: 10px !important;
    color: #2D2A26 !important;
}

/* ─── PHOTO CARDS ─── */
[data-testid="stMainBlockContainer"] [data-testid="stImage"] {
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 16px rgba(0,0,0,0.06);
    transition: all 0.35s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
[data-testid="stMainBlockContainer"] [data-testid="stImage"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 32px rgba(0,0,0,0.12);
}
[data-testid="stMainBlockContainer"] [data-testid="stImage"] img {
    border-radius: 12px;
}

/* ─── CHIPS ─── */
.tag-chip {
    display: inline-block;
    background: #F0EDE6;
    color: #6B6560;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'DM Sans', sans-serif;
    margin: 2px 3px;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}
.tag-chip:hover { background: #E8E2D8; border-color: #D4CCC0; }
.brand-chip {
    display: inline-block;
    background: linear-gradient(135deg, #FFF4EC, #FFEBD8);
    color: #B07D52;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    margin: 2px 3px;
    border: 1px solid #F0D4B8;
}
.food-chip {
    display: inline-block;
    background: linear-gradient(135deg, #F0F7EC, #E0F0D8);
    color: #5A7A48;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    margin: 2px 3px;
    border: 1px solid #C8DEB8;
}
.scene-chip {
    display: inline-block;
    background: linear-gradient(135deg, #ECF0F7, #D8E4F0);
    color: #4A6080;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    margin: 2px 3px;
    border: 1px solid #B8CCDE;
}

/* ─── BADGES ─── */
.similarity-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
}
.sim-high { color: #7AA874; border: 1px solid #C8DEB8; background: linear-gradient(135deg, #F5FAF2, #EAF4E4); }
.sim-mid  { color: #C4956A; border: 1px solid #E8DDD0; background: linear-gradient(135deg, #FDFBF7, #F5F0E8); }
.sim-low  { color: #A09890; border: 1px solid #E0D8CC; background: linear-gradient(135deg, #FAF8F4, #F0EDE6); }

.date-badge {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.78rem;
    color: #8C8478;
    margin: 4px 0;
}
.photo-desc {
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
    font-size: 0.8rem;
    line-height: 1.55;
    color: #6B6560;
    margin: 6px 0;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.photo-filename {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.82rem;
    font-weight: 500;
    color: #2D2A26;
    margin: 8px 0 2px;
}

/* ─── SECTION HEADERS ─── */
.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #2D2A26;
    font-weight: 400;
    margin: 0.5rem 0 1.2rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #E8E0D4;
}
.section-header span { color: #C4956A !important; font-weight: 600; }

/* ─── AI ANSWER ─── */
.ai-answer {
    background: linear-gradient(135deg, #FDFBF7, #F5F0E8);
    border: 1px solid #E8DDD0;
    border-left: 3px solid #C4956A;
    border-radius: 0 12px 12px 0;
    padding: 1.2rem 1.5rem;
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
    font-size: 0.95rem;
    color: #4A4540;
    line-height: 1.7;
    margin: 0.8rem 0 1.2rem;
}
.ai-answer-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #C4956A;
    margin-bottom: 6px;
    font-weight: 500;
}

/* ─── DATE SUMMARY ─── */
.date-summary {
    background: linear-gradient(135deg, #FFF8F0, #FFF4EC);
    border: 1px solid #F0D4B8;
    border-radius: 12px;
    padding: 1rem 1.4rem;
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
    font-size: 0.9rem;
    color: #8C6A40;
    margin: 0.8rem 0 1.2rem;
}
.date-summary strong { color: #B07D52 !important; font-weight: 600; }

/* ─── TIMELINE ─── */
.timeline-date {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: #C4956A;
    font-weight: 600;
    padding: 0.8rem 0 0.4rem;
    border-bottom: 1px solid #E8E0D4;
    margin: 1.5rem 0 1rem;
}
.timeline-undated {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    color: #B8B0A4;
    padding: 0.8rem 0 0.4rem;
    border-bottom: 1px solid #E8E0D4;
    margin: 1.5rem 0 1rem;
}

/* ─── FILTER ROW ─── */
.filter-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 0.5rem 0 1rem;
    align-items: center;
}
.filter-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    color: #B8B0A4;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-right: 4px;
}

/* ─── SEARCH SUGGESTIONS ─── */
.search-suggestions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin: 1rem 0 0.5rem;
}
.search-pill {
    display: inline-block;
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
    font-size: 0.8rem;
    color: #8C8478;
    background: #F5F0E8;
    padding: 6px 16px;
    border-radius: 20px;
    border: 1px solid #E8E0D4;
    cursor: default;
    transition: all 0.2s ease;
}
.search-pill:hover { background: #EDE6DA; color: #6B6560; }

/* ─── EMPTY STATE ─── */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: #B8B0A4;
}
.empty-state .icon { font-size: 3rem; margin-bottom: 1rem; opacity: 0.5; }
.empty-state p { font-family: 'DM Sans', 'Noto Sans TC', sans-serif; font-size: 1rem; color: #B8B0A4 !important; }

.photo-count {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.82rem;
    color: #8C8478;
    background: #F0EDE6;
    padding: 4px 14px;
    border-radius: 20px;
    margin-left: 8px;
}

/* ─── DETAIL MODAL ─── */
.detail-box {
    background: #FFFFFF;
    border: 1px solid #E8E0D4;
    border-radius: 14px;
    padding: 1.5rem;
    margin: 0.5rem 0 1rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
}
.detail-section-title {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #B8B0A4;
    margin: 1rem 0 0.4rem;
    font-weight: 500;
}
.detail-value {
    font-family: 'DM Sans', 'Noto Sans TC', sans-serif;
    font-size: 0.88rem;
    color: #4A4540;
    line-height: 1.6;
}

/* ─── DELETE BUTTON ─── */
[data-testid="stMainBlockContainer"] button[kind="secondary"] {
    font-size: 0.75rem !important;
    padding: 0.2rem 0.6rem !important;
}

/* ─── DIVIDER ─── */
[data-testid="stMainBlockContainer"] hr {
    border: none !important;
    border-top: 1px solid #EDE8E0 !important;
    margin: 0.6rem 0 !important;
}

/* ─── EXPANDER ─── */
[data-testid="stExpander"] {
    background: #F5F0E8 !important;
    border: 1px solid #E8E0D4 !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary {
    font-family: 'DM Sans', sans-serif !important;
    color: #8C8478 !important;
    font-size: 0.85rem !important;
}

/* ─── HIDE DEFAULTS ─── */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.stDeployButton { display: none; }

/* ─── ANIMATIONS ─── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}
[data-testid="stMainBlockContainer"] [data-testid="stImage"] {
    animation: fadeInUp 0.5s ease forwards;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="memoria-header">
    <h1><em>Memoria</em> ✦ 智慧圖片檢索</h1>
    <p class="memoria-subtitle">用自然語言探索你的回憶 — 支援中文、英文、日文</p>
    <div class="header-line"></div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SIDEBAR — Settings, Import, Stats
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("設定")
    api_key = st.text_input(
        "Google API Key",
        value=config.GOOGLE_API_KEY,
        type="password",
        help="從 https://aistudio.google.com/apikey 免費取得",
    )
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        config.GOOGLE_API_KEY = api_key

    st.header("匯入照片")
    uploaded_files = st.file_uploader(
        "上傳照片",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="選擇要索引的照片",
    )
    dir_path = st.text_input("或輸入照片資料夾路徑", placeholder="/path/to/photos")

    # ─── Feature 6: Improved batch import ───
    if st.button("開始索引", type="primary", use_container_width=True):
        if not config.GOOGLE_API_KEY:
            st.error("請先設定 Google API Key")
        else:
            if uploaded_files:
                upload_dir = os.path.join(os.path.dirname(__file__), "uploaded_photos")
                os.makedirs(upload_dir, exist_ok=True)

                progress_bar = st.progress(0)
                status_text = st.empty()
                result_container = st.container()

                client = get_genai_client()
                collection = get_chroma_collection()
                success_count = 0
                skip_count = 0
                error_count = 0

                for i, uploaded_file in enumerate(uploaded_files):
                    save_path = os.path.join(upload_dir, uploaded_file.name)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    status_text.markdown(
                        f'<div style="font-family: DM Sans, sans-serif; font-size: 0.85rem; color: #8C8478;">'
                        f'正在分析 <strong style="color:#C4956A">{uploaded_file.name}</strong> '
                        f'({i+1}/{len(uploaded_files)})</div>',
                        unsafe_allow_html=True,
                    )
                    try:
                        result = index_single_image(client, collection, save_path)
                        if result["status"] == "indexed":
                            success_count += 1
                            with result_container:
                                desc = result.get("vision", {}).get("description", "")[:60]
                                st.caption(f"✅ {uploaded_file.name}: {desc}")
                        else:
                            skip_count += 1
                    except Exception as e:
                        error_count += 1
                        with result_container:
                            st.caption(f"❌ {uploaded_file.name}: {str(e)[:50]}")

                    progress_bar.progress((i + 1) / len(uploaded_files))
                    import time; time.sleep(4)

                status_text.empty()
                st.success(f"完成！新索引: {success_count} | 已存在: {skip_count} | 錯誤: {error_count}")

            elif dir_path and os.path.isdir(dir_path):
                progress_bar = st.progress(0)
                status_text = st.empty()
                result_container = st.container()

                def update_progress(current, total, path):
                    progress_bar.progress((current + 1) / total if total > 0 else 1.0)
                    status_text.markdown(
                        f'<div style="font-family: DM Sans, sans-serif; font-size: 0.85rem; color: #8C8478;">'
                        f'正在分析 <strong style="color:#C4956A">{os.path.basename(path)}</strong> '
                        f'({current+1}/{total})</div>',
                        unsafe_allow_html=True,
                    )

                results = index_directory(dir_path, progress_callback=update_progress)
                indexed = sum(1 for r in results if r["status"] == "indexed")
                skipped = sum(1 for r in results if r["status"] == "skipped")
                errors = sum(1 for r in results if r["status"] == "error")

                # Show individual results
                with result_container:
                    for r in results:
                        name = os.path.basename(r.get("path", ""))
                        if r["status"] == "indexed":
                            desc = r.get("vision", {}).get("description", "")[:50]
                            st.caption(f"✅ {name}: {desc}")
                        elif r["status"] == "error":
                            st.caption(f"❌ {name}: {r.get('error', '')[:40]}")

                status_text.empty()
                st.success(f"完成！新索引: {indexed} | 已存在: {skipped} | 錯誤: {errors}")
            else:
                st.warning("請上傳照片或輸入有效的資料夾路徑")

    st.header("資料庫")
    try:
        collection = get_chroma_collection()
        count = collection.count()
        st.metric("已索引照片數", count)
    except Exception:
        st.metric("已索引照片數", 0)

    if st.button("清除所有索引", use_container_width=True):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
            client.delete_collection(config.CHROMA_COLLECTION_NAME)
            st.success("已清除所有索引")
            st.rerun()
        except Exception as e:
            st.error(f"清除失敗: {e}")


# ══════════════════════════════════════════════════════════════
# HELPER: Render photo card
# ══════════════════════════════════════════════════════════════
def render_photo_card(data, show_similarity=False, show_detail=True, show_delete=False, card_key=None):
    """Render a photo card with metadata, optional detail expander, optional delete."""
    # Normalize data format
    if isinstance(data.get("brands"), str):
        img_path = data.get("path", "")
        filename = data.get("filename", "")
        description = data.get("description", "")
        brands = json.loads(data.get("brands", "[]"))
        food = json.loads(data.get("food", "[]"))
        landmarks = json.loads(data.get("landmarks", "[]"))
        tags = json.loads(data.get("tags", "[]"))
        scene_type = data.get("scene_type", "")
        time_of_day = data.get("time_of_day", "")
        date = data.get("date", "")
        time_str = data.get("time", "")
        lat = data.get("lat")
        lon = data.get("lon")
        similarity = None
        photo_id = data.get("id", img_path)
    else:
        img_path = data.get("path", "")
        filename = data.get("filename", "")
        description = data.get("description", "")
        brands = data.get("brands", [])
        food = data.get("food", [])
        landmarks = data.get("landmarks", [])
        tags = data.get("tags", [])
        scene_type = data.get("scene_type", "")
        time_of_day = data.get("time_of_day", "")
        date = data.get("date", "")
        time_str = data.get("time", "")
        lat = data.get("lat")
        lon = data.get("lon")
        similarity = data.get("similarity")
        photo_id = data.get("id", img_path)

    # Image
    if os.path.exists(img_path):
        try:
            img = Image.open(img_path)
            st.image(img, use_container_width=True)
        except Exception:
            st.markdown('<div class="empty-state"><p>無法載入</p></div>', unsafe_allow_html=True)

    # Filename
    st.markdown(f'<div class="photo-filename">{filename}</div>', unsafe_allow_html=True)

    # Similarity
    if show_similarity and similarity is not None:
        sim_pct = int(similarity * 100)
        sim_class = "sim-high" if sim_pct >= 70 else ("sim-mid" if sim_pct >= 40 else "sim-low")
        st.markdown(f'<span class="similarity-badge {sim_class}">✦ {sim_pct}% 相符</span>', unsafe_allow_html=True)

    # Date
    if date:
        st.markdown(f'<div class="date-badge">◷ {date}  {time_str}</div>', unsafe_allow_html=True)

    # Description
    if description:
        st.markdown(f'<div class="photo-desc">{description[:100]}</div>', unsafe_allow_html=True)

    # Chips (compact)
    chips_html = ""
    if scene_type and scene_type != "unknown":
        chips_html += f'<span class="scene-chip">{scene_type}</span>'
    for b in brands[:2]:
        chips_html += f'<span class="brand-chip">{b}</span>'
    for f_item in food[:2]:
        chips_html += f'<span class="food-chip">{f_item}</span>'
    for t in tags[:3]:
        chips_html += f'<span class="tag-chip">{t}</span>'
    if chips_html:
        st.markdown(chips_html, unsafe_allow_html=True)

    # ─── Feature 7: Detail expander ───
    if show_detail:
        detail_key = f"detail_{card_key}" if card_key else f"detail_{photo_id}"
        with st.expander("查看詳情", expanded=False):
            st.markdown('<div class="detail-box">', unsafe_allow_html=True)

            if description:
                st.markdown(f'<div class="detail-section-title">完整描述</div><div class="detail-value">{description}</div>', unsafe_allow_html=True)

            if brands:
                st.markdown(f'<div class="detail-section-title">品牌</div>', unsafe_allow_html=True)
                st.markdown(" ".join(f'<span class="brand-chip">{b}</span>' for b in brands), unsafe_allow_html=True)

            if food:
                st.markdown(f'<div class="detail-section-title">食物</div>', unsafe_allow_html=True)
                st.markdown(" ".join(f'<span class="food-chip">{f_item}</span>' for f_item in food), unsafe_allow_html=True)

            if landmarks:
                st.markdown(f'<div class="detail-section-title">地標</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="detail-value">{", ".join(landmarks)}</div>', unsafe_allow_html=True)

            if tags:
                st.markdown(f'<div class="detail-section-title">所有標籤</div>', unsafe_allow_html=True)
                st.markdown(" ".join(f'<span class="tag-chip">{t}</span>' for t in tags), unsafe_allow_html=True)

            info_parts = []
            if scene_type: info_parts.append(f"場景: {scene_type}")
            if time_of_day: info_parts.append(f"時段: {time_of_day}")
            if date: info_parts.append(f"日期: {date} {time_str}")
            if lat and lon: info_parts.append(f"GPS: {lat}, {lon}")
            if info_parts:
                st.markdown(f'<div class="detail-section-title">資訊</div><div class="detail-value">{" | ".join(info_parts)}</div>', unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

    # ─── Feature 8: Delete button ───
    if show_delete:
        del_key = f"del_{card_key}" if card_key else f"del_{photo_id}"
        if st.button("🗑 移除", key=del_key, type="secondary"):
            if delete_photo(photo_id):
                st.success("已移除")
                st.rerun()
            else:
                st.error("移除失敗")

    st.markdown("---")


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab_search, tab_image_search, tab_browse, tab_timeline, tab_map = st.tabs([
    "搜尋照片", "以圖搜圖", "瀏覽全部", "時間軸", "地圖"
])


# ─── TAB 1: Text Search + AI Answer ───
with tab_search:
    query = st.text_input(
        "搜尋照片",
        placeholder="試試看：京都的照片、什麼時候吃過壽司、海邊的風景...",
        label_visibility="collapsed",
    )

    st.markdown("""
    <div class="search-suggestions">
        <span class="search-pill">京都旅遊</span>
        <span class="search-pill">咖啡</span>
        <span class="search-pill">海邊風景</span>
        <span class="search-pill">夜景</span>
        <span class="search-pill">美食</span>
        <span class="search-pill">山景</span>
    </div>
    """, unsafe_allow_html=True)

    col_spacer, col_topk = st.columns([5, 1])
    with col_topk:
        top_k = st.number_input("數量", min_value=1, max_value=50, value=10, label_visibility="collapsed")

    if query:
        if not config.GOOGLE_API_KEY:
            st.error("請先在左側設定 Google API Key")
        else:
            with st.spinner("搜尋中..."):
                try:
                    search_result = search_photos(query, top_k=top_k)
                except Exception as e:
                    st.error(f"搜尋錯誤: {e}")
                    search_result = None

            if search_result:
                results = search_result["results"]
                parsed = search_result["parsed"]

                with st.expander("查詢解析", expanded=False):
                    st.json(parsed)

                if not results:
                    st.markdown('<div class="empty-state"><div class="icon">✦</div><p>沒有找到符合的照片，試試其他關鍵字？</p></div>', unsafe_allow_html=True)
                else:
                    # ─── Feature 4: AI Answer ───
                    with st.spinner("AI 思考中..."):
                        try:
                            ai_answer = generate_ai_answer(query, results)
                            st.markdown(
                                f'<div class="ai-answer"><div class="ai-answer-label">✦ AI 回答</div>{ai_answer}</div>',
                                unsafe_allow_html=True,
                            )
                        except Exception:
                            pass  # Silently skip if rate limited

                    # Date summary
                    if parsed.get("wants_date_info") and results:
                        dates = sorted(set(r["date"] for r in results if r.get("date")))
                        if dates:
                            st.markdown(f'<div class="date-summary">◷ 找到相關照片的日期：<strong>{", ".join(dates)}</strong></div>', unsafe_allow_html=True)

                    # Filter chips
                    filter_parts = []
                    if parsed.get("brand_filter"):
                        filter_parts.append(f'<span class="brand-chip">{parsed["brand_filter"]}</span>')
                    if parsed.get("food_filter"):
                        filter_parts.append(f'<span class="food-chip">{parsed["food_filter"]}</span>')
                    if parsed.get("scene_filter"):
                        filter_parts.append(f'<span class="scene-chip">{parsed["scene_filter"]}</span>')
                    tf = parsed.get("time_filter") or {}
                    if tf.get("time_of_day"):
                        filter_parts.append(f'<span class="tag-chip">{tf["time_of_day"]}</span>')
                    if filter_parts:
                        st.markdown(f'<div class="filter-row"><span class="filter-label">篩選條件</span>{" ".join(filter_parts)}</div>', unsafe_allow_html=True)

                    st.markdown(f'<div class="section-header">找到 <span>{len(results)}</span> 張相關照片</div>', unsafe_allow_html=True)

                    cols_per_row = 3
                    for row_start in range(0, len(results), cols_per_row):
                        cols = st.columns(cols_per_row)
                        for col_idx, result in enumerate(results[row_start:row_start + cols_per_row]):
                            with cols[col_idx]:
                                render_photo_card(result, show_similarity=True, show_delete=True, card_key=f"search_{row_start}_{col_idx}")


# ─── TAB 2: Image Search (Feature 1) ───
with tab_image_search:
    st.markdown("""
    <div style="text-align:center; margin: 1rem 0;">
        <p style="font-family: 'DM Sans', sans-serif; color: #8C8478; font-size: 0.95rem;">
            上傳一張照片，找到你相簿中相似的照片
        </p>
    </div>
    """, unsafe_allow_html=True)

    query_image = st.file_uploader(
        "上傳查詢圖片",
        type=["jpg", "jpeg", "png"],
        key="image_search_upload",
        label_visibility="collapsed",
    )

    if query_image:
        col_preview, col_results = st.columns([1, 3])

        with col_preview:
            st.markdown('<div class="section-header">查詢圖片</div>', unsafe_allow_html=True)
            preview_img = Image.open(query_image)
            st.image(preview_img, use_container_width=True)

        with col_results:
            if not config.GOOGLE_API_KEY:
                st.error("請先設定 Google API Key")
            else:
                # Save to temp file
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(query_image.getbuffer())
                    tmp_path = tmp.name

                with st.spinner("分析圖片並搜尋中..."):
                    try:
                        img_results = search_by_image(tmp_path, top_k=6)
                    except Exception as e:
                        st.error(f"搜尋錯誤: {e}")
                        img_results = None
                    finally:
                        os.unlink(tmp_path)

                if img_results and img_results.get("results"):
                    # Show what AI sees in the query image
                    qv = img_results.get("query_vision", {})
                    if qv.get("description"):
                        st.markdown(f'<div class="ai-answer"><div class="ai-answer-label">✦ AI 辨識結果</div>{qv["description"]}</div>', unsafe_allow_html=True)

                    st.markdown(f'<div class="section-header">找到 <span>{len(img_results["results"])}</span> 張相似照片</div>', unsafe_allow_html=True)

                    img_cols_per_row = 3
                    for row_start in range(0, len(img_results["results"]), img_cols_per_row):
                        cols = st.columns(img_cols_per_row)
                        for col_idx, result in enumerate(img_results["results"][row_start:row_start + img_cols_per_row]):
                            with cols[col_idx]:
                                render_photo_card(result, show_similarity=True, card_key=f"imgsearch_{row_start}_{col_idx}")
                elif img_results:
                    st.markdown('<div class="empty-state"><div class="icon">✦</div><p>沒有找到相似的照片</p></div>', unsafe_allow_html=True)


# ─── TAB 3: Browse All + Category Filter (Feature 2) ───
with tab_browse:
    try:
        browse_collection = get_chroma_collection()
        all_data = browse_collection.get(include=["metadatas"])
        total = len(all_data["ids"])
    except Exception:
        all_data = None
        total = 0

    if total == 0:
        st.markdown('<div class="empty-state"><div class="icon">✦</div><p>目前沒有照片，請在側邊欄匯入照片並索引</p></div>', unsafe_allow_html=True)
    else:
        # Scene type stats
        scenes = {}
        for meta in all_data["metadatas"]:
            s = meta.get("scene_type", "other")
            scenes[s] = scenes.get(s, 0) + 1

        # ─── Feature 2: Category filter ───
        scene_options = ["全部"] + sorted(scenes.keys(), key=lambda x: -scenes[x])
        selected_scene = st.radio(
            "分類篩選",
            scene_options,
            horizontal=True,
            label_visibility="collapsed",
        )

        # Filter photos
        filtered_indices = []
        for idx, meta in enumerate(all_data["metadatas"]):
            if selected_scene == "全部" or meta.get("scene_type", "other") == selected_scene:
                filtered_indices.append(idx)

        filtered_total = len(filtered_indices)
        st.markdown(
            f'<div class="section-header">{"全部" if selected_scene == "全部" else selected_scene} 照片 <span class="photo-count">{filtered_total} 張</span></div>',
            unsafe_allow_html=True,
        )

        cols_per_row = 4
        for row_start in range(0, filtered_total, cols_per_row):
            cols = st.columns(cols_per_row)
            for col_idx in range(cols_per_row):
                list_idx = row_start + col_idx
                if list_idx >= filtered_total:
                    break
                real_idx = filtered_indices[list_idx]
                meta = all_data["metadatas"][real_idx]
                meta["id"] = all_data["ids"][real_idx]
                with cols[col_idx]:
                    render_photo_card(meta, show_delete=True, card_key=f"browse_{real_idx}")


# ─── TAB 4: Timeline (Feature 3) ───
with tab_timeline:
    photos = get_all_photos_sorted_by_date()

    if not photos:
        st.markdown('<div class="empty-state"><div class="icon">✦</div><p>目前沒有照片</p></div>', unsafe_allow_html=True)
    else:
        # Group by date
        current_date = None
        date_photos = []
        groups = []

        for p in photos:
            d = p.get("date", "")
            if d != current_date:
                if date_photos:
                    groups.append((current_date, date_photos))
                current_date = d
                date_photos = [p]
            else:
                date_photos.append(p)
        if date_photos:
            groups.append((current_date, date_photos))

        for date_label, group_photos in groups:
            if date_label:
                st.markdown(f'<div class="timeline-date">📅 {date_label}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="timeline-undated">📷 未標記日期</div>', unsafe_allow_html=True)

            cols_per_row = 4
            for row_start in range(0, len(group_photos), cols_per_row):
                cols = st.columns(cols_per_row)
                for col_idx in range(cols_per_row):
                    idx = row_start + col_idx
                    if idx >= len(group_photos):
                        break
                    p = group_photos[idx]
                    with cols[col_idx]:
                        render_photo_card(p, show_detail=True, card_key=f"timeline_{date_label}_{idx}")


# ─── TAB 5: Map (Feature 5) ───
with tab_map:
    try:
        map_collection = get_chroma_collection()
        map_data = map_collection.get(include=["metadatas"])
    except Exception:
        map_data = None

    if map_data:
        # Collect photos with GPS
        map_points = []
        for doc_id, meta in zip(map_data["ids"], map_data["metadatas"]):
            lat = meta.get("lat")
            lon = meta.get("lon")
            if lat is not None and lon is not None:
                map_points.append({
                    "lat": lat,
                    "lon": lon,
                    "filename": meta.get("filename", ""),
                    "description": meta.get("description", "")[:50],
                    "date": meta.get("date", ""),
                })

        if map_points:
            import pandas as pd
            df = pd.DataFrame(map_points)

            st.markdown(
                f'<div class="section-header">有 GPS 座標的照片 <span class="photo-count">{len(map_points)} 張</span></div>',
                unsafe_allow_html=True,
            )

            st.map(df, latitude="lat", longitude="lon", size=20)

            # Photo list below map
            for mp in map_points:
                st.markdown(
                    f'<div class="date-badge">📍 {mp["filename"]} — {mp["date"]} — {mp["description"]}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">🗺️</div>
                <p>目前沒有包含 GPS 座標的照片<br>拍照時開啟定位功能，或匯入有 EXIF GPS 資訊的照片</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty-state"><div class="icon">✦</div><p>目前沒有照片</p></div>', unsafe_allow_html=True)
