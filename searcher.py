"""Search module: local NLU query parsing + embedding-based hybrid search."""

import json
import re
import time as _time

from google import genai

import config
from indexer import get_chroma_collection, get_genai_client


# ── Local query parser (no LLM needed, saves API quota) ──

TIME_PATTERNS = {
    "morning": {"time_of_day": "morning", "hour_min": 6, "hour_max": 12},
    "早上": {"time_of_day": "morning", "hour_min": 6, "hour_max": 12},
    "上午": {"time_of_day": "morning", "hour_min": 6, "hour_max": 12},
    "afternoon": {"time_of_day": "afternoon", "hour_min": 12, "hour_max": 18},
    "下午": {"time_of_day": "afternoon", "hour_min": 12, "hour_max": 18},
    "evening": {"time_of_day": "evening", "hour_min": 16, "hour_max": 20},
    "傍晚": {"time_of_day": "evening", "hour_min": 16, "hour_max": 20},
    "黃昏": {"time_of_day": "evening", "hour_min": 16, "hour_max": 20},
    "night": {"time_of_day": "night", "hour_min": 18, "hour_max": 23},
    "晚上": {"time_of_day": "night", "hour_min": 18, "hour_max": 23},
    "夜晚": {"time_of_day": "night", "hour_min": 18, "hour_max": 23},
    "夜景": {"time_of_day": "night", "hour_min": 18, "hour_max": 23},
}

BRAND_KEYWORDS = [
    "麥當勞", "mcdonald", "星巴克", "starbucks", "nike", "adidas", "apple",
    "7-eleven", "全家", "familymart", "uniqlo", "h&m", "zara", "ikea",
    "costco", "subway", "kfc", "肯德基", "burger king", "漢堡王",
    "sega", "laox", "muji", "無印良品", "daiso", "大創",
]

FOOD_KEYWORDS = [
    "漢堡", "burger", "薯條", "fries", "披薩", "pizza", "壽司", "sushi",
    "拉麵", "ramen", "咖啡", "coffee", "奶茶", "bubble tea", "蛋糕", "cake",
    "甜點", "dessert", "冰淇淋", "ice cream", "早餐", "breakfast",
    "午餐", "lunch", "晚餐", "dinner", "小吃", "snack", "飯", "rice",
    "麵", "noodle", "茶", "tea", "啤酒", "beer", "牛排", "steak",
]

SCENE_KEYWORDS = {
    "海邊": "beach", "beach": "beach", "沙灘": "beach",
    "山": "nature", "mountain": "nature", "森林": "nature", "forest": "nature",
    "城市": "cityscape", "city": "cityscape", "街": "street", "street": "street",
    "夜景": "night", "night": "night",
    "室內": "indoor", "indoor": "indoor",
    "風景": "landscape", "landscape": "landscape", "scenery": "landscape",
    "食物": "food", "food": "food", "美食": "food", "吃": "food",
    "購物": "shopping", "shopping": "shopping",
    "人像": "portrait", "portrait": "portrait", "selfie": "portrait",
}

WHEN_PATTERNS = ["什麼時候", "哪一天", "哪幾天", "幾號", "when", "what date", "which day"]
WHERE_PATTERNS = ["哪裡", "在哪", "where", "什麼地方", "location"]


def parse_query_local(query: str) -> dict:
    """Parse query using local rules — no API call needed."""
    q_lower = query.lower()

    # Time filter
    time_filter = {}
    for keyword, tf in TIME_PATTERNS.items():
        if keyword in q_lower:
            time_filter = tf
            break

    # Brand filter
    brand_filter = None
    for brand in BRAND_KEYWORDS:
        if brand.lower() in q_lower:
            brand_filter = brand
            break

    # Food filter
    food_filter = None
    for food in FOOD_KEYWORDS:
        if food.lower() in q_lower:
            food_filter = food
            break

    # Scene filter
    scene_filter = None
    for keyword, scene in SCENE_KEYWORDS.items():
        if keyword in q_lower:
            scene_filter = scene
            break

    # Wants date/location info
    wants_date = any(p in q_lower for p in WHEN_PATTERNS)
    wants_location = any(p in q_lower for p in WHERE_PATTERNS)

    return {
        "search_text": query,  # Pass original query directly to embedding
        "time_filter": time_filter,
        "brand_filter": brand_filter,
        "food_filter": food_filter,
        "scene_filter": scene_filter,
        "wants_date_info": wants_date,
        "wants_location_info": wants_location,
    }


def build_where_filter(parsed: dict) -> dict | None:
    """Build ChromaDB where filter from parsed query."""
    conditions = []

    time_filter = parsed.get("time_filter") or {}
    hour_min = time_filter.get("hour_min")
    hour_max = time_filter.get("hour_max")
    if hour_min is not None and hour_max is not None:
        conditions.append({"hour": {"$gte": hour_min}})
        conditions.append({"hour": {"$lte": hour_max}})

    scene = parsed.get("scene_filter")
    if scene:
        conditions.append({"scene_type": {"$eq": scene}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_photos(query: str, top_k: int = None) -> dict:
    """Main search function: local parse → embedding → hybrid search."""
    if top_k is None:
        top_k = config.DEFAULT_TOP_K

    client = get_genai_client()
    collection = get_chroma_collection()

    if collection.count() == 0:
        return {"query": query, "parsed": {}, "results": []}

    # Step 1: Parse query locally (no API call)
    parsed = parse_query_local(query)

    # Step 2: Generate query embedding (only API call needed)
    search_text = parsed.get("search_text", query)
    for attempt in range(3):
        try:
            query_embedding = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=search_text,
            ).embeddings[0].values
            break
        except Exception as e:
            if attempt < 2 and ("429" in str(e) or "503" in str(e)):
                _time.sleep(10 * (attempt + 1))
                continue
            raise

    # Step 3: Build metadata filter
    where_filter = build_where_filter(parsed)

    # Step 4: Query ChromaDB
    n_results = min(top_k * 2, collection.count())
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["metadatas", "documents", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    try:
        results = collection.query(**query_kwargs)
    except Exception:
        query_kwargs.pop("where", None)
        results = collection.query(**query_kwargs)

    # Fallback: if filtered search returns empty, retry without filter
    if where_filter and (not results or not results["ids"] or not results["ids"][0]):
        query_kwargs.pop("where", None)
        query_kwargs["n_results"] = n_results
        results = collection.query(**query_kwargs)

    if not results or not results["ids"] or not results["ids"][0]:
        return {"query": query, "parsed": parsed, "results": []}

    # Step 5: Post-process — apply text-based filters for brands/food
    processed = []
    for i, doc_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        similarity = 1 - distance / 2

        # Brand boost/penalize
        brand_filter = parsed.get("brand_filter")
        if brand_filter:
            searchable = (
                meta.get("brands", "[]") + meta.get("description", "") + meta.get("tags", "[]")
            ).lower()
            if brand_filter.lower() in searchable:
                similarity = min(similarity * 1.5, 1.0)  # Boost matches
            else:
                similarity *= 0.3

        # Food boost/penalize
        food_filter = parsed.get("food_filter")
        if food_filter:
            searchable = (
                meta.get("food", "[]") + meta.get("description", "") + meta.get("tags", "[]")
            ).lower()
            if food_filter.lower() in searchable:
                similarity = min(similarity * 1.3, 1.0)
            else:
                similarity *= 0.5

        processed.append({
            "id": doc_id,
            "path": meta.get("path", ""),
            "filename": meta.get("filename", ""),
            "description": meta.get("description", ""),
            "brands": json.loads(meta.get("brands", "[]")),
            "food": json.loads(meta.get("food", "[]")),
            "landmarks": json.loads(meta.get("landmarks", "[]")),
            "tags": json.loads(meta.get("tags", "[]")),
            "scene_type": meta.get("scene_type", ""),
            "time_of_day": meta.get("time_of_day", ""),
            "date": meta.get("date", ""),
            "time": meta.get("time", ""),
            "datetime": meta.get("datetime", ""),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "similarity": round(similarity, 4),
        })

    processed.sort(key=lambda x: x["similarity"], reverse=True)

    return {
        "query": query,
        "parsed": parsed,
        "results": processed[:top_k],
    }


def search_by_image(image_path: str, top_k: int = None) -> dict:
    """Search for similar photos using an uploaded image."""
    if top_k is None:
        top_k = config.DEFAULT_TOP_K

    from indexer import analyze_image_with_vision, build_embedding_text, generate_embedding

    client = get_genai_client()
    collection = get_chroma_collection()

    if collection.count() == 0:
        return {"results": []}

    # Analyze the query image and build embedding text
    vision_data = analyze_image_with_vision(client, image_path)
    exif_data = {"date": None, "time": None, "datetime": None, "lat": None, "lon": None}
    embed_text = build_embedding_text(vision_data, exif_data)
    query_embedding = generate_embedding(client, embed_text)

    n_results = min(top_k, collection.count())
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["metadatas", "documents", "distances"],
    )

    if not results or not results["ids"] or not results["ids"][0]:
        return {"results": [], "query_vision": vision_data}

    processed = []
    for i, doc_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        similarity = 1 - distance / 2

        processed.append({
            "id": doc_id,
            "path": meta.get("path", ""),
            "filename": meta.get("filename", ""),
            "description": meta.get("description", ""),
            "brands": json.loads(meta.get("brands", "[]")),
            "food": json.loads(meta.get("food", "[]")),
            "landmarks": json.loads(meta.get("landmarks", "[]")),
            "tags": json.loads(meta.get("tags", "[]")),
            "scene_type": meta.get("scene_type", ""),
            "time_of_day": meta.get("time_of_day", ""),
            "date": meta.get("date", ""),
            "time": meta.get("time", ""),
            "datetime": meta.get("datetime", ""),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "similarity": round(similarity, 4),
        })

    processed.sort(key=lambda x: x["similarity"], reverse=True)
    return {"results": processed, "query_vision": vision_data}


def generate_ai_answer(query: str, results: list) -> str:
    """Generate a natural language answer based on search results."""
    if not results:
        return "沒有找到相關的照片。"

    client = get_genai_client()

    # Build context from results
    context_parts = []
    for i, r in enumerate(results[:5]):
        parts = [f"照片 {i+1}: {r.get('filename', '')}"]
        if r.get("date"):
            parts.append(f"拍攝日期: {r['date']}")
        if r.get("time"):
            parts.append(f"拍攝時間: {r['time']}")
        if r.get("description"):
            parts.append(f"描述: {r['description'][:100]}")
        if r.get("brands"):
            parts.append(f"品牌: {', '.join(r['brands'])}")
        if r.get("landmarks"):
            parts.append(f"地標: {', '.join(r['landmarks'])}")
        if r.get("lat") and r.get("lon"):
            parts.append(f"GPS: {r['lat']}, {r['lon']}")
        context_parts.append(" | ".join(parts))

    context = "\n".join(context_parts)

    prompt = f"""你是一個個人照片助理。根據使用者的問題和搜尋到的照片資訊，用親切自然的中文回答。
回答要簡潔（2-3 句），如果有日期就要提到日期，如果有地點就要提到地點。

使用者問題：{query}

搜尋到的照片資訊：
{context}

請直接回答："""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=config.QUERY_MODEL,
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            if attempt < 2 and ("429" in str(e) or "503" in str(e)):
                _time.sleep(10 * (attempt + 1))
                continue
            return "（AI 回答暫時無法使用，請稍後再試）"


def delete_photo(photo_id: str) -> bool:
    """Delete a single photo from the index."""
    collection = get_chroma_collection()
    try:
        collection.delete(ids=[photo_id])
        return True
    except Exception:
        return False


def get_all_photos_sorted_by_date() -> list[dict]:
    """Get all photos sorted by date for timeline view."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    all_data = collection.get(include=["metadatas"])
    photos = []
    for doc_id, meta in zip(all_data["ids"], all_data["metadatas"]):
        photos.append({
            "id": doc_id,
            "path": meta.get("path", ""),
            "filename": meta.get("filename", ""),
            "description": meta.get("description", ""),
            "brands": json.loads(meta.get("brands", "[]")),
            "food": json.loads(meta.get("food", "[]")),
            "landmarks": json.loads(meta.get("landmarks", "[]")),
            "tags": json.loads(meta.get("tags", "[]")),
            "scene_type": meta.get("scene_type", ""),
            "time_of_day": meta.get("time_of_day", ""),
            "date": meta.get("date", ""),
            "time": meta.get("time", ""),
            "datetime": meta.get("datetime", ""),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
        })

    # Sort: photos with dates first (newest first), then undated
    dated = [p for p in photos if p.get("date")]
    undated = [p for p in photos if not p.get("date")]
    dated.sort(key=lambda x: x["date"], reverse=True)
    return dated + undated
