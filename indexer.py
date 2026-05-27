"""Image indexing module: EXIF extraction, vision analysis, embedding, and ChromaDB storage."""

import base64
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import chromadb
import piexif
from google import genai
from PIL import Image

import config


def get_genai_client():
    """Get Google GenAI client."""
    return genai.Client(api_key=config.GOOGLE_API_KEY)


def get_chroma_collection():
    """Get or create the ChromaDB collection."""
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def extract_exif(image_path: str) -> dict:
    """Extract EXIF data (date, GPS) from an image file."""
    result = {"date": None, "time": None, "datetime": None, "lat": None, "lon": None}

    try:
        exif_dict = piexif.load(image_path)
    except Exception:
        return result

    # Extract datetime
    exif_ifd = exif_dict.get("Exif", {})
    zeroth_ifd = exif_dict.get("0th", {})

    date_tag = (
        exif_ifd.get(piexif.ExifIFD.DateTimeOriginal)
        or exif_ifd.get(piexif.ExifIFD.DateTimeDigitized)
        or zeroth_ifd.get(piexif.ImageIFD.DateTime)
    )

    if date_tag:
        try:
            date_str = date_tag.decode("utf-8") if isinstance(date_tag, bytes) else date_tag
            dt = datetime.strptime(date_str, "%Y:%m:%d %H:%M:%S")
            result["date"] = dt.strftime("%Y-%m-%d")
            result["time"] = dt.strftime("%H:%M:%S")
            result["datetime"] = dt.isoformat()
            result["hour"] = dt.hour
        except (ValueError, AttributeError):
            pass

    # Extract GPS
    gps_ifd = exif_dict.get("GPS", {})
    if gps_ifd:
        try:
            lat = _gps_to_decimal(
                gps_ifd.get(piexif.GPSIFD.GPSLatitude),
                gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef),
            )
            lon = _gps_to_decimal(
                gps_ifd.get(piexif.GPSIFD.GPSLongitude),
                gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef),
            )
            if lat is not None and lon is not None:
                result["lat"] = round(lat, 6)
                result["lon"] = round(lon, 6)
        except Exception:
            pass

    return result


def _gps_to_decimal(dms, ref):
    """Convert GPS DMS (degrees, minutes, seconds) to decimal."""
    if not dms or not ref:
        return None
    ref = ref.decode("utf-8") if isinstance(ref, bytes) else ref
    degrees = dms[0][0] / dms[0][1]
    minutes = dms[1][0] / dms[1][1]
    seconds = dms[2][0] / dms[2][1]
    decimal = degrees + minutes / 60 + seconds / 3600
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def analyze_image_with_vision(client, image_path: str, max_retries: int = 3) -> dict:
    """Use Gemini Vision to analyze image content, with retry on transient errors."""
    img = Image.open(image_path)
    # Resize if too large to save tokens
    max_dim = 1024
    if max(img.size) > max_dim:
        ratio = max_dim / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=config.VISION_MODEL,
                contents=[img, config.VISION_PROMPT],
            )
            break
        except Exception as e:
            if attempt < max_retries - 1 and ("503" in str(e) or "UNAVAILABLE" in str(e) or "429" in str(e)):
                time.sleep(10 * (attempt + 1))
                continue
            raise

    try:
        text = response.text.strip()
        # Remove markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError):
        return {
            "description": response.text if response.text else "Unable to analyze",
            "brands": [], "food": [], "landmarks": [], "location_clues": [],
            "scene_type": "unknown", "time_of_day": "unknown", "weather": "unknown",
            "tags": [],
        }


def generate_embedding(client, text: str) -> list[float]:
    """Generate text embedding using Gemini."""
    response = client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=text,
    )
    return response.embeddings[0].values


def build_embedding_text(vision_data: dict, exif_data: dict) -> str:
    """Combine vision analysis and EXIF into a rich text for embedding."""
    parts = []

    if vision_data.get("description"):
        parts.append(vision_data["description"])

    if vision_data.get("brands"):
        parts.append(f"Brands: {', '.join(vision_data['brands'])}")

    if vision_data.get("food"):
        parts.append(f"Food: {', '.join(vision_data['food'])}")

    if vision_data.get("landmarks"):
        parts.append(f"Landmarks: {', '.join(vision_data['landmarks'])}")

    if vision_data.get("location_clues"):
        parts.append(f"Location clues: {', '.join(vision_data['location_clues'])}")

    if vision_data.get("scene_type"):
        parts.append(f"Scene: {vision_data['scene_type']}")

    if vision_data.get("time_of_day"):
        parts.append(f"Time of day: {vision_data['time_of_day']}")

    if vision_data.get("tags"):
        parts.append(f"Tags: {', '.join(vision_data['tags'])}")

    if exif_data.get("date"):
        parts.append(f"Date taken: {exif_data['date']}")

    return ". ".join(parts)


def index_single_image(client, collection, image_path: str, progress_callback=None) -> dict:
    """Index a single image: extract EXIF, analyze with vision, embed, store."""
    abs_path = os.path.abspath(image_path)
    doc_id = abs_path  # Use absolute path as unique ID

    # Check if already indexed
    existing = collection.get(ids=[doc_id])
    if existing and existing["ids"]:
        return {"status": "skipped", "path": abs_path}

    # Step 1: EXIF
    exif_data = extract_exif(abs_path)

    # Step 2: Vision analysis
    vision_data = analyze_image_with_vision(client, abs_path)

    # Step 3: Build embedding text and generate embedding
    embed_text = build_embedding_text(vision_data, exif_data)
    embedding = generate_embedding(client, embed_text)

    # Step 4: Prepare metadata for ChromaDB (must be flat: str, int, float, bool)
    metadata = {
        "path": abs_path,
        "filename": os.path.basename(abs_path),
        "description": vision_data.get("description", ""),
        "brands": json.dumps(vision_data.get("brands", []), ensure_ascii=False),
        "food": json.dumps(vision_data.get("food", []), ensure_ascii=False),
        "landmarks": json.dumps(vision_data.get("landmarks", []), ensure_ascii=False),
        "location_clues": json.dumps(vision_data.get("location_clues", []), ensure_ascii=False),
        "scene_type": vision_data.get("scene_type", "unknown"),
        "time_of_day": vision_data.get("time_of_day", "unknown"),
        "weather": vision_data.get("weather", "unknown"),
        "tags": json.dumps(vision_data.get("tags", []), ensure_ascii=False),
    }

    # Add EXIF fields
    if exif_data.get("date"):
        metadata["date"] = exif_data["date"]
    if exif_data.get("time"):
        metadata["time"] = exif_data["time"]
    if exif_data.get("datetime"):
        metadata["datetime"] = exif_data["datetime"]
    if exif_data.get("hour") is not None:
        metadata["hour"] = exif_data["hour"]
    if exif_data.get("lat") is not None:
        metadata["lat"] = exif_data["lat"]
    if exif_data.get("lon") is not None:
        metadata["lon"] = exif_data["lon"]

    # Step 5: Store in ChromaDB
    collection.add(
        ids=[doc_id],
        embeddings=[embedding],
        metadatas=[metadata],
        documents=[embed_text],
    )

    return {"status": "indexed", "path": abs_path, "vision": vision_data, "exif": exif_data}


def index_directory(directory: str, progress_callback=None) -> list[dict]:
    """Index all supported images in a directory."""
    client = get_genai_client()
    collection = get_chroma_collection()

    image_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in config.SUPPORTED_EXTENSIONS:
                image_files.append(os.path.join(root, f))

    image_files.sort()
    results = []

    for i, img_path in enumerate(image_files):
        if progress_callback:
            progress_callback(i, len(image_files), img_path)

        try:
            result = index_single_image(client, collection, img_path)
            results.append(result)
        except Exception as e:
            results.append({"status": "error", "path": img_path, "error": str(e)})

        # Rate limiting for free tier (15 RPM for Gemini)
        if result.get("status") == "indexed":
            time.sleep(4)

    return results
