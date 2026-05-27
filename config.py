"""Configuration for the Image RAG system."""

import os

# Google GenAI API key - set via environment variable
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

# Models (all free tier - use different models to avoid sharing rate limits)
VISION_MODEL = "gemini-2.5-flash"
QUERY_MODEL = "gemini-2.0-flash-lite"  # Lighter model for query parsing, separate rate limit
EMBEDDING_MODEL = "gemini-embedding-001"

# ChromaDB
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
CHROMA_COLLECTION_NAME = "photos"

# Search
DEFAULT_TOP_K = 20
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Vision analysis prompt
VISION_PROMPT = """Analyze this photo in detail. Return a JSON object with these fields:
{
  "description": "A detailed 2-3 sentence description of the scene, including setting, atmosphere, lighting, and key subjects",
  "brands": ["list of any visible brand names, logos, or store signs - be specific, e.g. McDonald's, Starbucks, Nike"],
  "food": ["list of any food or drinks visible, be specific about type"],
  "landmarks": ["list of any recognizable landmarks, temples, buildings, or notable locations"],
  "location_clues": ["any text, signs, or visual clues that hint at the geographic location or country"],
  "scene_type": "one of: food, landscape, cityscape, indoor, portrait, street, nature, beach, night, shopping, transport, other",
  "time_of_day": "one of: morning, afternoon, evening, night, unknown (based on lighting/shadows in the image)",
  "weather": "one of: sunny, cloudy, rainy, snowy, indoor, unknown",
  "tags": ["10-15 descriptive tags covering objects, colors, mood, activities, and setting"]
}

Be thorough with brand detection - check packaging, cups, bags, signs, and logos carefully.
Return ONLY valid JSON, no markdown formatting."""
