"""Single source of truth for paths, model IDs, weights, and vocabularies."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"
QDRANT_PATH = DATA / "qdrant"
CACHE = DATA / "cache"
OUTPUTS = ROOT / "outputs"

FASHIONPEDIA_ZIP = RAW / "val_test2020.zip"
FASHIONPEDIA_ANN = RAW / "instances_attributes_val2020.json"

# Models
FASHION_CLIP_ID = "patrickjohncyh/fashion-clip"
VANILLA_CLIP_ID = "openai/clip-vit-base-patch32"
SEGFORMER_ID = "sayeed99/segformer-b3-fashion"  # hyphens: the underscore variant is a different model
EMBED_DIM = 512

# OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PARSER_MODEL = "google/gemini-2.5-flash-lite"
CAPTION_MODEL = "google/gemini-2.5-flash"

# Retrieval
RECALL_K = 100  # Stage 1 candidates. Fixed: this is what bounds Stage 2 cost at any corpus size.
DEFAULT_TOP_K = 5

# Stage 2 scoring weights. Chosen once; never tuned per query.
W_RECALL = 0.30
W_BINDING = 0.45
W_SCENE = 0.15
W_FORMALITY = 0.10

MIN_REGION_AREA_FRAC = 0.005  # ignore specks
COLOR_PURITY_MIN = 0.35       # below this the region is treated as color-agnostic

SCENE_LABELS = ["an office interior", "an urban street", "a park", "a home interior",
                "a studio backdrop", "a runway"]
SCENE_NAMES = ["office", "street", "park", "home", "studio", "runway"]

FORMALITY_PROMPTS = ("formal professional business attire", "casual relaxed everyday clothing")

OPENVERSE_API = "https://api.openverse.org/v1/images/"
OPENVERSE_LICENSES = "cc0,by"
CONTEXT_QUERIES = {
    "office": ["people working modern office", "business meeting office interior",
               "person at desk office"],
    "street": ["person walking city street", "people urban street fashion",
               "pedestrian crossing street city"],
    "park": ["person sitting park bench", "people walking in park",
             "friends picnic park outdoors"],
    "home": ["person relaxing at home living room", "people at home kitchen",
             "person reading sofa home"],
}
CONTEXT_TARGET_PER_BUCKET = 75
