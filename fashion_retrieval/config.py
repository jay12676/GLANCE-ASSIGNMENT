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
# Queries are deliberately people-first ("man", "woman", "portrait"), not
# place-first. Place-first phrasing returned empty rooms: "person relaxing at
# home living room" filled the home bucket with real-estate listings -- 57 of
# 75 images from one seller, 0 of 8 sampled containing a person. Openverse
# ranks on tags, and a photo of a sofa is tagged "home" far more strongly than
# a photo of someone sitting on one.
CONTEXT_QUERIES = {
    "office": ["man woman working office desk", "business people meeting office",
               "woman office worker portrait", "man in suit office interior",
               "colleagues talking office"],
    "street": ["man walking city street", "woman street style fashion",
               "people crossing street city", "pedestrians sidewalk urban",
               "street photography people city"],
    "park": ["man woman sitting park bench", "people walking park path",
             "friends picnic park grass", "woman portrait park outdoors",
             "family park sunny day"],
    "home": ["woman sitting sofa living room", "man reading book home couch",
             "people cooking kitchen home", "person relaxing indoors home portrait",
             "family living room together"],
}
CONTEXT_TARGET_PER_BUCKET = 75

# Openverse surfaces near-duplicate uploads from single accounts (a realtor's
# listing set, a museum's photo series). Without caps the corpus looks large
# but carries almost no variety.
MAX_PER_CREATOR = 6
MAX_PER_TITLE = 2
