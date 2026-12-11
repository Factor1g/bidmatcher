from pathlib import Path
# PROJECT ROOT 
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# DATA
DATA = PROJECT_ROOT / "data"
DATA_INPUT = PROJECT_ROOT / "data/input"
DATA_SOURCE = PROJECT_ROOT / "data/raw"
TRAINING_DATA_PATH = PROJECT_ROOT / "data/training/bid_items.parquet"

# MODEL 
MODEL_DIR = PROJECT_ROOT / "models/bid_pricing"
EMBEDDINGS_PATH = MODEL_DIR / "embeddings.npy"
MODEL_DIR_REG = MODEL_DIR / "regression"

#  ML 
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
CROSS_ENCODER_MODEL  = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
#CROSS_ENCODER_MODEL  = "amberoad/bert-multilingual-passage-reranking-msmarco"
TOP_K = 5