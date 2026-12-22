"""
Turn every sentence into a 384-number "meaning vector" (run once, takes a few minutes).

    python -m ml.embed_sentences
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from ml.config import PROCESSED_DIR

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    df = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 128
    emb = model.encode(df["sentence"].astype(str).tolist(), batch_size=64,
                       show_progress_bar=True, normalize_embeddings=True)
    np.save(PROCESSED_DIR / "embeddings.npy", emb.astype("float32"))
    print(f"Saved embeddings {emb.shape} to data/processed/embeddings.npy")


if __name__ == "__main__":
    main()