import numpy as np
import pandas as pd
from pathlib import Path
 
from ..etl.excel_handler import parse_excel
from .hybrid_retriever import HybridRetriever
from ..config.setting import (
    TRAINING_DATA_PATH, EMBEDDINGS_PATH,
    EMBEDDING_MODEL_NAME, CROSS_ENCODER_MODEL,
)

def run_matching(
        input_path: str,
        output_path: str,
        top_k: int = 1,
        top_n_candidates: int = 50,
        use_cross_encoder: bool = True
) -> pd.DataFrame:
    """
    Reads an Excel file, finds the best match for each row in the corpus, and writes the results back to the Excel file.
 
    New columns in the output:
      suggested_item          — description of the best match
      suggested_unit          — unit of the best match
      suggested_material_cost — material cost of the best match
      suggested_labor_cost    — labor cost of the best match
      match_score             — cross-encoder score
      bi_score                — bi-encoder score
      rrf_score               — RRF score
    """
    #Korpusz és index betöltése
    print("Loading corpus...")
    corpus_df = pd.read_parquet(TRAINING_DATA_PATH)
    corpus_embeddings = np.load(EMBEDDINGS_PATH)

    #Hibrid retriever inicializálása és index építése
    retriever = HybridRetriever(
        bi_encoder_model_name=EMBEDDING_MODEL_NAME,
        cross_encoder_model_name=CROSS_ENCODER_MODEL,
        bm25_weight=0.4,
        bi_encoder_weight=0.6,
        top_n=top_n_candidates,
        top_k=top_k
    )
    retriever.build_index(corpus_df, corpus_embeddings)

    #Input fájl beolvasása
    print("Loading input file...")
    df = parse_excel(file_path=input_path, project_id=0, require_cost = False)
 
    if df.empty:
        print("No processable data found in the input file.")
        return pd.DataFrame()
 
    # ── 4. Feldolgozandó sorok szűrése ────────────────────────────────────────
    # parse_excel már kiszűrte a junk sorokat és a quantity=NaN sorokat,
    # de az üres unit-os sorokat explicit kihagyjuk a keresésből
    unit_col = (
        df["unit"].astype(str).str.strip().str.lower()
        if "unit" in df.columns
        else pd.Series("", index=df.index)
    )
 
    processable = df[
        ~unit_col.isin(["", "nan", "none"])
    ].index
 
    total = len(processable)
    print(f"Processable rows: {total}")
 
    # ── 5. Keresés és visszaírás ──────────────────────────────────────────────
    for n, i in enumerate(processable, 1):
        row  = df.loc[i]
        desc = str(row["item_description"]).strip()
        unit = str(row["unit"]).strip()
 
        print(f"  [{n}/{total}] {desc[:60]}")
 
        try:
            results = retriever.search(desc, unit, top_k=top_k, use_cross_encoder=use_cross_encoder)
 
            if results is None or results.empty:
                df.at[i, "suggested_item_1"] = "UNCERTAIN"
                continue

            for rank, (_, hit) in enumerate(results.iterrows(), 1):
                df.at[i, f"suggested_item_{rank}"]          = hit.get("item_description", "")
                df.at[i, f"suggested_unit_{rank}"]          = hit.get("unit", "")
                df.at[i, f"suggested_material_cost_{rank}"] = hit.get("material_cost", np.nan)
                df.at[i, f"suggested_labor_cost_{rank}"]    = hit.get("labor_cost", np.nan)
                df.at[i, f"match_score_{rank}"]             = round(float(hit.get("cross_encoder_score", np.nan)), 4)
                df.at[i, f"bi_score_{rank}"]                = round(float(hit.get("bi_score", 0)), 4)
                df.at[i, f"rrf_score_{rank}"]               = round(float(hit.get("rrf_score", 0)), 6)
 
        except Exception as e:
            print(f"  Error in row {i}: {e}")
 
    # ── 6. Excel mentés ───────────────────────────────────────────────────────
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)
    print(f"\nDone. Output: {output_path}  ({total} rows processed)")
 
    return df