# src/preprocessing.py (API-free, memory-efficient)
import os
import json
import pandas as pd
import numpy as np
from dateutil import parser
import ijson

# Directories
RAW_DIR = os.path.join("data", "raw")
PROC_DIR = os.path.join("data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs("output/tables", exist_ok=True)
os.makedirs("output/figures", exist_ok=True)

def stream_json_to_df(path, chunk_size=50000):
    """
    Reads large JSON files efficiently and returns a DataFrame.
    Supports array-root or single key object-root JSON.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    social_chunks = []
    with open(path, "r", encoding="utf-8") as f:
        parser = ijson.parse(f)
        # Detect root type
        root_type = None
        for prefix, event, value in parser:
            if event == "start_array":
                root_type = "array"
                break
            elif event == "start_map":
                root_type = "object"
                break

        f.seek(0)
        if root_type == "array":
            objects = ijson.items(f, "item")
        elif root_type == "object":
            # use first key
            keys = list(ijson.kvitems(f, ""))  # yields (key, value) for top-level
            if len(keys) == 0:
                return pd.DataFrame()
            first_key, _ = keys[0]
            f.seek(0)
            objects = ijson.items(f, f"{first_key}.item")
        else:
            raise ValueError("Unsupported JSON format")

        temp = []
        for i, obj in enumerate(objects, 1):
            temp.append(obj)
            if i % chunk_size == 0:
                social_chunks.append(pd.DataFrame(temp))
                temp = []
        if temp:
            social_chunks.append(pd.DataFrame(temp))
    if not social_chunks:
        return pd.DataFrame()
    return pd.concat(social_chunks, ignore_index=True)

def read_social_registry(path=None):
    if path is None:
        path = os.path.join(RAW_DIR, "social_registry.json")
    return stream_json_to_df(path)

def read_health_transactions(path=None):
    if path is None:
        path = os.path.join(RAW_DIR, "health_transactions.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = []
        if isinstance(data, dict):
            for district, recs in data.items():
                for r in recs:
                    r["_district"] = district
                    rows.append(r)
        elif isinstance(data, list):
            rows = data
        else:
            raise ValueError("Unsupported health JSON format")
        return pd.DataFrame(rows)
    else:
        raise FileNotFoundError(f"{path} not found. Place health_transactions.json in data/raw/")

def clean_social_registry_df(df):
    if df.empty:
        return df
    df.columns = [c.strip().lower() for c in df.columns]
    keep = [
        "spdp_id", "ayushman_id", "age", "gender", "social_category",
        "district_name", "district_lgd_code", "block_name", "block_lgd_code",
        "state_name", "state_lgd_code", "education", "occupation",
        "is_gov_employee", "income_slab", "ration_card", "mamata", "subhadra", "nsap_pension_id",
        "mgnrega_card_number"
    ]
    cols_present = [c for c in keep if c in df.columns]
    df = df[cols_present].copy()
    text_cols = [c for c in df.columns if df[c].dtype == object]
    for c in text_cols:
        df[c] = df[c].astype(str).str.strip().replace({"nan": None, "None": None, "": None})
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce").astype("Int64")
    if "gender" in df.columns:
        df["gender"] = df["gender"].str.title().replace({"F": "Female", "M": "Male", "Other": "Other"})
    if "spdp_id" in df.columns:
        df = df.drop_duplicates(subset=["spdp_id"])
    return df

def clean_health_df(df):
    if df.empty:
        return df
    df.columns = [c.strip().lower() for c in df.columns]
    keep = ["ayushman_id", "hospital_name", "dept", "procedure", "claim_amount", "claim_status", "date", "_district"]
    cols_present = [c for c in keep if c in df.columns]
    df = df[cols_present].copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    if "claim_amount" in df.columns:
        df["claim_amount"] = pd.to_numeric(df["claim_amount"], errors="coerce")
    if "claim_status" in df.columns:
        df["claim_status"] = df["claim_status"].astype(str).str.title().str.strip()
    df["ayushman_id"] = df["ayushman_id"].replace({None: np.nan, "": np.nan})
    for c in ["hospital_name", "dept", "procedure"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().replace({"nan": None})
    dedupe_cols = ["ayushman_id", "hospital_name", "dept", "procedure", "claim_amount", "date"]
    present_dedup = [c for c in dedupe_cols if c in df.columns]
    df = df.drop_duplicates(subset=present_dedup)
    return df

def merge_datasets(social_df, health_df):
    s = social_df.copy()
    h = health_df.copy()
    if "_district" in h.columns and "district_name" not in h.columns:
        h.rename(columns={"_district": "transaction_district"}, inplace=True)
    merged = h.merge(s[["ayushman_id","age","gender","social_category","district_name","block_name","occupation","income_slab"]],
                     on="ayushman_id", how="left", indicator=True)
    merged["found_in_social_registry"] = merged["_merge"] == "both"
    merged.drop(columns=["_merge"], inplace=True)
    return merged

def main():
    print("Reading social registry ...")
    social_df = read_social_registry()
    social_df = clean_social_registry_df(social_df)
    print(f"Social registry records: {len(social_df)}")
    social_df.to_csv(os.path.join(PROC_DIR, "social_registry_clean.csv"), index=False)

    print("Reading health transactions ...")
    health_df = read_health_transactions()
    health_df = clean_health_df(health_df)
    print(f"Health transactions records: {len(health_df)}")
    health_df.to_csv(os.path.join(PROC_DIR, "health_transactions_clean.csv"), index=False)

    print("Merging datasets ...")
    merged = merge_datasets(social_df, health_df)
    print(f"Merged records: {len(merged)}; found in social registry: {merged['found_in_social_registry'].sum()}")
    merged.to_csv(os.path.join(PROC_DIR, "merged_registry_health.csv"), index=False)

    print("Preprocessing complete. Processed files in data/processed/")

if __name__ == "__main__":
    main()
