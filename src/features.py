import polars as pl
import numpy as np

def calculate_snapshot_features(df_history, item_meta, cutoff_ts):
    """
    Calculates User Stats using ONLY history occurring before the cutoff_ts.
    """
    print("   -> Calculating Point-in-Time Stats (Leakage Proof)...")
    
    # 1. Enrich History
    hist_enriched = (
        df_history
        .join(item_meta.select(["item_id", "brand", "category_l1", "price", "milk_step"]), on="item_id", how="left")
    )
    
    # 2. User General Stats
    user_stats = (
        hist_enriched
        .group_by("customer_id")
        .agg([
            pl.mean("price").alias("user_avg_price").cast(pl.Float32),
            pl.std("price").fill_null(0).alias("user_price_std").cast(pl.Float32),
            pl.len().alias("user_total_orders").cast(pl.UInt16),
            pl.max("timestamp").alias("last_order_ts")
        ])
        .with_columns([
            ((cutoff_ts - pl.col("last_order_ts")) / (3600*24)).alias("days_since_last_order").cast(pl.Float32)
        ])
        .drop("last_order_ts")
    )
    
    # 3. User Affinity (Counts for Ratio Calculation later)
    user_brand_stats = (
        hist_enriched.group_by(["customer_id", "brand"])
        .agg(pl.len().alias("user_brand_count").cast(pl.UInt16))
    )
    user_cat_stats = (
        hist_enriched.group_by(["customer_id", "category_l1"])
        .agg(pl.len().alias("user_cat_count").cast(pl.UInt16))
    )
    
    # 4. Item Popularity (In this history snapshot)
    item_pop = (
        hist_enriched.group_by("item_id")
        .agg(pl.len().alias("item_global_pop").cast(pl.UInt32))
    )
    
    # 5. Last Milk Purchase (State Tracking)
    last_milk = (
        hist_enriched
        .filter(pl.col("milk_step").is_not_null())
        .sort("timestamp", descending=True)
        .unique("customer_id", keep="first")
        .select([
            pl.col("customer_id"),
            pl.col("milk_step").alias("last_step"),
            pl.col("brand").alias("last_brand")
        ])
    )
    
    # 6. Cohort Analysis
    user_cohort = (
        hist_enriched
        .group_by("customer_id")
        .agg([
            pl.min("timestamp").alias("first_seen"),
            pl.mean("price").alias("lifetime_avg_price")
        ])
        .with_columns([
            ((cutoff_ts - pl.col("first_seen")) / (3600*24*30)).alias("months_on_platform")
        ])
        .with_columns([
            pl.when(pl.col("months_on_platform") <= 3).then(0)
              .when(pl.col("months_on_platform") <= 6).then(1)
              .otherwise(2).cast(pl.Int8).alias("cohort_group_idx"),
            
            pl.when(pl.col("lifetime_avg_price") < 379000).then(0)
              .when(pl.col("lifetime_avg_price") > 579000).then(2)
              .otherwise(1).cast(pl.Int8).alias("user_price_tier_idx")
        ])
        .select(["customer_id", "cohort_group_idx", "user_price_tier_idx"])
    )

    return user_stats, user_brand_stats, user_cat_stats, item_pop, last_milk, user_cohort

def apply_smart_sampling(df_cands, df_gt, unique_item_ids):
    """
    Applies Teacher Forcing + Smart Sampling (1 Pos : 20 Random : 5 Hard).
    """
    print("   [Sampling] Applying Teacher Forcing & Smart Sampling...")
    
    # Score columns to fill with dummy values for Teacher Forced items
    score_cols = ["score_variant", "score_milk", "score_cohort", "score_als", "score_ii", "score_pop", "score_cooc"]
    # Safety: Ensure columns exist
    for c in score_cols:
        if c not in df_cands.columns: df_cands = df_cands.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))

    # 1. TEACHER FORCING: Add missing GT items
    missing_gt = (
        df_gt.join(df_cands, on=["customer_id", "item_id"], how="anti")
        .with_columns([
            pl.lit(1).cast(pl.Int8).alias("target"),
            *[pl.lit(-1.0).cast(pl.Float32).alias(c) for c in score_cols] # Dummy scores
        ])
    )
    
    # Label Candidates
    df_labeled = df_cands.join(df_gt.with_columns(pl.lit(1).cast(pl.Int8).alias("target")), on=["customer_id", "item_id"], how="left")
    df_labeled = df_labeled.with_columns(pl.col("target").fill_null(0))

    # 2. SEPARATE POSITIVES (From Candidates + Teacher Forced)
    df_pos_cands = df_labeled.filter(pl.col("target") == 1)
    df_pos_teacher = missing_gt.select(df_labeled.columns)
    df_pos = pl.concat([df_pos_cands, df_pos_teacher])

    # 3. HARD NEGATIVES (From Candidates)
    # Logic: Sample 5x Positives from the un-bought candidates
    df_neg = df_labeled.filter(pl.col("target") == 0)
    
    if df_neg.height > 0 and df_pos.height > 0:
        n_hard = 5 * df_pos.height
        # with_replacement=True ensures we get enough even if candidates are few
        df_neg_hard = df_neg.sample(n=n_hard, with_replacement=True, seed=42)
    else:
        df_neg_hard = df_neg.head(5)
        
    # 4. RANDOM NEGATIVES (1:20 Ratio)
    # Logic: Generate completely random (User, Item) pairs
    if df_pos.height > 0:
        n_random = 20
        # Repeat users 20 times
        rpt_users = df_pos.select(pl.col("customer_id").repeat_by(n_random).explode()).to_series()
        # Random items
        rnd_items = np.random.choice(unique_item_ids, size=len(rpt_users), replace=True)
        
        # This solves the Int32 vs UInt32 mismatch automatically
        target_uid_dtype = df_pos.schema["customer_id"]
        target_iid_dtype = df_pos.schema["item_id"]
        
        df_neg_random = pl.DataFrame({
            "customer_id": rpt_users, # Already has correct type from df_pos
            "item_id": rnd_items,     # Numpy array of raw IDs
            "target": np.zeros(len(rpt_users), dtype=np.int8)
        })
        
        # Explicitly cast to ensure safety
        df_neg_random = df_neg_random.with_columns([
            pl.col("customer_id").cast(target_uid_dtype),
            pl.col("item_id").cast(target_iid_dtype),
            *[pl.lit(0.0).cast(pl.Float32).alias(c) for c in score_cols]
        ])
        
        # Select same columns as pos
        df_neg_random = df_neg_random.select(df_pos.columns)
    else:
        df_neg_random = df_pos

    # 5. COMBINE ALL
    df_sampled = pl.concat([df_pos, df_neg_hard, df_neg_random])
    
    # Sort by Customer ID (Critical for LightGBM grouping)
    df_sampled = df_sampled.sort("customer_id")
    
    print(f"   -> Stats: Pos={df_pos.height:,} | HardNeg={df_neg_hard.height:,} | RndNeg={df_neg_random.height:,}")
    return df_sampled
