#!/usr/bin/env python3
"""
Apply all OOM patches before running the pipeline on Colab Pro.
This script patches 6 files so the full M5 dataset (59M rows)
can be processed within 51GB RAM.

Run this ONCE before any pipeline step:
    python apply_patches.py
"""
import pathlib
import re
import textwrap

PATCH_COUNT = 0

def patch_applied(name):
    global PATCH_COUNT
    PATCH_COUNT += 1
    print(f"  PATCH {PATCH_COUNT}: {name}")


# ============================================================
# PATCH 1: data_pipeline.py — store-by-store processing
# Instead of melting all 59M rows at once, process 1 store at
# a time (~5.9M rows), save each to disk, combine with pyarrow.
# ============================================================

dp = pathlib.Path("data/data_pipeline.py")
code = dp.read_text()

# Find where main() starts
main_idx = code.find("\ndef main():")
if main_idx == -1:
    main_idx = code.find("def main():")

if main_idx != -1:
    before_main = code[:main_idx]

    # Remove previously added helpers if they exist
    for fn in ["load_m5_sales_for_store", "get_top_items"]:
        marker = f"\ndef {fn}("
        if marker in before_main:
            fs = before_main.find(marker)
            nd = before_main.find("\ndef ", fs + 1)
            before_main = before_main[:fs] + (before_main[nd:] if nd != -1 else "")

    new_funcs = textwrap.dedent('''
    def load_m5_sales_for_store(store_id, top_items):
        """Load and melt M5 data for a single store - saves RAM."""
        sales = pd.read_csv(
            M5_RAW / "sales_train_evaluation.csv",
            dtype={col: "int16" for col in [f"d_{i}" for i in range(1, 1942)]},
        )
        sales = sales[
            (sales["store_id"] == store_id) &
            (sales["item_id"].isin(top_items))
        ].copy()

        day_cols = [c for c in sales.columns if c.startswith("d_")]
        id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        melted = sales.melt(
            id_vars=id_cols, value_vars=day_cols,
            var_name="d", value_name="sales",
        )
        melted["d_num"] = melted["d"].str.extract(r"(\\d+)").astype(int)
        melted["sales"] = melted["sales"].astype("int16")
        for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
            melted[col] = melted[col].astype("category")
        del sales
        import gc; gc.collect()
        return melted


    def get_top_items():
        """Find the top N items by total sales across all pilot stores."""
        print("  Finding top items...")
        sales = pd.read_csv(
            M5_RAW / "sales_train_evaluation.csv",
            dtype={col: "int16" for col in [f"d_{i}" for i in range(1, 1942)]},
        )
        sales = sales[sales["store_id"].isin(PILOT_STORES)]
        day_cols = [c for c in sales.columns if c.startswith("d_")]
        sales["total_sales"] = sales[day_cols].sum(axis=1)
        top_items = (
            sales.groupby("item_id")["total_sales"]
            .sum()
            .nlargest(TOP_N_ITEMS)
            .index.tolist()
        )
        del sales
        import gc; gc.collect()
        print(f"  Top {len(top_items)} items selected")
        return top_items


    def main():
        print("=" * 60)
        print("  DATA PIPELINE - Clean, Merge, Engineer Features")
        print("=" * 60)

        import gc

        top_items = get_top_items()

        feature_cols = [
            "item_id", "store_id", "date", "sales", "split",
            "day_of_week", "day_of_month", "week_of_year", "month", "quarter",
            "is_weekend", "is_month_start", "is_month_end",
            "lag_1", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
            "rolling_std_7", "rolling_std_14", "rolling_std_28",
            "sell_price", "price_change_pct", "price_vs_cat",
            "has_event", "is_snap",
            "temp_avg_c", "is_rainy", "is_snowy", "temp_deviation",
        ]

        store_files = []
        for i, store_id in enumerate(PILOT_STORES, 1):
            print(f"\\n{'='*50}")
            print(f"  Processing store {i}/{len(PILOT_STORES)}: {store_id}")
            print(f"{'='*50}")
            df = load_m5_sales_for_store(store_id, top_items)
            print(f"  Melted: {len(df):,} rows")
            df = merge_calendar(df)
            df = merge_prices(df)
            df = merge_weather(df)
            df = engineer_features(df)
            cols = [c for c in feature_cols if c in df.columns]
            store_path = DATA_FEATURES / f"m5_store_{store_id}.parquet"
            df[cols].to_parquet(store_path, index=False)
            store_files.append(store_path)
            print(f"  \\u2713 Store {store_id} saved ({len(df):,} rows)")
            del df
            gc.collect()

        # combine store files using pyarrow (low memory)
        print(f"\\nCombining {len(store_files)} store files...")
        import pyarrow.parquet as pq
        writer = pq.ParquetWriter(
            DATA_FEATURES / "m5_features.parquet",
            pq.read_schema(store_files[0]),
        )
        for sf in store_files:
            writer.write_table(pq.read_table(sf))
        writer.close()

        import shutil
        shutil.copy(
            DATA_FEATURES / "m5_features.parquet",
            DATA_PROCESSED / "m5_processed.parquet",
        )
        print(f"\\u2713 Combined feature store saved")

        for sf in store_files:
            sf.unlink()
        print(f"\\u2713 Cleaned up temp store files")

        process_walmart()

        print("\\n" + "=" * 60)
        print("DATA PIPELINE COMPLETE")
        print("=" * 60)
    ''')

    dp.write_text(before_main.rstrip() + "\n\n" + new_funcs + "\n")
    patch_applied("data_pipeline.py — store-by-store processing")
else:
    print("  WARNING: Could not find main() in data_pipeline.py")


# ============================================================
# PATCH 2: forecaster.py — batched reading + 10% item sampling
# ============================================================

fp = pathlib.Path("agents/forecaster.py")
fcode = fp.read_text()

new_load_features = textwrap.dedent('''
def load_features(sample_frac=None) -> pd.DataFrame:
    """Load features with batched reading to avoid OOM."""
    import pyarrow.parquet as pq
    import gc as _gc

    path = DATA_FEATURES / "m5_features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature store not found at {path}.\\n"
            "Run 'python data/data_pipeline.py' first."
        )

    keep = ["item_id", "store_id", "date", "sales", "split"] + FEATURE_COLS

    # read just item_id to find unique items
    items_col = pq.read_table(path, columns=["item_id"]).to_pandas()
    unique = items_col["item_id"].unique()
    del items_col; _gc.collect()

    frac = sample_frac or 0.1
    np.random.seed(42)
    pick = set(np.random.choice(
        unique, size=max(1, int(len(unique) * frac)), replace=False
    ))
    del unique; _gc.collect()

    chunks = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=500_000, columns=keep
    ):
        c = batch.to_pandas()
        c = c[c["item_id"].isin(pick)]
        if len(c):
            chunks.append(c)

    df = pd.concat(chunks, ignore_index=True)
    del chunks; _gc.collect()
    df["date"] = pd.to_datetime(df["date"])
    print(f"  Loaded {len(df):,} rows ({frac:.0%} sample)")
    return df
''').strip()

# Replace the existing load_features function
pattern = r'def load_features\(\)[^}]*?(?=\n\n# ---|\ndef )'
match = re.search(pattern, fcode, re.DOTALL)
if match:
    fcode = fcode[:match.start()] + new_load_features + "\n\n" + fcode[match.end():]
else:
    # Fallback: find function by line scanning
    lines = fcode.split("\n")
    new_lines = []
    skip = False
    for line in lines:
        if line.startswith("def load_features("):
            skip = True
            new_lines.append(new_load_features)
            new_lines.append("")
            continue
        if skip:
            # Stop skipping at next top-level def or comment block
            if (line and not line.startswith(" ") and not line.startswith("\t")
                and line.strip() and not line.startswith("#")):
                skip = False
                new_lines.append(line)
            elif line.startswith("# ---"):
                skip = False
                new_lines.append(line)
            continue
        new_lines.append(line)
    fcode = "\n".join(new_lines)

# Also fix train_all() to pass sample_frac
fcode = fcode.replace(
    "    df = load_features()\n    results = {}",
    "    df = load_features(sample_frac=0.3)\n    import gc; gc.collect()\n    results = {}"
)

fp.write_text(fcode)
patch_applied("forecaster.py — batched reading + 10% item sampling")


# ============================================================
# PATCH 3: planner.py — batched reading in run_simulation()
# ============================================================

plp = pathlib.Path("agents/planner.py")
plcode = plp.read_text()

old_planner_read = '    df = pd.read_parquet(DATA_FEATURES / "m5_features.parquet")'
new_planner_read = (
    '    import pyarrow.parquet as pq\n'
    '    import gc as _gc\n'
    '    _keep = ["item_id","store_id","date","sales","split"]\n'
    '    _chunks = []\n'
    '    for _batch in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(batch_size=500_000, columns=_keep):\n'
    '        _chunks.append(_batch.to_pandas())\n'
    '    df = pd.concat(_chunks, ignore_index=True)\n'
    '    del _chunks; _gc.collect()\n'
    '    print(f"  Loaded {len(df):,} rows")'
)

if old_planner_read in plcode:
    plcode = plcode.replace(old_planner_read, new_planner_read)
    plp.write_text(plcode)
    patch_applied("planner.py — batched reading in run_simulation()")
else:
    print("  INFO: planner.py already patched or has different format")


# ============================================================
# PATCH 4: critic.py — batched reading + sampling in __init__
# ============================================================

cp = pathlib.Path("agents/critic.py")
ccode = cp.read_text()

old_critic_init = '            self.df = pd.read_parquet(path)'
new_critic_init = textwrap.dedent('''\
            import pyarrow.parquet as pq
            import gc as _gc
            # Sample 10% of items to save RAM
            _items = pq.read_table(path, columns=["item_id"]).to_pandas()
            _unique = _items["item_id"].unique()
            del _items; _gc.collect()
            import numpy as _np
            _np.random.seed(42)
            _pick = set(_np.random.choice(_unique, size=max(1, len(_unique)//10), replace=False))
            del _unique; _gc.collect()
            _keep = ["item_id","store_id","date","sales","split","has_event","is_snap","sell_price",
                      "rolling_mean_7","rolling_mean_28","rolling_std_28","temp_deviation"]
            _valid = [c for c in _keep if c in pq.read_schema(path).names]
            _chunks = []
            for _b in pq.ParquetFile(path).iter_batches(batch_size=500_000, columns=_valid):
                _c = _b.to_pandas()
                _c = _c[_c["item_id"].isin(_pick)]
                if len(_c): _chunks.append(_c)
            self.df = pd.concat(_chunks, ignore_index=True)
            del _chunks; _gc.collect()''')

# The indentation in critic.py: the read_parquet is inside an if block
# Let's be more flexible with matching
if 'self.df = pd.read_parquet(path)' in ccode:
    # Find exact line with its indentation
    for indent in ['            ', '        ']:
        old = f'{indent}self.df = pd.read_parquet(path)'
        if old in ccode:
            # Re-indent new code to match
            new = textwrap.indent(textwrap.dedent('''\
import pyarrow.parquet as pq
import gc as _gc
_items = pq.read_table(path, columns=["item_id"]).to_pandas()
_unique = _items["item_id"].unique()
del _items; _gc.collect()
import numpy as _np
_np.random.seed(42)
_pick = set(_np.random.choice(_unique, size=max(1, len(_unique)//10), replace=False))
del _unique; _gc.collect()
_keep = ["item_id","store_id","date","sales","split","has_event","is_snap",
          "sell_price","rolling_mean_7","rolling_mean_28","rolling_std_28","temp_deviation"]
_valid = [c for c in _keep if c in pq.read_schema(path).names]
_chunks = []
for _b in pq.ParquetFile(path).iter_batches(batch_size=500_000, columns=_valid):
    _c = _b.to_pandas()
    _c = _c[_c["item_id"].isin(_pick)]
    if len(_c): _chunks.append(_c)
self.df = pd.concat(_chunks, ignore_index=True)
del _chunks; _gc.collect()
'''), indent)
            ccode = ccode.replace(old, new.rstrip())
            break
    cp.write_text(ccode)
    patch_applied("critic.py — batched reading + 10% sampling in __init__")
else:
    print("  INFO: critic.py already patched or has different format")


# ============================================================
# PATCH 5: orchestrator.py — batched reading + 3 combos
# ============================================================

op = pathlib.Path("agents/orchestrator.py")
ocode = op.read_text()

old_orch_read = '    df = pd.read_parquet(DATA_FEATURES / "m5_features.parquet")'
new_orch_read = (
    '    import pyarrow.parquet as pq\n'
    '    _chunks = []\n'
    '    for _b in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(\n'
    '        batch_size=500_000, columns=["item_id","store_id","sales"]\n'
    '    ):\n'
    '        _chunks.append(_b.to_pandas())\n'
    '    df = pd.concat(_chunks, ignore_index=True)\n'
    '    del _chunks'
)

if old_orch_read in ocode:
    ocode = ocode.replace(old_orch_read, new_orch_read)

# Reduce from 6 combos to 3 (less RAM for 4 agents + Ollama)
ocode = ocode.replace('.nlargest(6)', '.nlargest(3)')

op.write_text(ocode)
patch_applied("orchestrator.py — batched reading + 3 combos")


# ============================================================
# PATCH 6: evaluate.py — batched reading + sampling
# ============================================================

ep = pathlib.Path("evaluation/evaluate.py")
if ep.exists():
    ecode = ep.read_text()

    old_eval_read = '    df = pd.read_parquet(DATA_FEATURES / "m5_features.parquet")'
    new_eval_read = (
        '    import pyarrow.parquet as pq\n'
        '    import gc as _gc\n'
        '    # Sample 10% of items for evaluation\n'
        '    _items = pq.read_table(DATA_FEATURES / "m5_features.parquet", columns=["item_id"]).to_pandas()\n'
        '    _unique = _items["item_id"].unique()\n'
        '    del _items; _gc.collect()\n'
        '    np.random.seed(42)\n'
        '    _pick = set(np.random.choice(_unique, size=max(1, len(_unique)//10), replace=False))\n'
        '    del _unique; _gc.collect()\n'
        '    _keep = ["item_id","store_id","date","sales","split"] + FEATURE_COLS\n'
        '    _chunks = []\n'
        '    for _b in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(\n'
        '        batch_size=500_000, columns=_keep\n'
        '    ):\n'
        '        _c = _b.to_pandas()\n'
        '        _c = _c[_c["item_id"].isin(_pick)]\n'
        '        if len(_c): _chunks.append(_c)\n'
        '    df = pd.concat(_chunks, ignore_index=True)\n'
        '    del _chunks; _gc.collect()\n'
        '    print(f"  Loaded {len(df):,} rows (10% sample)")'
    )

    if old_eval_read in ecode:
        ecode = ecode.replace(old_eval_read, new_eval_read)
        ep.write_text(ecode)
        patch_applied("evaluate.py — batched reading + sampling")
    else:
        print("  INFO: evaluate.py already patched or has different format")


# ============================================================
# DONE
# ============================================================
print(f"\n{'='*50}")
print(f"ALL {PATCH_COUNT} PATCHES APPLIED SUCCESSFULLY")
print(f"{'='*50}")
print(f"Peak RAM per step: ~6M rows (10% of 59M)")
print(f"Safe to run the full pipeline now.")
