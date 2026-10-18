"""
data pipeline - clean raw csvs and build features
run this after download_data.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    M5_RAW, WALMART_RAW, NOAA_RAW,
    DATA_PROCESSED, DATA_FEATURES,
    PILOT_STORES, TOP_N_ITEMS,
    TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END,
)


# --- load m5 sales ---

def load_m5_sales() -> pd.DataFrame:
    # load M5 sales and melt wide -> long
    # this took me forever to figure out the melt syntax
    print("Loading M5 sales data...")

    sales = pd.read_csv(
        M5_RAW / "sales_train_evaluation.csv",
        dtype={col: "int16" for col in [f"d_{i}" for i in range(1, 1942)]},
    )
    print(f"  Raw shape: {sales.shape}")

    # only keep pilot stores (otherwise we run out of RAM)
    sales = sales[sales["store_id"].isin(PILOT_STORES)].copy()
    print(f"  After store filter ({PILOT_STORES}): {sales.shape}")

    # find top-selling items
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales["total_sales"] = sales[day_cols].sum(axis=1)
    top_items = (
        sales.groupby("item_id")["total_sales"]
        .sum()
        .nlargest(TOP_N_ITEMS)
        .index.tolist()
    )
    sales = sales[sales["item_id"].isin(top_items)].copy()
    sales.drop(columns=["total_sales"], inplace=True)
    print(f"  After top-{TOP_N_ITEMS} items filter: {sales.shape}")

    # melt wide to long - each day column becomes a row
    # do this in chunks to avoid OOM on large runs
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    chunk_size = 5000  # rows per chunk
    chunks = []
    n_chunks = (len(sales) + chunk_size - 1) // chunk_size
    print(f"  Melting in {n_chunks} chunks to save RAM...")

    for i in range(0, len(sales), chunk_size):
        chunk = sales.iloc[i:i+chunk_size].melt(
            id_vars=id_cols,
            value_vars=day_cols,
            var_name="d",
            value_name="sales",
        )
        chunk["d_num"] = chunk["d"].str.extract(r"(\d+)").astype(int)
        chunk["sales"] = chunk["sales"].astype("int16")
        for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
            chunk[col] = chunk[col].astype("category")
        chunks.append(chunk)
        print(f"    chunk {i//chunk_size + 1}/{n_chunks} done")

    melted = pd.concat(chunks, ignore_index=True)
    del chunks, sales  # free RAM
    import gc; gc.collect()

    print(f"  Melted shape: {melted.shape}")
    return melted


# --- merge calendar ---

def merge_calendar(df: pd.DataFrame) -> pd.DataFrame:
    # merge calendar.csv for dates, events, SNAP flags
    print("Merging calendar data...")

    cal = pd.read_csv(M5_RAW / "calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"])
    cal["d_num"] = cal["d"].str.extract(r"(\d+)").astype(int)

    cal["has_event"] = cal["event_name_1"].notna().astype("int8")
    cal["event_type"] = cal["event_type_1"].fillna("none")

    merge_cols = ["d_num", "date", "wm_yr_wk", "weekday", "month", "year",
                  "has_event", "event_type",
                  "snap_CA", "snap_TX", "snap_WI"]
    df = df.merge(cal[merge_cols], on="d_num", how="left")

    # each state has its own snap column so we need to combine them
    state_snap_map = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    df["is_snap"] = 0
    for state, col in state_snap_map.items():
        mask = df["state_id"] == state
        df.loc[mask, "is_snap"] = df.loc[mask, col]
    df.drop(columns=["snap_CA", "snap_TX", "snap_WI"], inplace=True)

    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    return df


# --- merge prices ---

def merge_prices(df: pd.DataFrame) -> pd.DataFrame:
    # weekly sell prices from M5
    print("Merging sell prices...")

    prices = pd.read_csv(M5_RAW / "sell_prices.csv")

    prices = prices[
        (prices["store_id"].isin(PILOT_STORES)) &
        (prices["item_id"].isin(df["item_id"].unique()))
    ]

    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["sell_price"] = df["sell_price"].fillna(method="ffill")

    print(f"  Price coverage: {df['sell_price'].notna().mean():.1%}")
    return df


# --- NOAA weather data ---
# this data is kinda messy, stations report in different units etc

def load_noaa_weather() -> pd.DataFrame:
    # load NOAA daily weather, aggregate by state
    print("Loading NOAA weather data...")

    station_state = {
        "USW00023174": "CA", "USW00023234": "CA",
        "USW00012918": "TX", "USW00013958": "TX",
        "USW00014837": "WI", "USW00014839": "WI",
    }

    frames = []
    for station_id, state in station_state.items():
        fpath = NOAA_RAW / f"{station_id}.csv"
        if not fpath.exists():
            print(f"  ⚠ Missing {fpath.name}, skipping.")
            continue

        w = pd.read_csv(fpath, low_memory=False)
        w = w[w["DATE"].between("2011-01-01", "2016-07-01")]
        w["state_id"] = state
        w["date"] = pd.to_datetime(w["DATE"])

        # TMAX/TMIN are in tenths of celsius for some reason
        for col in ["TMAX", "TMIN", "PRCP", "SNOW"]:
            if col in w.columns:
                w[col] = pd.to_numeric(w[col], errors="coerce")

        keep = ["date", "state_id", "TMAX", "TMIN", "PRCP", "SNOW"]
        frames.append(w[[c for c in keep if c in w.columns]])

    if not frames:
        print("  ⚠ No NOAA files found. Weather features will be empty.")
        return pd.DataFrame()

    weather = pd.concat(frames, ignore_index=True)

    # convert tenths of C to actual celsius
    for col in ["TMAX", "TMIN"]:
        if col in weather.columns:
            weather[col] = weather[col] / 10.0

    # average the two stations per state
    weather = (
        weather
        .groupby(["state_id", "date"])
        .agg({"TMAX": "mean", "TMIN": "mean", "PRCP": "mean", "SNOW": "mean"})
        .reset_index()
    )

    weather.rename(columns={
        "TMAX": "temp_max_c",
        "TMIN": "temp_min_c",
        "PRCP": "precipitation",  # tenths of mm
        "SNOW": "snowfall",       # mm
    }, inplace=True)

    weather["temp_avg_c"] = (weather["temp_max_c"] + weather["temp_min_c"]) / 2
    weather["is_rainy"] = (weather["precipitation"] > 10).astype("int8")  # > 1mm
    weather["is_snowy"] = (weather["snowfall"] > 0).astype("int8")

    print(f"  Weather records: {len(weather)}")
    return weather


def merge_weather(df: pd.DataFrame) -> pd.DataFrame:
    weather = load_noaa_weather()
    if weather.empty:
        for col in ["temp_max_c", "temp_min_c", "temp_avg_c",
                     "precipitation", "snowfall", "is_rainy", "is_snowy"]:
            df[col] = np.nan
        return df

    df = df.merge(weather, on=["state_id", "date"], how="left")
    print(f"  Weather coverage: {df['temp_avg_c'].notna().mean():.1%}")
    return df


# --- feature engineering ---
# this is where all the ML features get created

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Engineering features...")

    df = df.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)

    # time features
    df["day_of_week"] = df["date"].dt.dayofweek       # 0=Mon, 6=Sun
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    df["is_month_start"] = (df["day_of_month"] <= 3).astype("int8")
    df["is_month_end"] = (df["day_of_month"] >= 28).astype("int8")

    # lag features - basically yesterday's sales, last week, etc
    print("  Creating lag features...")
    group = df.groupby(["item_id", "store_id"])["sales"]
    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = group.shift(lag)

    # rolling averages and std devs
    print("  Creating rolling features...")
    for window in [7, 14, 28]:
        df[f"rolling_mean_{window}"] = group.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_{window}"] = group.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )

    # price features
    print("  Creating price features...")
    if "sell_price" in df.columns:
        price_group = df.groupby(["item_id", "store_id"])["sell_price"]
        df["price_lag1"] = price_group.shift(7)  # last week's price
        df["price_change"] = df["sell_price"] - df["price_lag1"]
        df["price_change_pct"] = df["price_change"] / df["price_lag1"].replace(0, np.nan)
        df["price_change_pct"] = df["price_change_pct"].fillna(0).clip(-1, 1)

        # how does this items price compare to category avg
        cat_avg = df.groupby(["cat_id", "date"])["sell_price"].transform("mean")
        df["price_vs_cat"] = df["sell_price"] / cat_avg.replace(0, np.nan)
        df["price_vs_cat"] = df["price_vs_cat"].fillna(1)

    # weather derived stuff
    if "temp_avg_c" in df.columns:
        df["temp_bin"] = pd.cut(
            df["temp_avg_c"],
            bins=[-999, 5, 15, 25, 999],
            labels=["cold", "mild", "warm", "hot"],
        )
        df["temp_30d_avg"] = (
            df.groupby("state_id")["temp_avg_c"]
            .transform(lambda x: x.rolling(30, min_periods=1).mean())
        )
        df["temp_deviation"] = df["temp_avg_c"] - df["temp_30d_avg"]

    # days since last event
    df["days_since_event"] = (
        df.groupby(["item_id", "store_id"])["has_event"]
        .transform(lambda x: x.groupby((x == 1).cumsum()).cumcount())
    )

    # train/val/test split
    df["split"] = "train"
    df.loc[df["date"] >= VAL_START, "split"] = "val"
    df.loc[df["date"] >= TEST_START, "split"] = "test"

    print(f"  Total features: {len(df.columns)}")
    print(f"  Train: {(df['split']=='train').sum():,} | "
          f"Val: {(df['split']=='val').sum():,} | "
          f"Test: {(df['split']=='test').sum():,}")
    return df


# --- walmart (secondary dataset) ---

def process_walmart() -> pd.DataFrame:
    # walmart is simpler - weekly granularity, less data
    print("\nProcessing Walmart dataset...")

    fpath = WALMART_RAW / "Walmart.csv"
    if not fpath.exists():
        print("  ⚠ Walmart.csv not found. Skipping.")
        return pd.DataFrame()

    wm = pd.read_csv(fpath)
    wm["Date"] = pd.to_datetime(wm["Date"], dayfirst=True)
    wm = wm.sort_values(["Store", "Date"]).reset_index(drop=True)

    wm.rename(columns={
        "Store": "store_id",
        "Date": "date",
        "Weekly_Sales": "weekly_sales",
        "Holiday_Flag": "is_holiday",
        "Temperature": "temperature_f",
        "Fuel_Price": "fuel_price",
        "CPI": "cpi",
        "Unemployment": "unemployment",
    }, inplace=True)

    wm["store_id"] = "WM_" + wm["store_id"].astype(str)
    wm["temperature_c"] = (wm["temperature_f"] - 32) * 5 / 9

    # lag and rolling features (weekly)
    group = wm.groupby("store_id")["weekly_sales"]
    for lag in [1, 4, 8]:
        wm[f"lag_{lag}w"] = group.shift(lag)
    wm["rolling_mean_4w"] = group.transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).mean()
    )

    out_path = DATA_FEATURES / "walmart_features.parquet"
    wm.to_parquet(out_path, index=False)
    print(f"  ✓ Saved {len(wm):,} rows to {out_path.name}")
    return wm


# --- main ---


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
    melted["d_num"] = melted["d"].str.extract(r"(\d+)").astype(int)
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
        print(f"\n{'='*50}")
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
        print(f"  \u2713 Store {store_id} saved ({len(df):,} rows)")
        del df
        gc.collect()

    # combine store files using pyarrow (low memory)
    print(f"\nCombining {len(store_files)} store files...")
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
    print(f"\u2713 Combined feature store saved")

    for sf in store_files:
        sf.unlink()
    print(f"\u2713 Cleaned up temp store files")

    process_walmart()

    print("\n" + "=" * 60)
    print("DATA PIPELINE COMPLETE")
    print("=" * 60)

