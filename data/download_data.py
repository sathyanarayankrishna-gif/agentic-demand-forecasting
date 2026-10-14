"""
download all datasets before running anything else
needs kaggle CLI + API token set up
see: kaggle.com -> Profile -> Account -> Create New API Token
"""
import os
import sys
import subprocess
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import M5_RAW, WALMART_RAW, NOAA_RAW


def download_m5():
    # download M5 dataset from kaggle (~450 MB, takes a while)
    print("\n" + "=" * 50)
    print("  Downloading M5 dataset")
    print("=" * 50)

    M5_RAW.mkdir(parents=True, exist_ok=True)

    expected_files = [
        "calendar.csv", "sales_train_validation.csv",
        "sales_train_evaluation.csv", "sell_prices.csv",
        "sample_submission.csv"
    ]
    if all((M5_RAW / f).exists() for f in expected_files):
        print("Already downloaded, skipping.")
        return

    print("Downloading from Kaggle...")
    print("If this fails, download manually from:")
    print("  https://www.kaggle.com/competitions/m5-forecasting-accuracy/data")

    try:
        subprocess.run([
            "kaggle", "competitions", "download",
            "-c", "m5-forecasting-accuracy",
            "-p", str(M5_RAW)
        ], check=True)

        import zipfile
        zip_path = M5_RAW / "m5-forecasting-accuracy.zip"
        if zip_path.exists():
            print("Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(M5_RAW)
            zip_path.unlink()
            print("Done!")
    except FileNotFoundError:
        print("ERROR: kaggle CLI not found")
        print("  pip install kaggle")
        print("  then set up API token (see top of this file)")
        print()
        print("  OR download manually and put csvs in:", M5_RAW)
    except subprocess.CalledProcessError as e:
        print(f"Download failed: {e}")
        print("  Try downloading manually from the URL above")


def download_walmart():
    # walmart dataset is tiny, like 1 MB
    print("\n" + "=" * 50)
    print("  Downloading Walmart dataset")
    print("=" * 50)

    WALMART_RAW.mkdir(parents=True, exist_ok=True)

    if (WALMART_RAW / "Walmart.csv").exists():
        print("Already downloaded, skipping.")
        return

    print("Downloading from Kaggle...")
    try:
        subprocess.run([
            "kaggle", "datasets", "download",
            "-d", "yasserh/walmart-dataset",
            "-p", str(WALMART_RAW)
        ], check=True)

        import zipfile
        zip_path = WALMART_RAW / "walmart-dataset.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(WALMART_RAW)
            zip_path.unlink()
            print("Done!")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Download failed.")
        print("Get it manually: https://www.kaggle.com/datasets/yasserh/walmart-dataset")


def download_noaa():
    # NOAA weather data for the states where M5 stores are located
    # had to look up the station IDs manually on the NOAA website
    print("\n" + "=" * 50)
    print("  Downloading NOAA weather data")
    print("=" * 50)

    NOAA_RAW.mkdir(parents=True, exist_ok=True)

    # station IDs i found for each state
    stations = {
        "USW00023174": "CA",  # Los Angeles
        "USW00023234": "CA",  # San Francisco
        "USW00012918": "TX",  # Houston
        "USW00013958": "TX",  # Dallas
        "USW00014837": "WI",  # Milwaukee
        "USW00014839": "WI",  # Madison
    }

    base_url = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access"

    for station_id, state in stations.items():
        outfile = NOAA_RAW / f"{station_id}.csv"
        if outfile.exists():
            print(f"  {station_id} ({state}) - already have it")
            continue

        url = f"{base_url}/{station_id}.csv"
        print(f"  Downloading {station_id} ({state})...")

        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            outfile.write_bytes(resp.content)
            print(f"    saved {outfile.name}")
        except Exception as e:
            print(f"    FAILED: {e}")
            print(f"    download manually: {url}")

    print("\nNOAA download done.")


if __name__ == "__main__":
    print("=" * 50)
    print("  DATA DOWNLOADER")
    print("=" * 50)

    download_m5()
    download_walmart()
    download_noaa()

    print("\n" + "=" * 50)
    print("ALL DOWNLOADS COMPLETE")
    print("=" * 50)
    print(f"\nData folders:")
    print(f"  M5:      {M5_RAW}")
    print(f"  Walmart: {WALMART_RAW}")
    print(f"  NOAA:    {NOAA_RAW}")
    print(f"\nNext: python data/data_pipeline.py")
