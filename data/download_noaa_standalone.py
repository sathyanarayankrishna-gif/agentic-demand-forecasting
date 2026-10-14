"""
NOAA Weather Data Downloader (Standalone)
Downloads GHCN-Daily weather station CSVs for the M5 store states.

Run this from the project root:
    python data/download_noaa_standalone.py

What it downloads:
    6 CSV files (~5-15 MB each) from NOAA's public GHCN-Daily archive.
    Two weather stations per state (CA, TX, WI) to match M5 store locations.

No API key needed - this is free public data.
"""
import os
import sys
import time
import requests
from pathlib import Path

# output folder
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
NOAA_DIR = PROJECT_ROOT / "data" / "raw" / "noaa"
NOAA_DIR.mkdir(parents=True, exist_ok=True)

# 6 stations — 2 per M5 state
STATIONS = {
    "USW00023174": {"state": "CA", "city": "Los Angeles (LAX)"},
    "USW00023234": {"state": "CA", "city": "San Francisco (SFO)"},
    "USW00012918": {"state": "TX", "city": "Houston (IAH)"},
    "USW00013958": {"state": "TX", "city": "Dallas-Fort Worth (DFW)"},
    "USW00014837": {"state": "WI", "city": "Milwaukee (MKE)"},
    "USW00014839": {"state": "WI", "city": "Madison (MSN)"},
}

BASE_URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access"


def download_one(station_id, info):
    """Download a single station CSV."""
    outfile = NOAA_DIR / f"{station_id}.csv"

    if outfile.exists() and outfile.stat().st_size > 1000:
        size_mb = outfile.stat().st_size / (1024 * 1024)
        print(f"  SKIP  {station_id}  {info['state']} - {info['city']}  ({size_mb:.1f} MB already exists)")
        return True

    url = f"{BASE_URL}/{station_id}.csv"
    print(f"  GET   {station_id}  {info['state']} - {info['city']}  ...")

    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            outfile.write_bytes(resp.content)
            size_mb = len(resp.content) / (1024 * 1024)
            print(f"  OK    Saved {size_mb:.1f} MB -> {outfile.name}")
            return True
        except requests.exceptions.Timeout:
            print(f"  RETRY Timeout (attempt {attempt + 1}/3)...")
            time.sleep(5)
        except requests.exceptions.HTTPError as e:
            print(f"  FAIL  HTTP {e.response.status_code}")
            break
        except requests.exceptions.ConnectionError:
            print(f"  RETRY Connection error (attempt {attempt + 1}/3)...")
            time.sleep(5)
        except Exception as e:
            print(f"  FAIL  {e}")
            break

    print(f"\n  >>> MANUAL DOWNLOAD: Open this URL in your browser:")
    print(f"      {url}")
    print(f"      Save it as: {outfile}")
    return False


def main():
    print("=" * 65)
    print("  NOAA GHCN-Daily Weather Data Downloader")
    print("  6 stations | CA, TX, WI | Free public data")
    print("=" * 65)
    print(f"\n  Saving to: {NOAA_DIR}\n")

    success = 0
    failed = 0

    for station_id, info in STATIONS.items():
        if download_one(station_id, info):
            success += 1
        else:
            failed += 1
        time.sleep(1)  # be nice to NOAA servers

    print(f"\n{'=' * 65}")
    print(f"  Done: {success} downloaded, {failed} failed")
    print(f"{'=' * 65}")

    if failed > 0:
        print("\n  For failed downloads, open the URLs above in your browser")
        print(f"  and save the CSVs into: {NOAA_DIR}")
    else:
        print("\n  All weather data ready!")

    # quick check
    print(f"\n  Files in {NOAA_DIR}:")
    for f in sorted(NOAA_DIR.glob("*.csv")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"    {f.name}  ({size_mb:.1f} MB)")

    print(f"\n  Next step: python data/data_pipeline.py")


if __name__ == "__main__":
    main()
