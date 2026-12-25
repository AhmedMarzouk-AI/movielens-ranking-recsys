"""Download MovieLens-1M into data/ml-1m."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    if (data / "ml-1m" / "ratings.dat").exists():
        print("already present: data/ml-1m")
        return
    archive = data / "ml-1m.zip"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data)
    archive.unlink()
    print("wrote data/ml-1m")


if __name__ == "__main__":
    main()
