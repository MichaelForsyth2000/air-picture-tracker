"""Download the TrajAir dataset (CMU AirLab, CC BY 4.0) into data/raw/trajair/.

Fetches the README and the four 7-day subsets (about 100 MB in total) from
figshare and unzips them. Files already present are skipped. The data is
never committed to this repo.

Source: Patrikar, Moon, Oh, Scherer (2022), "Predicting Like A Pilot",
ICRA 2022. https://doi.org/10.1184/R1/14866251
"""
import ssl
import urllib.request
import zipfile

import certifi

from air_picture.data import DATA_DIR

FILES = {
    "README.txt": 28625922,
    "7days1.zip": 28625121,
    "7days2.zip": 28625118,
    "7days3.zip": 28625115,
    "7days4.zip": 28625112,
}
URL = "https://ndownloader.figshare.com/files/{}"


def download(name, file_id):
    target = DATA_DIR / name
    if target.exists() and target.stat().st_size > 0:
        print(f"{name}: already downloaded")
        return target
    print(f"{name}: downloading ...")
    context = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(URL.format(file_id),
                                     headers={"User-Agent": "air-picture-tracker"})
    with urllib.request.urlopen(request, context=context) as response:
        data = response.read()
    if len(data) == 0:
        raise RuntimeError(f"{name}: server returned an empty file")
    target.write_bytes(data)
    print(f"{name}: {len(data) / 1e6:.1f} MB")
    return target


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILES.items():
        path = download(name, file_id)
        if path.suffix == ".zip" and not (DATA_DIR / path.stem).exists():
            print(f"{name}: unzipping")
            with zipfile.ZipFile(path) as z:
                z.extractall(DATA_DIR)
    print("Done. Data is in", DATA_DIR)


if __name__ == "__main__":
    main()
    