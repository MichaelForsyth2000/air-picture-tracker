"""Download FAA AIM chapter 4 sections (public domain, US government work) into data/raw/aim/.

Only the sections the analyst assistant needs: 4-1 services to pilots,
4-3 airport operations (traffic patterns), 4-4 clearances and separation,
4-5 surveillance systems (radar, ADS-B). Never committed.
"""
import ssl
import urllib.request

import certifi

from air_picture.rag import AIM_DIR, AIM_SECTIONS, AIM_URL


def main():
    AIM_DIR.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    for section, title in AIM_SECTIONS.items():
        target = AIM_DIR / f"aim_{section}.html"
        if target.exists() and target.stat().st_size > 0:
            print(f"AIM {section} {title}: already downloaded")
            continue
        url = AIM_URL.format(section.split("-")[1])
        request = urllib.request.Request(url, headers={"User-Agent": "air-picture-tracker"})
        with urllib.request.urlopen(request, context=context) as response:
            data = response.read()
        target.write_bytes(data)
        print(f"AIM {section} {title}: {len(data) / 1e3:.0f} kB")
    print("Done:", AIM_DIR)


if __name__ == "__main__":
    main()