"""Download the evaluation data: 24 Kodak images and 7 phone RAW files (CC0)."""
import urllib.parse
import urllib.request
from pathlib import Path

KODAK = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
PIXLS = "https://raw.pixls.us/getfile.php/"
DNG = {"pixel3a": "3496/nice/Google - Pixel 3a - 16bit (4:3).dng",
       "pixel4a": "4176/nice/Google - Pixel 4a - 16bit (4:3).dng",
       "pixel6pro": "5961/nice/Google - Pixel 6 Pro - 16bit (4:3).dng",
       "iphonese": "1207/nice/Apple - iPhone SE - 16bit (4:3).dng",
       "iphonexs": "3372/nice/Apple - iPhone XS - 16bit (4:3).dng",
       "galaxys10": "3552/nice/Samsung - SM-G973F - 12bit (4:3).dng",
       "p30pro": "3060/nice/HUAWEI - VOG-L29 - 16bit (4:3).dng"}


def get(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "isp-course-project/1.0"})
        path.write_bytes(urllib.request.urlopen(req).read())
        print(path)


if __name__ == "__main__":
    for i in range(1, 25):
        get(KODAK.format(i), Path(f"data/kodak/kodim{i:02d}.png"))
    for name, p in DNG.items():
        get(PIXLS + urllib.parse.quote(p, safe="/:()"), Path(f"data/dng/{name}.dng"))
