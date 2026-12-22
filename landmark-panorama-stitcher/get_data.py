"""Download the source panoramas (evaluation) and OpenCV's real photo sets into data/."""
import urllib.request
from pathlib import Path

COMMONS = "https://upload.wikimedia.org/wikipedia/commons/"
SCENES = {"giza360": "3/32/Giza_pyramid_complex_-_360.jpg", "alexandria": "d/d2/Alexandria_panorama.jpg",
          "sphinx": "c/c0/Sphinx_and_the_Great_Pyramid_of_Giza_panorama.jpg",
          "pyramids": "d/d6/All_pyramids_of_Giza_panorama_2.jpg"}
OPENCV = "https://github.com/opencv/opencv_extra/raw/4.x/testdata/stitching/"
SETS = {"boat": [f"boat{i}.jpg" for i in range(1, 7)], "budapest": [f"budapest{i}.jpg" for i in range(1, 7)],
        "newspaper": [f"newspaper{i}.jpg" for i in range(1, 5)], "prague": ["prague1.jpg", "prague2.jpg"],
        "aqueduct": ["s1.jpg", "s2.jpg"]}


def get(url, path):
    path = Path(path)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "panorama-stitcher-course-project/1.0"})
    path.write_bytes(urllib.request.urlopen(req).read())
    print(path)


if __name__ == "__main__":
    for name, url in SCENES.items():
        get(COMMONS + url, f"data/{name}.jpg")
    for name, files in SETS.items():
        for f in files:
            get(OPENCV + f, f"data/real/{name}/{f}")
