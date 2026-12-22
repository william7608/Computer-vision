"""Image lists and splits for PlantVillage (lab photos) and PlantDoc (field photos)."""
import json
import random
from collections import defaultdict
from pathlib import Path

CLASSES = ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
           "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
           "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"]
TITLES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot", "Spider mites",
          "Target spot", "Yellow leaf curl virus", "Mosaic virus", "Healthy"]

# PlantDoc folder -> our class. It has no target spot.
PLANTDOC = {"Tomato leaf bacterial spot": 0, "Tomato Early blight leaf": 1, "Tomato leaf late blight": 2,
            "Tomato mold leaf": 3, "Tomato Septoria leaf spot": 4, "Tomato two spotted spider mites leaf": 5,
            "Tomato leaf yellow virus": 7, "Tomato leaf mosaic virus": 8, "Tomato leaf": 9}


def leaf_id(path, leaf_map):
    """Several photos show the same physical leaf. Photos that share this id must stay
    in one split, otherwise the test set contains leaves the model has already seen."""
    key = path.name.split("___")[-1].rsplit(".", 1)[0].lower().strip()
    for suffix in ("_final_masked", " copy"):
        key = key.replace(suffix, "")
    for entry in leaf_map.get(key, []):
        if entry.startswith(path.parent.name):
            return entry
    return f"{path.parent.name}:{key}"


def plantvillage(root, val_share=0.15, seed=0):
    """{'train': [(path, label)], 'val': ..., 'test': ...}. The test split is the official
    one; validation leaves are carved out of the training split."""
    root = Path(root)
    with open(root / "leaf-map.json", encoding="utf-8") as f:
        leaf_map = json.load(f)
    out = {"train": [], "val": [], "test": []}
    groups, test_leaves = defaultdict(list), set()
    for split in ("test", "train"):
        for line in open(root / f"color_{split}.txt", encoding="utf-8"):
            folder, name = line.strip().split("/")[-2:]
            if folder in CLASSES:
                p = root / "tomato" / folder / name
                item = (p, CLASSES.index(folder))
                if split == "test":
                    out["test"].append(item)
                    test_leaves.add(leaf_id(p, leaf_map))
                elif leaf_id(p, leaf_map) not in test_leaves:      # 5 leaves leak in the official split
                    groups[leaf_id(p, leaf_map)].append(item)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = int(val_share * sum(map(len, groups.values())))
    for k in keys:
        out["val" if len(out["val"]) < n_val else "train"] += groups[k]
    return out


def plantdoc(root):
    """{'train': ..., 'test': ...} following PlantDoc's own split."""
    out = {}
    for split in ("train", "test"):
        out[split] = [(p, label) for folder, label in PLANTDOC.items()
                      for p in sorted((Path(root) / "plantdoc" / split / folder).glob("*"))]
    return out
