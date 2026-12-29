"""Download LFW (or use your own folder) and build 700/150/150 pairs per class."""
import argparse, json, random
from pathlib import Path

import cv2
from common import preprocess

p = argparse.ArgumentParser()
p.add_argument("--source", help="folder laid out as <person>/<image>.jpg (default: download LFW)")
args = p.parse_args()
random.seed(42)

if args.source:
    source = Path(args.source)
else:
    from sklearn.datasets import fetch_lfw_people
    print("Downloading LFW (first run only)...")
    fetch_lfw_people(data_home="data", min_faces_per_person=70)
    source = Path("data/lfw_home/lfw_funneled")

people = sorted(d for d in source.iterdir() if d.is_dir() and len(list(d.glob("*.jpg"))) >= 2)
random.shuffle(people)
if len(people) < 14:
    raise SystemExit("Need at least 14 people with 2 or more .jpg images each.")

# Split by PERSON so test identities are never seen in training
a, b = int(0.70 * len(people)), int(0.85 * len(people))
splits = {"train": (people[:a], 700), "val": (people[a:b], 150), "test": (people[b:], 150)}

out_dir = Path("data/faces")
cache = {}


def face(path):
    if path not in cache:
        img = preprocess(cv2.imread(str(path)), check_blur=True)
        cache[path] = None
        if img is not None:
            dest = out_dir / path.parent.name / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cache[path] = str(dest)
    return cache[path]


pairs = {}
for name, (group, n) in splits.items():
    imgs = {d: [f for f in (face(x) for x in sorted(d.glob("*.jpg"))[:30]) if f] for d in group}
    multi = [d for d in group if len(imgs[d]) >= 2]
    anyone = [d for d in group if imgs[d]]
    if not multi or len(anyone) < 2:
        raise SystemExit(f"Not enough usable images in the {name} split.")
    result = []
    for label in (0, 1):
        seen, tries = set(), 0
        while len(seen) < n and tries < n * 100:
            tries += 1
            if label == 0:
                pair = random.sample(imgs[random.choice(multi)], 2)
            else:
                pair = [random.choice(imgs[d]) for d in random.sample(anyone, 2)]
            seen.add(tuple(sorted(pair)))
        result += [[x, y, label] for x, y in sorted(seen)]
    pairs[name] = result
    print(f"{name}: {len(result)} pairs from {len(group)} people")

Path("data/pairs.json").write_text(json.dumps(pairs))
