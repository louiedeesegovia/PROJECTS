import json
from pathlib import Path

cadb_dir = Path.home() / "thesis/data/CADB_Dataset"
selected_images = [
    "12.jpg",
    "5511.jpg",
    "5624.jpg",
    "6421.jpg",  # swapped in as a "static" scene from scene_categories.json
    "6341.jpg",
    "8768.jpg",
    "8824.jpg",
]

with open(cadb_dir / "scene_categories.json", "r", encoding="utf-8") as f:
    scene_categories = json.load(f)

with open(cadb_dir / "composition_scores.json", "r", encoding="utf-8") as f:
    composition_scores = json.load(f)


def extract_five_ratings(entry):
    if entry is None:
        return None
    if isinstance(entry, dict):
        # Common key patterns if dict-based; inspect sample output if different
        for key in ("scores", "ratings", "annotator_scores", "individual_scores"):
            if key in entry and isinstance(entry[key], (list, tuple)) and len(entry[key]) == 5:
                return [float(x) for x in entry[key]]
        return None
    if isinstance(entry, (list, tuple)):
        if len(entry) == 5:
            return [float(x) for x in entry]
        # If an extra value (e.g. mean score) is included alongside 5 ratings,
        # inspect sample output first before slicing.
    return None


results = []
for img in selected_images:
    category = scene_categories.get(img, "UNKNOWN")
    raw_entry = composition_scores.get(img)
    ratings = extract_five_ratings(raw_entry)
    mean_score = (sum(ratings) / 5.0) if (ratings and len(ratings) == 5) else None

    record = {
        "image": img,
        "category": category,
        "ratings": ratings,
        "mean_score": round(mean_score, 4) if mean_score is not None else None,
        "raw_entry": raw_entry if ratings is None else None,
    }
    results.append(record)
    print(f"{img:10s} | cat={category:14s} | ratings={ratings} | s={record['mean_score']}")

out_path = Path.home() / "thesis/selected_cadb_metadata.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")
