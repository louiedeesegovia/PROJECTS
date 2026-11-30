import json
from pathlib import Path
import numpy as np

cadb_dir = Path.home() / "thesis/data/CADB_Dataset"
resnet_preds_path = Path.home() / "thesis/results/resnet18_sched_s0/test_preds.json"
regnet_preds_path = (
    Path.home()
    / "thesis/Image-Composition-Assessment-Dataset-CADB/SAMPNet/runs_sched/regnet_x_3_2gf_p0_final_s0/test_preds.json"
)

with open(cadb_dir / "composition_scores.json", "r", encoding="utf-8") as f:
    raw_scores = json.load(f)


def gt_mean_from_cadb(img_name: str):
    entry = raw_scores.get(img_name)
    if isinstance(entry, dict):
        for k in ("scores", "ratings", "annotator_scores", "individual_scores"):
            if k in entry and isinstance(entry[k], list) and len(entry[k]) > 0:
                return float(np.mean(entry[k]))
        for k in ("mean_score", "gt", "score"):
            if k in entry and isinstance(entry[k], (int, float)):
                return float(entry[k])
    elif isinstance(entry, list) and len(entry) > 0:
        if len(entry) == 5:
            return float(np.mean(entry))
        return float(np.mean(entry[:5]))
    return None


def extract_pred_map(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        print(f"[{path.name}] top-level keys: {list(data.keys())}")
        imgs = data.get("image") or data.get("images") or data.get("img") or []
        preds = (
            data.get("pred")
            or data.get("preds")
            or data.get("predictions")
            or data.get("pred_score")
            or data.get("scores")
            or []
        )
        gts = data.get("gt") or data.get("targets") or data.get("labels") or data.get("mean_score")

        out = {}
        for idx, img in enumerate(imgs):
            img_name = Path(img).name
            p_raw = preds[idx]
            if isinstance(p_raw, list):
                # Score distribution over 1..5 -> expected mean score
                k_vals = np.arange(1, len(p_raw) + 1, dtype=np.float64)
                p_val = float(np.dot(p_raw, k_vals))
            else:
                p_val = float(p_raw)

            g_val = None
            if gts is not None and idx < len(gts):
                g_raw = gts[idx]
                if isinstance(g_raw, list):
                    k_vals = np.arange(1, len(g_raw) + 1, dtype=np.float64)
                    g_val = float(np.dot(g_raw, k_vals))
                else:
                    g_val = float(g_raw)
            if g_val is None:
                g_val = gt_mean_from_cadb(img_name)

            if g_val is not None:
                out[img_name] = (g_val, p_val)
        return out

    raise ValueError(f"Unexpected JSON structure in {path}: {type(data)}")


res_map = extract_pred_map(resnet_preds_path)
reg_map = extract_pred_map(regnet_preds_path)

rows = []
for img in sorted(set(res_map) & set(reg_map)):
    gt, p_res = res_map[img]
    gt2, p_reg = reg_map[img]
    # Use GT from CADB composition_scores.json if available so both are identical
    gt_cadb = gt_mean_from_cadb(img)
    gt_use = gt_cadb if gt_cadb is not None else gt
    e_res = abs(p_res - gt_use)
    e_reg = abs(p_reg - gt_use)
    rows.append((img, gt_use, p_res, p_reg, e_res, e_reg))

print(f"\nMatched {len(rows)} test images for seed 0.\n")

both_close = sorted(rows, key=lambda r: max(r[4], r[5]))[:12]
print("=== 1. BOTH CLOSE TO GROUND TRUTH (smallest max error) ===")
for r in both_close:
    print(f"  {r[0]:10s} | GT={r[1]:.2f} | ResNet-18={r[2]:.2f} (err={r[4]:.2f}) | RegNetX-3.2GF={r[3]:.2f} (err={r[5]:.2f})")

reg_better = sorted(rows, key=lambda r: (r[4] - r[5]), reverse=True)[:12]
print("\n=== 2. REGNETX-3.2GF CLEARLY BETTER (largest ResNet err - RegNet err) ===")
for r in reg_better:
    print(f"  {r[0]:10s} | GT={r[1]:.2f} | ResNet-18={r[2]:.2f} (err={r[4]:.2f}) | RegNetX-3.2GF={r[3]:.2f} (err={r[5]:.2f})")

res_better = sorted(rows, key=lambda r: (r[5] - r[4]), reverse=True)[:12]
print("\n=== 3. RESNET-18 CLEARLY BETTER (largest RegNet err - ResNet err) ===")
for r in res_better:
    print(f"  {r[0]:10s} | GT={r[1]:.2f} | ResNet-18={r[2]:.2f} (err={r[4]:.2f}) | RegNetX-3.2GF={r[3]:.2f} (err={r[5]:.2f})")
