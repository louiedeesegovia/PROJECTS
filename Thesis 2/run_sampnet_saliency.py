import json
from pathlib import Path
import cv2
import numpy as np

cadb_dataset_path = Path.home() / "thesis/Image-Composition-Assessment-Dataset-CADB/SAMPNet/cadb_dataset.py"
source_lines = cadb_dataset_path.read_text(encoding="utf-8").splitlines()

# Extract `def detect_saliency(...):` directly from SAMP-Net's cadb_dataset.py
start_idx = next(i for i, line in enumerate(source_lines) if line.startswith("def detect_saliency("))
end_idx = next(
    (i for i in range(start_idx + 1, len(source_lines)) if source_lines[i] and not source_lines[i][0].isspace()),
    len(source_lines),
)
func_code = "\n".join(source_lines[start_idx:end_idx])
ns = {"cv2": cv2, "np": np}
exec(func_code, ns)
detect_saliency = ns["detect_saliency"]

cadb_images_dir = Path.home() / "thesis/data/CADB_Dataset/images"
meta_path = Path.home() / "thesis/selected_cadb_metadata.json"
out_dir = Path.home() / "thesis/fig3_2_saliency"
out_dir.mkdir(parents=True, exist_ok=True)

with open(meta_path, "r", encoding="utf-8") as f:
    items = [row["image"] for row in json.load(f)]

for img_name in items:
    img_path = cadb_images_dir / img_name
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    sal_map = detect_saliency(rgb, scale=6, q_value=0.95, target_size=(224, 224))
    sal_arr = np.asarray(sal_map, dtype=np.float32)

    np.save(out_dir / f"{Path(img_name).stem}_saliency.npy", sal_arr)
    png_uint8 = np.clip(sal_arr * 255.0, 0, 255).round().astype(np.uint8)
    cv2.imwrite(str(out_dir / f"{Path(img_name).stem}_saliency.png"), png_uint8)

    print(
        f"{img_name:10s} | shape={sal_arr.shape} | "
        f"min={sal_arr.min():.4f} | max={sal_arr.max():.4f} | mean={sal_arr.mean():.4f}"
    )
