"""Reader for the MVTec-style test layout used by MVTec AD and VisA."""
from pathlib import Path


def load_mvtec_samples(root: str, category: str, split: str):
    root = Path(root)
    cat_dir = root / category
    samples = []
    if split == "train":
        good_dir = cat_dir / "train" / "good"
        if not good_dir.is_dir():
            good_dir = cat_dir / "train" / "ok"
        for img_path in sorted(good_dir.iterdir()):
            if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                samples.append({"image_path": str(img_path), "mask_path": None, "label": 0, "defect": "good"})
    else:
        test_dir = cat_dir / "test"
        if not test_dir.is_dir():
            test_dir = cat_dir / "test_public"
        if not test_dir.is_dir():
            raise FileNotFoundError(f"No test or test_public directory found for {cat_dir}")
        gt_roots = [cat_dir / "ground_truth", test_dir / "ground_truth"]
        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir() or defect_dir.name == "ground_truth":
                continue
            is_normal = defect_dir.name in {"good", "ok"}
            for img_path in sorted(defect_dir.iterdir()):
                if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                mask_path = None
                if not is_normal:
                    for gt_root in gt_roots:
                        gt_dir = gt_root / defect_dir.name
                        candidates = [gt_dir / img_path.name]
                        for suffix in [img_path.suffix, ".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG", ".bmp", ".BMP"]:
                            candidates.extend([
                                gt_dir / f"{img_path.stem}{suffix}",
                                gt_dir / f"{img_path.stem}_mask{suffix}",
                            ])
                        for candidate in candidates:
                            if candidate.exists():
                                mask_path = str(candidate)
                                break
                        if mask_path is not None:
                            break
                samples.append({"image_path": str(img_path), "mask_path": mask_path, "label": 0 if is_normal else 1, "defect": defect_dir.name})
    return samples
