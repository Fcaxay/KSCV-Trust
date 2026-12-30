import os

# Must be set before importing datasets or huggingface_hub
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import io
import pickle
import sys
from collections import defaultdict
from typing import Any

import numpy as np
from PIL import Image

from utils import ensure_dir, save_json

SPLIT_COUNTS = {"train": 64, "val": 16, "test": 20}


def _import_hf_datasets():
    """Import HuggingFace `datasets` without being shadowed by local `./datasets`."""
    script_dir = os.path.abspath(os.path.dirname(__file__))
    cwd = os.path.abspath(os.getcwd())
    orig_sys_path = list(sys.path)
    sys.path = [
        p for p in sys.path if os.path.abspath(p or ".") not in (script_dir, cwd)
    ]
    cached = sys.modules.get("datasets")
    if cached is not None:
        cached_file = getattr(cached, "__file__", "") or ""
        cached_paths = [os.path.abspath(p) for p in getattr(cached, "__path__", [])]
        if (cached_file and os.path.abspath(cached_file).startswith(script_dir)) or any(
            p.startswith(script_dir) for p in cached_paths
        ):
            del sys.modules["datasets"]
    try:
        import datasets as hf_datasets

        if not hasattr(hf_datasets, "load_dataset"):
            raise ImportError(
                "HuggingFace 'datasets' package is required (got local package)."
            )
        return hf_datasets
    finally:
        sys.path = orig_sys_path


def _to_rgb_uint8(img: Any, image_size: int) -> np.ndarray:
    """Convert PIL Image, ndarray, bytes, or path into RGB uint8 [H, W, 3]."""
    resample = getattr(Image, "Resampling", Image).BILINEAR
    if isinstance(img, dict):
        if "bytes" in img and img["bytes"] is not None:
            img = Image.open(io.BytesIO(img["bytes"]))
        elif "path" in img and img["path"] is not None:
            img = Image.open(img["path"])
    elif isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    elif isinstance(img, str):
        img = Image.open(img)
    elif isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.shape[0] == image_size and arr.shape[1] == image_size and arr.shape[2] == 3:
            return arr
        img = Image.fromarray(arr)

    if not isinstance(img, Image.Image):
        raise TypeError(f"Unsupported image type: {type(img)}")

    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), resample)
    return np.asarray(img, dtype=np.uint8)


def _save_split_npz(
    data_dir: str,
    split: str,
    images: np.ndarray,
    labels: np.ndarray,
) -> str:
    out_path = os.path.join(data_dir, f"mini_imagenet_{split}.npz")
    np.savez(out_path, images=images, labels=labels)
    return out_path


def _split_and_save_pool(
    class_to_images: dict[Any, list[Any]],
    data_dir: str,
    image_size: int,
    seed: int,
    source_name: str,
) -> dict:
    """Deterministically split 100 classes into 64 train / 16 val / 20 test and save .npz."""
    all_classes = sorted(class_to_images.keys(), key=lambda x: str(x))
    total_expected = sum(SPLIT_COUNTS.values())
    if len(all_classes) != total_expected:
        raise ValueError(
            f"Expected {total_expected} classes, but found {len(all_classes)} from {source_name}."
        )

    rng = np.random.RandomState(seed)
    shuffled_classes = list(all_classes)
    rng.shuffle(shuffled_classes)

    n_train = SPLIT_COUNTS["train"]
    n_val = SPLIT_COUNTS["val"]
    split_classes = {
        "train": shuffled_classes[:n_train],
        "val": shuffled_classes[n_train : n_train + n_val],
        "test": shuffled_classes[n_train + n_val :],
    }

    split_info = {
        "source": source_name,
        "seed": seed,
        "image_size": image_size,
        "splits": {},
    }

    for split_name, cls_list in split_classes.items():
        imgs = []
        lbls = []
        for new_label, orig_cls in enumerate(cls_list):
            for raw_img in class_to_images[orig_cls]:
                imgs.append(_to_rgb_uint8(raw_img, image_size))
                lbls.append(new_label)

        images_arr = np.stack(imgs, axis=0).astype(np.uint8)
        labels_arr = np.asarray(lbls, dtype=np.int64)
        npz_path = _save_split_npz(data_dir, split_name, images_arr, labels_arr)

        split_info["splits"][split_name] = {
            "num_samples": int(len(labels_arr)),
            "num_classes": int(len(cls_list)),
            "label_range": [0, int(len(cls_list) - 1)],
            "file": os.path.basename(npz_path),
        }
        print(
            f"[{split_name}] saved {len(labels_arr)} images across {len(cls_list)} classes -> {npz_path}"
        )

    info_path = os.path.join(data_dir, "split_info.json")
    save_json(split_info, info_path)
    return split_info


def _pick_first_key(sample: dict, candidates: tuple[str, ...]) -> str:
    for key in candidates:
        if key in sample:
            return key
    raise KeyError(f"None of keys {candidates} found in sample keys: {list(sample.keys())}")


def _prepare_from_hf(data_dir: str, image_size: int, seed: int) -> dict:
    hf_datasets = _import_hf_datasets()
    print(f"Loading timm/mini-imagenet via HuggingFace (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')})...")
    ds_dict = hf_datasets.load_dataset("timm/mini-imagenet")

    class_to_images: dict[Any, list[Any]] = defaultdict(list)
    img_key = None
    lbl_key = None

    for split_name in ds_dict.keys():
        ds_split = ds_dict[split_name]
        if len(ds_split) == 0:
            continue
        if img_key is None or lbl_key is None:
            first = ds_split[0]
            img_key = _pick_first_key(first, ("image", "img"))
            lbl_key = _pick_first_key(first, ("label", "labels", "fine_label"))
        for sample in ds_split:
            class_to_images[sample[lbl_key]].append(sample[img_key])

    return _split_and_save_pool(
        class_to_images=class_to_images,
        data_dir=data_dir,
        image_size=image_size,
        seed=seed,
        source_name="hf:timm/mini-imagenet",
    )


def _prepare_from_modelscope(data_dir: str, image_size: int, seed: int) -> dict:
    from modelscope.msdatasets import MsDataset

    print("Loading tany0699/mini_imagenet100 via ModelScope...")
    class_to_images: dict[Any, list[Any]] = defaultdict(list)

    loaded_splits = []
    for candidate_split in ("train", "validation", "val", "test"):
        try:
            ds = MsDataset.load("tany0699/mini_imagenet100", split=candidate_split)
            if ds is not None and len(ds) > 0:
                loaded_splits.append(ds)
        except Exception:
            continue

    if not loaded_splits:
        ds = MsDataset.load("tany0699/mini_imagenet100")
        if hasattr(ds, "keys"):
            for k in ds.keys():
                loaded_splits.append(ds[k])
        else:
            loaded_splits.append(ds)

    img_key = None
    lbl_key = None
    for ds_split in loaded_splits:
        for sample in ds_split:
            if img_key is None or lbl_key is None:
                img_key = _pick_first_key(sample, ("image", "img", "Image:FILE", "file"))
                lbl_key = _pick_first_key(sample, ("label", "labels", "Label", "category"))
            class_to_images[sample[lbl_key]].append(sample[img_key])

    return _split_and_save_pool(
        class_to_images=class_to_images,
        data_dir=data_dir,
        image_size=image_size,
        seed=seed,
        source_name="modelscope:tany0699/mini_imagenet100",
    )


def _prepare_from_local_pkl(
    data_dir: str,
    local_pkl_dir: str,
    image_size: int,
    seed: int,
) -> dict:
    split_files = {
        "train": "mini-imagenet-cache-train.pkl",
        "val": "mini-imagenet-cache-val.pkl",
        "test": "mini-imagenet-cache-test.pkl",
    }

    split_info = {
        "source": f"local_pkl:{os.path.abspath(local_pkl_dir)}",
        "seed": seed,
        "image_size": image_size,
        "splits": {},
    }

    for split_name, fname in split_files.items():
        pkl_path = os.path.join(local_pkl_dir, fname)
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"Missing local cache file: {pkl_path}")

        with open(pkl_path, "rb") as f:
            cache = pickle.load(f, encoding="latin1")

        image_data = cache["image_data"]
        class_dict = cache["class_dict"]
        cls_names = sorted(class_dict.keys())

        imgs = []
        lbls = []
        for new_label, cls_name in enumerate(cls_names):
            for idx in class_dict[cls_name]:
                imgs.append(_to_rgb_uint8(image_data[idx], image_size))
                lbls.append(new_label)

        images_arr = np.stack(imgs, axis=0).astype(np.uint8)
        labels_arr = np.asarray(lbls, dtype=np.int64)
        npz_path = _save_split_npz(data_dir, split_name, images_arr, labels_arr)

        split_info["splits"][split_name] = {
            "num_samples": int(len(labels_arr)),
            "num_classes": int(len(cls_names)),
            "label_range": [0, int(len(cls_names) - 1)],
            "file": os.path.basename(npz_path),
        }
        print(
            f"[{split_name}] saved {len(labels_arr)} images across {len(cls_names)} classes -> {npz_path}"
        )

    info_path = os.path.join(data_dir, "split_info.json")
    save_json(split_info, info_path)
    return split_info


def _all_npz_exist(data_dir: str) -> bool:
    return all(
        os.path.exists(os.path.join(data_dir, f"mini_imagenet_{s}.npz"))
        for s in ("train", "val", "test")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare mini-ImageNet .npz splits")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        choices=["auto", "hf", "modelscope", "local_pkl"],
    )
    parser.add_argument("--local_pkl_dir", type=str, default="./data")
    parser.add_argument("--image_size", type=int, default=84)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.data_dir)

    if args.source == "auto" and _all_npz_exist(args.data_dir) and not args.force:
        print(
            f"All mini-ImageNet .npz splits already exist in '{args.data_dir}'. "
            "Skipping download (use --force to regenerate)."
        )
        return

    if args.source == "hf":
        _prepare_from_hf(args.data_dir, args.image_size, args.seed)
    elif args.source == "modelscope":
        _prepare_from_modelscope(args.data_dir, args.image_size, args.seed)
    elif args.source == "local_pkl":
        _prepare_from_local_pkl(
            args.data_dir, args.local_pkl_dir, args.image_size, args.seed
        )
    else:
        try:
            _prepare_from_hf(args.data_dir, args.image_size, args.seed)
            return
        except Exception as hf_err:
            print(f"[warn] HuggingFace source failed: {hf_err}")
            print("[info] Falling back to ModelScope source...")
        try:
            _prepare_from_modelscope(args.data_dir, args.image_size, args.seed)
            return
        except Exception as ms_err:
            raise RuntimeError(
                "Both HuggingFace ('timm/mini-imagenet') and ModelScope "
                "('tany0699/mini_imagenet100') failed.\n"
                f"ModelScope error: {ms_err}\n"
                "Please manually download mini-imagenet-cache-{train,val,test}.pkl "
                "into a folder and run:\n"
                f"  python prepare_data.py --source local_pkl --local_pkl_dir <dir> --data_dir {args.data_dir}"
            ) from ms_err


if __name__ == "__main__":
    main()
