from pathlib import Path
import random
import shutil

SRC_DIR = Path("dataset_100")
OUT_DIR = Path("dataset2")
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.1
TEST_RATIO = 0.2

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(SEED)

def make_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def copy_files(files, target_dir: Path):
    make_dir(target_dir)
    for f in files:
        shutil.copy2(f, target_dir / f.name)

class_dirs = [p for p in SRC_DIR.iterdir() if p.is_dir()]
class_dirs = sorted(class_dirs)

for split in ["train", "val", "test"]:
    make_dir(OUT_DIR / split)

for class_dir in class_dirs:
    files = [
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    ]

    random.shuffle(files)

    n = len(files)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    print(f"{class_dir.name}: total={n}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

    copy_files(train_files, OUT_DIR / "train" / class_dir.name)
    copy_files(val_files, OUT_DIR / "val" / class_dir.name)
    copy_files(test_files, OUT_DIR / "test" / class_dir.name)

print("\nDone.")