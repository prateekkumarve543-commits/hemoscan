"""Dataset verification script for the Hemo Scan project integration.

Reads from the ORIGINAL dataset directory only (read-only). Does not modify
anything in the dataset. Run with: python -I verify_dataset.py <dataset_root>

Outputs:
  - per-class image counts and extension breakdown
  - corrupted / unreadable image detection (Pillow verify + full load)
  - patient-ID prefix analysis from filenames
"""
import sys
import os
import re
from collections import Counter, defaultdict
from PIL import Image, UnidentifiedImageError


def iter_images(root):
    """Yield (class_name, rel_path, abs_path) for every image-ish file."""
    for class_name in sorted(os.listdir(root)):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            abs_path = os.path.join(class_dir, fname)
            if not os.path.isfile(abs_path):
                continue
            rel_path = os.path.join(class_name, fname)
            yield class_name, rel_path, abs_path


def extract_patient_id(fname):
    """Heuristic patient-id extraction from filename.

    Patterns observed:
      - Sap_148 (1).jpg     -> patient 'Sap_148'
      - Sap_148 (10).jpg    -> patient 'Sap_148'
      - Snap_001.jpg        -> patient 'Snap_001'
      - Snap_002 - Copy.jpg -> patient 'Snap_002'
      - Snap_00s2.jpg       -> patient 'Snap_00s2' (letter suffix)
    Strips extension, then trailing ' (N)', ' - Copy', ' - Copy (N)'.
    Keeps the leading alphanumeric + underscore core as the patient id.
    """
    base = os.path.splitext(fname)[0]
    # Remove trailing copy markers and parenthetical duplicates
    base = re.sub(r'\s*-\s*Copy(\s*\(\d+\))?\s*$', '', base, flags=re.IGNORECASE)
    base = re.sub(r'\s*\(\d+\)\s*$', '', base)
    return base


def main():
    if len(sys.argv) < 2:
        print("Usage: python -I verify_dataset.py <dataset_root>")
        sys.exit(2)

    dataset_root = sys.argv[1]
    if not os.path.isdir(dataset_root):
        print(f"ERROR: not a directory: {dataset_root}")
        sys.exit(2)

    classes = defaultdict(list)          # class -> list of (fname, abs_path)
    ext_counter = Counter()
    corrupted = []                       # (class, fname, reason)
    patient_to_classes = defaultdict(set)  # patient -> set of classes
    patient_to_files = defaultdict(list)   # patient -> list of (class, fname)

    total = 0
    for class_name, rel_path, abs_path in iter_images(dataset_root):
        fname = os.path.basename(abs_path)
        ext = os.path.splitext(fname)[1].lower()
        ext_counter[ext] += 1
        classes[class_name].append((fname, abs_path))
        total += 1

        # Patient id
        pid = extract_patient_id(fname)
        patient_to_classes[pid].add(class_name)
        patient_to_files[pid].append((class_name, fname))

        # Image validity
        try:
            with Image.open(abs_path) as im:
                im.verify()  # check header
            # Full pixel load to catch truncation/corruption deeper in file
            with Image.open(abs_path) as im:
                im.load()
                im.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Exception) as e:  # noqa: BLE001
            corrupted.append((class_name, fname, type(e).__name__, str(e)[:120]))

    print("=" * 70)
    print("DATASET VERIFICATION REPORT")
    print("=" * 70)
    print(f"Dataset root: {dataset_root}")
    print(f"Total image files: {total}")
    print()

    print("Extension breakdown:")
    for ext, count in sorted(ext_counter.items()):
        print(f"  {ext or '(none)'}: {count}")
    print()

    print("Per-class counts:")
    grand_total = 0
    for class_name in sorted(classes):
        n = len(classes[class_name])
        grand_total += n
        print(f"  {class_name}: {n}")
    print(f"  TOTAL: {grand_total}")
    print()

    print("Corrupted / unreadable images:")
    if corrupted:
        for class_name, fname, etype, detail in corrupted:
            print(f"  [{class_name}] {fname}  :: {etype}: {detail}")
    else:
        print("  None found — all images open and load cleanly.")
    print()

    print("Patient-ID analysis:")
    print(f"  Unique patient ids: {len(patient_to_classes)}")
    multi_class_patients = {
        p: cls for p, cls in patient_to_classes.items() if len(cls) > 1
    }
    print(f"  Patients appearing in multiple classes: {len(multi_class_patients)}")
    if multi_class_patients:
        for p in sorted(multi_class_patients):
            print(f"    {p}: {sorted(multi_class_patients[p])}")
    print()

    print("Per-patient file counts (top 20 by file count):")
    pid_file_counts = sorted(
        patient_to_files.items(), key=lambda kv: len(kv[1]), reverse=True
    )
    for p, files in pid_file_counts[:20]:
        classes_present = sorted({c for c, _ in files})
        print(f"  {p}: {len(files)} files across classes {classes_present}")


if __name__ == "__main__":
    main()
