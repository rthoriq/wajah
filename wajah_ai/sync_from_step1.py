"""
Sync dari Step 1 (step-1-wajah-ai) ke folder Step 2 (freepik_generate).

Alur:
1. Scan semua batch approved di step-1-wajah-ai/data/dataset/
2. Copy gambar ke wajah_ai/{gender}/{age}/{part}/
3. Mapping: telinga -> kuping (sesuai konvensi Step 2)
4. Anti-duplikasi via hash log

Penggunaan:
    python sync_from_step1.py
    python sync_from_step1.py --dry-run       # Preview tanpa copy
    python sync_from_step1.py --clear          # Hapus semua gambar lama di folder Step 2
"""

import os
import sys
import shutil
import hashlib
import json
from datetime import datetime

# ============================================================
# KONFIGURASI PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEP1_DIR = os.path.join(os.path.dirname(BASE_DIR), "step-1-wajah-ai")
STEP1_DATASET = os.path.join(STEP1_DIR, "data", "dataset")
SYNC_LOG = os.path.join(BASE_DIR, "_sync_log.json")

# Folder output Step 2 (yang dibaca freepik_generate.py)
# Format: wajah_ai/{gender}/{age}/{part}/
GENDERS = ["pria", "wanita"]
AGES = ["25-39", "40-65"]

# Mapping nama bagian: Step 1 (teman) -> Step 2 (kamu)
PART_MAP = {
    "hidung": "hidung",
    "mata": "mata",
    "bibir": "bibir",
    "dagu": "dagu",
    "rambut": "rambut",
    "telinga": "kuping",   # <-- perbedaan utama
    "baju": "baju",
}

EXTENSIONS = (".jpg", ".jpeg", ".png")


# ============================================================
# HELPER
# ============================================================

def file_hash(path):
    """MD5 hash file untuk anti-duplikasi."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sync_log():
    if os.path.exists(SYNC_LOG):
        with open(SYNC_LOG, "r") as f:
            return json.load(f)
    return {"synced_hashes": [], "last_sync": None, "total_synced": 0}


def save_sync_log(log):
    with open(SYNC_LOG, "w") as f:
        json.dump(log, f, indent=2)


def make_step2_name(gender, age, part_step2, number, ext=".jpg"):
    """
    Format nama file sesuai konvensi lama Step 2.
    Contoh: M25_001_hidung.jpg, W40_003_kuping.jpg
    """
    gender_code = "M" if gender == "pria" else "W"
    age_code = "25" if age == "25-39" else "40"
    return f"{gender_code}{age_code}_{number:03d}_{part_step2}{ext}"


def get_next_number(target_dir):
    """Cari nomor file berikutnya di folder target."""
    if not os.path.exists(target_dir):
        return 1
    existing = [f for f in os.listdir(target_dir) if f.lower().endswith(EXTENSIONS)]
    if not existing:
        return 1
    # Extract nomor dari nama file: X25_001_part.jpg -> 001
    numbers = []
    for f in existing:
        parts = f.replace(".jpg", "").replace(".jpeg", "").replace(".png", "").split("_")
        for p in parts:
            if p.isdigit():
                numbers.append(int(p))
                break
    return max(numbers) + 1 if numbers else len(existing) + 1


# ============================================================
# SCAN STEP 1 DATASET
# ============================================================

def scan_step1():
    """
    Scan semua file approved di step-1-wajah-ai/data/dataset/.
    Returns list of dicts: [{path, gender, age, part_step1, filename}, ...]
    """
    results = []

    if not os.path.exists(STEP1_DATASET):
        print(f"ERROR: Folder Step 1 dataset tidak ditemukan: {STEP1_DATASET}")
        return results

    # Scan: batch_N/{gender}/{age}/approved/{part}/
    for batch_name in sorted(os.listdir(STEP1_DATASET)):
        batch_path = os.path.join(STEP1_DATASET, batch_name)
        if not os.path.isdir(batch_path) or not batch_name.startswith("batch_"):
            continue

        for gender in GENDERS:
            for age in AGES:
                approved_dir = os.path.join(batch_path, gender, age, "approved")
                if not os.path.isdir(approved_dir):
                    continue

                for part_step1 in PART_MAP.keys():
                    part_dir = os.path.join(approved_dir, part_step1)
                    if not os.path.isdir(part_dir):
                        continue

                    for fname in sorted(os.listdir(part_dir)):
                        if fname.lower().endswith(EXTENSIONS):
                            results.append({
                                "path": os.path.join(part_dir, fname),
                                "gender": gender,
                                "age": age,
                                "part_step1": part_step1,
                                "batch": batch_name,
                                "filename": fname,
                            })

    return results


# ============================================================
# SYNC
# ============================================================

def sync(dry_run=False):
    print("=" * 60)
    print("SYNC: Step 1 -> Step 2")
    print("=" * 60)
    print(f"  Sumber : {STEP1_DATASET}")
    print(f"  Tujuan : {BASE_DIR}/{{gender}}/{{age}}/{{part}}/")
    print(f"  Mapping: telinga -> kuping")
    if dry_run:
        print(f"  MODE   : DRY RUN (tidak ada file yang dicopy)")
    print()

    # Scan semua file approved dari Step 1
    files = scan_step1()
    if not files:
        print("Tidak ada file approved di Step 1 dataset.")
        return

    print(f"Ditemukan {len(files)} file approved di Step 1.\n")

    # Load sync log
    sync_log = load_sync_log()
    synced_set = set(sync_log["synced_hashes"])

    # Counter per target folder
    counters = {}
    copied = 0
    skipped_dup = 0
    skipped_exists = 0

    for item in files:
        gender = item["gender"]
        age = item["age"]
        part_step1 = item["part_step1"]
        part_step2 = PART_MAP[part_step1]

        # Target folder
        target_dir = os.path.join(BASE_DIR, gender, age, part_step2)

        # Anti-duplikasi via hash
        fhash = file_hash(item["path"])
        if fhash in synced_set:
            skipped_dup += 1
            continue

        # Cari nomor berikutnya
        counter_key = f"{gender}/{age}/{part_step2}"
        if counter_key not in counters:
            counters[counter_key] = get_next_number(target_dir)

        number = counters[counter_key]
        ext = os.path.splitext(item["filename"])[1].lower() or ".jpg"
        new_name = make_step2_name(gender, age, part_step2, number, ext)
        target_path = os.path.join(target_dir, new_name)

        # Safety: skip jika file sudah ada
        if os.path.exists(target_path):
            skipped_exists += 1
            counters[counter_key] += 1
            continue

        if dry_run:
            print(f"  [PREVIEW] {item['batch']}/{part_step1}/{item['filename']}")
            print(f"         -> {gender}/{age}/{part_step2}/{new_name}")
        else:
            os.makedirs(target_dir, exist_ok=True)
            shutil.copy2(item["path"], target_path)
            synced_set.add(fhash)
            print(f"  [COPY] {item['filename']} -> {gender}/{age}/{part_step2}/{new_name}")

        counters[counter_key] = number + 1
        copied += 1

    # Simpan sync log
    if not dry_run and copied > 0:
        sync_log["synced_hashes"] = list(synced_set)
        sync_log["last_sync"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sync_log["total_synced"] = sync_log.get("total_synced", 0) + copied
        save_sync_log(sync_log)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"SUMMARY:")
    print(f"  Dicopy       : {copied} file")
    print(f"  Skip duplikat: {skipped_dup}")
    print(f"  Skip existing: {skipped_exists}")
    print(f"  Total di log : {len(synced_set)}")
    print(f"{'=' * 60}")

    if copied > 0 and not dry_run:
        print(f"\nFile sudah tersedia untuk freepik_generate.py!")
        print(f"Jalankan: python freepik_generate.py")


# ============================================================
# CLEAR
# ============================================================

def clear_step2_folders():
    """Hapus semua gambar di folder Step 2 (untuk reset)."""
    print("CLEAR: Menghapus semua gambar di folder Step 2...")
    removed = 0
    for gender in GENDERS:
        for age in AGES:
            for part in PART_MAP.values():
                target_dir = os.path.join(BASE_DIR, gender, age, part)
                if os.path.isdir(target_dir):
                    for f in os.listdir(target_dir):
                        if f.lower().endswith(EXTENSIONS):
                            os.remove(os.path.join(target_dir, f))
                            removed += 1
    # Reset sync log
    if os.path.exists(SYNC_LOG):
        os.remove(SYNC_LOG)
    print(f"  Dihapus: {removed} file")
    print(f"  Sync log direset.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    if "--clear" in sys.argv:
        confirm = input("Yakin hapus semua gambar Step 2? (y/n): ")
        if confirm.lower() == "y":
            clear_step2_folders()
        else:
            print("Dibatalkan.")
    elif "--dry-run" in sys.argv:
        sync(dry_run=True)
    else:
        sync(dry_run=False)
