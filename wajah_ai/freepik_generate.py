"""
Step 2 — Otomasi Freepik Pikaso AI Image Generator.

Alur per batch:
1. Upload 7 referensi acak (mix & match)
2. Generate 5 gambar (tunggu tombol Generate aktif antar generate + jeda 10 detik)
3. Cooldown 90 detik setelah generate ke-5 selesai
4. Download 5 gambar dari history → seleksi 3 terbaik (skip duplikat)
5. Ganti referensi baru → ulangi

Penggunaan:
    python freepik_generate.py
    python freepik_generate.py --gender wanita --age 25-39
    python freepik_generate.py --batch 5
    python freepik_generate.py --batch 6 --gender pria --age 40-65
"""

import os
import sys
import random
import shutil
import time
import json
import base64
import argparse
from datetime import datetime

# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_DIR = os.path.join(BASE_DIR, "_batch_upload")
REVIEW_DIR = os.path.join(BASE_DIR, "Face Pending Review")
TEMP_DIR = os.path.join(BASE_DIR, "_temp_generate")
COMBO_LOG = os.path.join(BASE_DIR, "kombinasi_log.json")

BRAVE_PATH = r"C:\Users\USER\AppData\Local\BraveSoftware\Brave-Browser\Application\brave.exe"
FREEPIK_URL = "https://www.freepik.com/pikaso/ai-image-generator"

CATEGORIES = ["hidung", "mata", "bibir", "dagu", "rambut", "kuping", "baju"]
GENERATES_PER_REF = 5   # Generate 5 gambar per set referensi
KEEP_BEST = 3           # Simpan 3 terbaik
COOLDOWN = 120           # Cooldown 120 detik setelah generate ke-5 selesai
FREEPIK_PROJECT = "Personal project"  # Nama project di Freepik (bisa diganti via --project)

PROMPT = """Edit this photo so the person is facing straight toward the camera, looking directly forward.
Create an clothing design that retains a slight resemblance (around 20%) to the original reference, while ensuring the overall result is clearly different. Avoid directly copying any specific elements, but allow subtle similarities in mood, structure, or style. Modify key aspects such as shape.
Create a nose design that is distinct from the original reference 50%. Do not replicate or closely resemble any elements from the source.
the background to a #e1e1e1 STUDIO WALL COLOR #e1e1e1
Make it look like it was shot on iPhone 16, Realistic smartphone portrait processing, Slight natural noise, Mild sharpening typical of phone cameras, Natural HDR effect, Not overly clean or studio-perfect, Photorealistic, high detail, natural skin tones, no heavy retouching, no text, no watermark, no logo, no extra people, no visual artifacts, no uncanny or distorted features. no wearing glasses and no hands should be visible in the frame"""


# ============================================================
# FUNGSI HELPER
# ============================================================

def load_combo_log():
    if os.path.exists(COMBO_LOG):
        with open(COMBO_LOG, "r") as f:
            return json.load(f)
    return []


def save_combo_log(log):
    with open(COMBO_LOG, "w") as f:
        json.dump(log, f, indent=2)


def prepare_batch(gender=None, age=None):
    if gender is None:
        gender = random.choice(["wanita", "pria"])
    if age is None:
        age = random.choice(["25-39", "40-65"])

    if os.path.exists(BATCH_DIR):
        shutil.rmtree(BATCH_DIR)
    os.makedirs(BATCH_DIR)

    combo_log = load_combo_log()

    for attempt in range(50):
        selected = {}
        valid = True

        for cat in CATEGORIES:
            cat_dir = os.path.join(BASE_DIR, gender, age, cat)
            if not os.path.exists(cat_dir) or not os.listdir(cat_dir):
                cat_dir = os.path.join(BASE_DIR, gender, "25-39", cat)

            files = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')]
            if not files:
                valid = False
                break

            chosen = random.choice(files)
            selected[cat] = {"file": chosen, "path": os.path.join(cat_dir, chosen)}

        if not valid:
            continue

        combo_key = "|".join(f"{cat}:{selected[cat]['file']}" for cat in CATEGORIES)
        if combo_key in combo_log:
            continue

        batch_files = []
        for cat in CATEGORIES:
            src = selected[cat]["path"]
            dst = os.path.join(BATCH_DIR, f"{cat}_{selected[cat]['file']}")
            shutil.copy2(src, dst)
            batch_files.append(dst)

        combo_log.append(combo_key)
        save_combo_log(combo_log)

        print(f"  Kombinasi baru:")
        print(f"  Gender: {gender}, Usia: {age}")
        for cat in CATEGORIES:
            print(f"    {cat:8s} -> {selected[cat]['file']}")

        return batch_files, gender, age

    print("  ERROR: Tidak bisa menemukan kombinasi baru!")
    return None, gender, age


def download_generated_image(page, imgs_before, save_path):
    """Download gambar baru dari Freepik setelah generate."""
    try:
        img_url = page.evaluate("""
            (oldSrcs) => {
                const oldSet = new Set(oldSrcs);
                const imgs = document.querySelectorAll('img');
                let bestImg = null;
                let maxArea = 0;

                for (const img of imgs) {
                    if (!img.src || oldSet.has(img.src)) continue;
                    const rect = img.getBoundingClientRect();
                    const area = rect.width * rect.height;
                    if (area > maxArea && rect.width > 100 && rect.height > 100) {
                        maxArea = area;
                        bestImg = img;
                    }
                }

                if (!bestImg) {
                    maxArea = 0;
                    for (const img of imgs) {
                        const rect = img.getBoundingClientRect();
                        const area = rect.width * rect.height;
                        if (area > maxArea && rect.width > 300 && rect.height > 400) {
                            maxArea = area;
                            bestImg = img;
                        }
                    }
                }

                return bestImg ? bestImg.src : null;
            }
        """, imgs_before)

        if not img_url:
            return False

        img_base64 = page.evaluate("""
            async (url) => {
                try {
                    const resp = await fetch(url);
                    const blob = await resp.blob();
                    return await new Promise((resolve) => {
                        const reader = new FileReader();
                        reader.onloadend = () => resolve(reader.result.split(',')[1]);
                        reader.readAsDataURL(blob);
                    });
                } catch(e) {
                    return null;
                }
            }
        """, img_url)

        if img_base64:
            img_bytes = base64.b64decode(img_base64)
            with open(save_path, "wb") as f:
                f.write(img_bytes)
            file_size_kb = len(img_bytes) / 1024
            print(f"    Disimpan: {os.path.basename(save_path)} ({file_size_kb:.0f} KB)")
            return True

    except Exception as e:
        print(f"    Download error: {e}")

    return False


def select_best_images(temp_dir, review_dir, gender, age, keep=3):
    """
    Seleksi N gambar terbaik. Kriteria:
    1. Skip duplikat (hash sama)
    2. Skip gambar terlalu kecil (< 10 KB = kemungkinan corrupt/kosong)
    3. Skip gambar terlalu besar (> 50 MB = kemungkinan error)
    4. Sort berdasarkan ukuran file (terbesar = kualitas terbaik)
    5. Simpan ke sub-folder gender/age di Face Pending Review
    """
    import hashlib

    files = [f for f in os.listdir(temp_dir) if f.endswith('.png')]

    if not files:
        print("  Tidak ada gambar untuk diseleksi.")
        return 0

    # Hitung hash + ukuran setiap file
    files_info = []
    for f in files:
        path = os.path.join(temp_dir, f)
        size = os.path.getsize(path)
        with open(path, "rb") as fp:
            file_hash = hashlib.md5(fp.read()).hexdigest()
        files_info.append((f, path, size, file_hash))

    # Filter: hapus duplikat + gambar corrupt
    seen_hashes = set()
    unique_files = []
    for f, path, size, h in files_info:
        size_kb = size / 1024

        if h in seen_hashes:
            print(f"    ⚠️ Duplikat dibuang: {f}")
            continue

        if size_kb < 10:
            print(f"    ⚠️ Terlalu kecil ({size_kb:.0f} KB), dibuang: {f}")
            continue

        if size_kb > 50000:
            print(f"    ⚠️ Terlalu besar ({size_kb:.0f} KB), dibuang: {f}")
            continue

        seen_hashes.add(h)
        unique_files.append((f, path, size, h))

    # Sort berdasarkan ukuran file (terbesar dulu = kualitas terbaik)
    unique_files.sort(key=lambda x: x[2], reverse=True)

    # Buat sub-folder gender/age di Face Pending Review
    dest_dir = os.path.join(review_dir, gender, age)
    os.makedirs(dest_dir, exist_ok=True)

    print(f"\n  Seleksi {keep} terbaik dari {len(unique_files)} gambar unik (dari {len(files)} total):")
    print(f"  Folder tujuan: {dest_dir}")
    saved = 0
    for i, (name, path, size, h) in enumerate(unique_files):
        size_kb = size / 1024
        if saved < keep:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_name = f"face_{gender}_{age}_{timestamp}_{saved+1}.png"
            dest = os.path.join(dest_dir, dest_name)
            shutil.copy2(path, dest)
            print(f"    ✅ #{saved+1} {name} ({size_kb:.0f} KB) → {dest_name}")
            saved += 1
            time.sleep(2)
        else:
            print(f"    ❌ #{i+1} {name} ({size_kb:.0f} KB) → DIBUANG")

    return saved


# ============================================================
# MAIN SESSION
# ============================================================

def _select_or_create_project(page, project_name):
    """
    Pilih project di Freepik Pikaso. Jika tidak ada, buat baru.
    """
    # Klik dropdown project (biasanya "Personal project")
    proj_selector = page.locator("button:has-text('Personal project')").first
    if not proj_selector.is_visible(timeout=5000):
        # Coba selector alternatif
        proj_selector = page.locator("button:has-text('project')").first
    proj_selector.click()
    time.sleep(2)

    # Coba cari project yang sudah ada
    target = page.locator(f"text={project_name}").first
    if target.is_visible(timeout=3000):
        target.click()
        time.sleep(2)
        print(f"  Project '{project_name}' dipilih ✅")
        return True

    # Project tidak ada — buat baru
    print(f"  Project '{project_name}' tidak ditemukan, membuat baru...")

    # Cari tombol create/new project
    create_btn = page.locator("button:has-text('Create'), button:has-text('New'), button:has-text('Add project'), a:has-text('Create'), a:has-text('New project')").first
    if create_btn.is_visible(timeout=3000):
        create_btn.click()
        time.sleep(2)

        # Isi nama project
        name_input = page.locator("input[type='text'], input[placeholder*='name'], input[placeholder*='Name'], input[placeholder*='project']").first
        if name_input.is_visible(timeout=3000):
            name_input.fill(project_name)
            time.sleep(1)

            # Konfirmasi buat project
            confirm_btn = page.locator("button:has-text('Create'), button:has-text('Save'), button:has-text('OK'), button:has-text('Confirm')").first
            if confirm_btn.is_visible(timeout=3000):
                confirm_btn.click()
                time.sleep(3)
                print(f"  Project '{project_name}' dibuat ✅")
                return True

    # Fallback: coba klik langsung jika muncul di list
    target_retry = page.locator(f"text={project_name}").first
    if target_retry.is_visible(timeout=2000):
        target_retry.click()
        time.sleep(2)
        print(f"  Project '{project_name}' dipilih ✅")
        return True

    print(f"  ❌ Gagal membuat project '{project_name}'")
    return False


def run_freepik_session(batch_count=5, gender=None, age=None, freepik_project=None, output_dir=None):
    from playwright.sync_api import sync_playwright

    freepik_project = freepik_project or FREEPIK_PROJECT
    review_dir = output_dir or REVIEW_DIR
    os.makedirs(review_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 2 — Freepik Pikaso AI Image Generator")
    print("=" * 60)
    print(f"Target: {batch_count} set referensi")
    print(f"Per set: {GENERATES_PER_REF} generate → simpan {KEEP_BEST} terbaik")
    print(f"Total gambar: ~{batch_count * KEEP_BEST} gambar")
    print(f"Cooldown: {COOLDOWN}s setelah generate ke-5")
    print()

    with sync_playwright() as p:
        user_data_dir = os.path.join(BASE_DIR, "_browser_profile")
        os.makedirs(user_data_dir, exist_ok=True)

        context = p.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            executable_path=BRAVE_PATH,
            headless=False,
            slow_mo=500,
            viewport={"width": 1280, "height": 900},
            accept_downloads=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.new_page()

        print("Membuka Freepik Pikaso...")
        for retry in range(5):
            try:
                page.goto(FREEPIK_URL, wait_until="domcontentloaded", timeout=120000)
                print("Halaman terbuka ✅")
                break
            except Exception as e:
                print(f"  Koneksi gagal (retry {retry+1}/5): {e}")
                time.sleep(10)
        print("Menunggu halaman siap (10 detik)...")
        time.sleep(10)

        total_saved = 0

        # ============================
        # Pilih/buat project tujuan di Freepik
        # ============================
        if freepik_project and freepik_project != "Personal project":
            print(f"\nMemilih project: '{freepik_project}'...")
            try:
                _select_or_create_project(page, freepik_project)
            except Exception as e:
                print(f"  ⚠️ Gagal memilih/buat project: {e}")
                print(f"  Gambar akan masuk Personal project.")

        # Verifikasi pengaturan
        print("\nMemverifikasi pengaturan...")
        try:
            if page.locator("button:has-text('9:16')").is_visible():
                print("  Rasio 9:16 ✅")
            if page.locator("button:has-text('2K')").is_visible():
                print("  Resolusi 2K ✅")
            if page.locator("button:has-text('ON')").is_visible():
                print("  Unlimited ON ✅")
        except:
            pass

        for ref_num in range(1, batch_count + 1):
            print(f"\n{'#' * 60}")
            print(f"# SET REFERENSI {ref_num}/{batch_count}")
            print(f"{'#' * 60}")

            # ============================
            # Clear referensi lama (reload)
            # ============================
            if ref_num > 1:
                print("\nClear referensi lama via reload...")
                for retry in range(3):
                    try:
                        page.goto(FREEPIK_URL, wait_until="domcontentloaded", timeout=120000)
                        break
                    except:
                        print(f"  Retry reload {retry+1}/3...")
                        time.sleep(10)
                time.sleep(10)

                # Re-select project setelah reload
                if freepik_project and freepik_project != "Personal project":
                    try:
                        _select_or_create_project(page, freepik_project)
                    except:
                        pass

            # ============================
            # Upload 7 referensi baru
            # ============================
            print("\nMenyiapkan referensi acak...")
            batch_files, g, a = prepare_batch(gender, age)
            if batch_files is None:
                continue

            print("\nMengupload 7 referensi...")
            try:
                add_btn = page.locator("text=Add").first
                add_btn.click(timeout=5000)
                time.sleep(2)

                upload_btn = page.locator("text=Upload media")
                upload_btn.wait_for(state="visible", timeout=5000)

                with page.expect_file_chooser() as fc_info:
                    upload_btn.click()
                file_chooser = fc_info.value
                file_chooser.set_files(batch_files)
                print(f"  {len(batch_files)} file diupload!")
                time.sleep(4)

                add_confirm = page.locator("button:has-text('Add')").last
                add_confirm.click(timeout=5000)
                time.sleep(2)
                print("  Referensi ditambahkan ✅")

            except Exception as e:
                print(f"  ERROR upload: {e}")
                continue

            # ============================
            # Masukkan prompt (sekali per set)
            # ============================
            print("\nMemasukkan prompt...")
            try:
                prompt_area = page.locator("[contenteditable='true']").first
                if not prompt_area.is_visible(timeout=3000):
                    prompt_area = page.locator("textarea").first

                prompt_area.click()
                time.sleep(0.3)
                page.keyboard.press("Control+a")
                page.keyboard.press("Backspace")
                time.sleep(0.3)
                prompt_area.type(PROMPT, delay=3)
                print("  Prompt dimasukkan ✅")
                time.sleep(1)
            except Exception as e:
                print(f"  ERROR prompt: {e}")

            # ============================
            # STEP 1: Generate 5 gambar (tunggu tombol Generate aktif antar generate)
            # ============================
            if os.path.exists(TEMP_DIR):
                shutil.rmtree(TEMP_DIR)
            os.makedirs(TEMP_DIR)

            print(f"\n  Mulai generate {GENERATES_PER_REF} gambar...")
            gen_count = 0

            for gen_num in range(1, GENERATES_PER_REF + 1):
                print(f"\n  === Generate {gen_num}/{GENERATES_PER_REF} ===")

                try:
                    gen_btn = page.locator("button:has-text('Generate')").first
                    gen_btn.wait_for(state="visible", timeout=5000)

                    if not gen_btn.is_enabled():
                        print("  Tombol Generate disabled, menunggu...")
                        # Tunggu sampai tombol aktif lagi (max 120 detik)
                        for w in range(120):
                            time.sleep(1)
                            try:
                                if gen_btn.is_enabled():
                                    break
                            except:
                                pass

                    # Klik Generate
                    gen_btn.click()
                    gen_count += 1
                    print(f"  Generate #{gen_count} diklik!")

                    # Tunggu tombol Generate aktif lagi (= generate selesai)
                    print(f"  Menunggu generate selesai...")
                    time.sleep(5)  # Tunggu dulu 5 detik agar proses dimulai
                    for w in range(120):
                        try:
                            if gen_btn.is_enabled():
                                print(f"  Generate selesai! (~{w+5}s)")
                                break
                        except:
                            pass
                        time.sleep(1)

                except Exception as e:
                    print(f"  ERROR: {e}")

            print(f"\n  Semua {gen_count} generate selesai!")

            # ============================
            # STEP 2: Cooldown 90 detik (tunggu gambar ke-5 benar-benar ready)
            # ============================
            print(f"\n  Cooldown {COOLDOWN} detik...")
            for sec in range(COOLDOWN):
                remaining = COOLDOWN - sec
                if remaining % 30 == 0 and remaining > 0:
                    print(f"    Sisa {remaining} detik...")
                time.sleep(1)
            print("  Cooldown selesai!")

            # ============================
            # STEP 3: Download 5 gambar dari Personal Project history
            # ============================
            print(f"\n  Mendownload {gen_count} gambar dari history...")

            # Klik tombol project untuk melihat semua gambar yang di-generate
            dl_count = 0
            try:
                # Coba klik project yang aktif (bisa custom atau Personal project)
                proj_btn = page.locator(f"button:has-text('{freepik_project}')").first
                if not proj_btn.is_visible(timeout=3000):
                    proj_btn = page.locator("button:has-text('Personal project')").first
                if proj_btn.is_visible(timeout=3000):
                    proj_btn.click()
                    time.sleep(3)

                # Ambil semua gambar thumbnail di area project/history
                # Freepik menampilkan gambar terbaru di area kanan
                img_urls = page.evaluate(f"""
                    () => {{
                        const allImgs = document.querySelectorAll('img');
                        const urls = [];
                        const seen = new Set();

                        for (const img of allImgs) {{
                            const r = img.getBoundingClientRect();
                            // Gambar di area kanan (hasil generate) biasanya > 100x100
                            if (r.width > 100 && r.height > 100 && img.src && !seen.has(img.src)) {{
                                // Filter: hanya gambar dari freepik/pikaso (bukan ikon/logo)
                                if (img.src.includes('freepik') || img.src.includes('pikaso')
                                    || img.src.includes('blob:') || img.src.includes('cloudfront')) {{
                                    seen.add(img.src);
                                    urls.push(img.src);
                                }}
                            }}
                        }}
                        return urls.slice(0, {GENERATES_PER_REF});
                    }}
                """)

                print(f"  Ditemukan {len(img_urls)} gambar")

                for idx, url in enumerate(img_urls):
                    try:
                        img_b64 = page.evaluate("""
                            async (url) => {
                                try {
                                    const resp = await fetch(url);
                                    const blob = await resp.blob();
                                    return await new Promise((resolve) => {
                                        const reader = new FileReader();
                                        reader.onloadend = () => resolve(reader.result.split(',')[1]);
                                        reader.readAsDataURL(blob);
                                    });
                                } catch(e) { return null; }
                            }
                        """, url)

                        if img_b64:
                            img_bytes = base64.b64decode(img_b64)
                            if len(img_bytes) > 1000:
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                save_path = os.path.join(TEMP_DIR, f"gen_{ref_num}_{idx+1}_{timestamp}.png")
                                with open(save_path, "wb") as f:
                                    f.write(img_bytes)
                                dl_count += 1
                                print(f"    #{dl_count} OK ({len(img_bytes)//1024} KB)")
                    except Exception as e:
                        print(f"    #{idx+1} Error: {e}")
                    time.sleep(1)

            except Exception as e:
                print(f"  ERROR download: {e}")

            print(f"\n  Download selesai: {dl_count} gambar")

            # ============================
            # STEP 4: Seleksi 3 terbaik (skip duplikat)
            # ============================
            saved = select_best_images(TEMP_DIR, review_dir, g, a, keep=KEEP_BEST)
            total_saved += saved

            # Cleanup temp
            shutil.rmtree(TEMP_DIR, ignore_errors=True)

            print(f"\n  Total tersimpan keseluruhan: {total_saved} gambar")

        # Selesai
        print(f"\n{'=' * 60}")
        print(f"SELESAI!")
        print(f"  Set referensi: {batch_count}")
        print(f"  Total gambar disimpan: {total_saved}")
        print(f"  Folder: {review_dir}")
        print(f"{'=' * 60}")

        print("\nMenutup browser...")
        context.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2 — Freepik Pikaso Automation")
    parser.add_argument("--gender", choices=["wanita", "pria"], default=None,
                        help="Gender (default: acak)")
    parser.add_argument("--age", choices=["25-39", "40-65"], default=None,
                        help="Kategori usia (default: acak)")
    parser.add_argument("--batch", type=int, default=5,
                        help="Jumlah SET referensi (default: 5, total gambar = batch x 3)")
    parser.add_argument("--project", type=str, default=None,
                        help="Nama project di Freepik (default: Personal project)")
    parser.add_argument("--output", type=str, default=None,
                        help="Folder lokal untuk simpan hasil (default: Face Pending Review)")

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("PERSIAPAN")
    print("=" * 60)
    print(f"1. Login otomatis (persistent profile)")
    print(f"2. Mode Unlimited ON, resolusi 2K, rasio 9:16")
    print(f"3. Per set: {GENERATES_PER_REF} generate → simpan {KEEP_BEST} terbaik")
    print(f"4. Cooldown {COOLDOWN}s setelah generate ke-5")
    print(f"5. Total gambar: {args.batch} set x {KEEP_BEST} = {args.batch * KEEP_BEST} gambar")
    print()

    run_freepik_session(
        batch_count=args.batch,
        gender=args.gender,
        age=args.age,
        freepik_project=args.project,
        output_dir=args.output,
    )
