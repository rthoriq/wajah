"""
Fase 3 - Crop bagian anatomi wajah & pakaian dari gambar sumber.
Menggunakan MediaPipe FaceLandmarker Tasks API (478 landmarks).
"""

import cv2
import numpy as np
import mediapipe as mp
import os

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

LANDMARKS = {
    "mata_kanan": {
        # Hanya 1 mata (kanan) + alis kanan — tight crop satu bola mata
        "indices": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466,
                    388, 387, 386, 385, 384, 398,
                    # Alis kanan
                    300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
        "padding_ratio": 0.3,
    },
    "hidung": {
        # Hanya hidung — dari pangkal hidung (antara alis) ke lubang hidung bawah
        # TANPA area mata (batas atas = pangkal hidung, bukan alis)
        "indices": [1, 2, 3, 4, 5, 6, 19, 94, 195, 197,
                    # Sayap hidung kiri-kanan
                    102, 49, 48, 115, 220, 45,
                    275, 440, 344, 278, 279, 331,
                    # Ujung & lubang hidung
                    64, 98, 97, 326, 327, 294],
        "padding_ratio": 0.15,
    },
    "bibir": {
        "indices": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                    375, 321, 405, 314, 17, 84, 181, 91, 146,
                    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                    324, 318, 402, 317, 14, 87, 178, 88, 95],
        "padding_ratio": 0.35,
    },
    "dagu": {
        "indices": [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
                    361, 288, 397, 365, 379, 378, 400, 377,
                    199, 175, 17, 14, 87, 84, 314, 317],
        "padding_ratio": 0.25,
    },
    # Kuping: tambah landmark rahang bawah agar area mencakup telinga penuh (atas + bawah)
    "kuping_kiri":  {"indices": [234, 127, 162, 21, 54, 103, 67, 109, 10,
                                 # Rahang bawah kiri (agar area turun ke bawah telinga)
                                 132, 58, 172, 136, 150, 149, 176, 148]},
    "kuping_kanan": {"indices": [454, 356, 389, 251, 284, 332, 297, 338, 10,
                                 # Rahang bawah kanan
                                 361, 288, 397, 365, 379, 378, 400, 377]},
}

FACE_BLUR_INDICES = (
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
     70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
     362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
     300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
     1, 2, 3, 4, 5, 6, 48, 64, 98, 97, 326, 327, 278, 294,
     102, 49, 115, 220, 45, 275, 440, 344, 279, 331,
     61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
     375, 321, 405, 314, 17, 84, 181, 91, 146,
     123, 116, 117, 118, 119, 120, 121, 128, 245,
     352, 345, 346, 347, 348, 349, 350, 357, 465]
)


def get_points(landmarks, img_w, img_h, indices):
    points = []
    for idx in indices:
        lm = landmarks[idx]
        points.append((int(lm.x * img_w), int(lm.y * img_h)))
    return points


def crop_region(img, points, padding_ratio=0.3, min_size=150):
    h, w = img.shape[:2]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    rw, rh = x_max - x_min, y_max - y_min
    px, py = int(rw * padding_ratio), int(rh * padding_ratio)
    x1 = max(0, x_min - px)
    y1 = max(0, y_min - py)
    x2 = min(w, x_max + px)
    y2 = min(h, y_max + py)
    cropped = img[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    if ch < min_size or cw < min_size:
        scale = max(min_size / ch, min_size / cw)
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    return cropped


def crop_rambut(img, landmarks, img_w, img_h):
    """Crop seluruh kepala, sensor wajah dengan BLUR KUAT (opacity 80%)."""
    h, w = img.shape[:2]
    all_x = [int(lm.x * img_w) for lm in landmarks]
    all_y = [int(lm.y * img_h) for lm in landmarks]
    fx_min, fx_max = min(all_x), max(all_x)
    fy_min, fy_max = min(all_y), max(all_y)
    fw, fh = fx_max - fx_min, fy_max - fy_min

    x1 = max(0, fx_min - int(fw * 0.3))
    y1 = max(0, fy_min - int(fh * 0.6))
    x2 = min(w, fx_max + int(fw * 0.3))
    y2 = min(h, fy_max + int(fh * 0.1))
    result = img[y1:y2, x1:x2].copy()

    # Kontur wajah: mengikuti garis rambut (hairline) di atas,
    # melebar ke samping (menutupi kuping), turun ke dagu.
    # PENTING: TIDAK boleh ekspansi ke atas agar rambut tidak ikut ter-blur.

    # Ambil semua titik kontur wajah
    face_contour = [
        # Sisi kiri: dari jidat turun ke rahang
        234, 127, 162, 21, 54, 103, 67, 109,
        # Atas jidat (hairline)
        10,
        # Sisi kanan: dari jidat turun ke rahang
        338, 297, 332, 284, 251, 389, 356, 454,
        # Rahang bawah + dagu
        365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
    ]

    contour_pts = []
    for idx in face_contour:
        lm = landmarks[idx]
        contour_pts.append([int(lm.x * img_w) - x1, int(lm.y * img_h) - y1])

    # Ekspansi ASIMETRIS per titik:
    # - Titik atas (jidat/hairline): TIDAK digeser ke atas, hanya sedikit
    # - Titik samping: digeser ke LUAR (untuk menutupi kuping)
    # - Titik bawah: digeser ke BAWAH sedikit
    center_x = np.mean([p[0] for p in contour_pts])
    center_y = np.mean([p[1] for p in contour_pts])
    forehead_y = int(landmarks[10].y * img_h) - y1

    expanded = []
    for px, py in contour_pts:
        dx = px - center_x
        dy = py - center_y

        if py < forehead_y + int(fh * 0.05):
            # ATAS (hairline): TIDAK geser ke atas, minimal ke samping
            new_x = int(px + dx * 0.05)
            new_y = py
        elif py > center_y + int(fh * 0.1):
            # BAWAH (dagu/rahang): geser ke bawah sedikit
            new_x = int(px + dx * 0.05)
            new_y = int(py + abs(dy) * 0.10)
        else:
            # SAMPING (pipi/kuping): geser ke luar MINIMAL
            # Cukup menutupi kuping saja, tidak merambat ke rambut
            new_x = int(px + dx * 0.08)
            new_y = py

        expanded.append([new_x, new_y])

    expanded = np.array(expanded, dtype=np.int32)

    mask = np.zeros(result.shape[:2], dtype=np.uint8)
    hull = cv2.convexHull(expanded)
    cv2.fillConvexPoly(mask, hull, 255)

    # Haluskan tepi agar transisi natural (blur tidak terpotong kasar)
    mask = cv2.GaussianBlur(mask, (25, 25), 8)

    # Blur sangat kuat — wajah benar-benar tidak terlihat (triple blur)
    heavily_blurred = cv2.GaussianBlur(result, (199, 199), 80)
    heavily_blurred = cv2.GaussianBlur(heavily_blurred, (199, 199), 80)
    heavily_blurred = cv2.GaussianBlur(heavily_blurred, (199, 199), 80)

    # Apply blur berdasarkan mask (soft edge untuk transisi halus)
    # mask bernilai 0-255 karena sudah di-GaussianBlur
    alpha = mask.astype(np.float32) / 255.0
    alpha_3ch = np.stack([alpha] * 3, axis=-1)
    result = (heavily_blurred * alpha_3ch + result * (1.0 - alpha_3ch)).astype(np.uint8)

    return result


def crop_dagu(img, landmarks, img_w, img_h):
    """Crop HANYA area dagu — dari bawah bibir bawah sampai ujung dagu."""
    # Batas ATAS: tepi bawah bibir bawah
    lower_lip_bottom = [17, 84, 181, 91, 146, 375, 321, 405, 314]
    lip_pts = get_points(landmarks, img_w, img_h, lower_lip_bottom)
    lip_bottom_y = max(p[1] for p in lip_pts)

    # Batas BAWAH + SISI: garis rahang dan dagu
    jaw_chin = [152, 148, 176, 149, 150, 136, 172, 58, 132,
                361, 288, 397, 365, 379, 378, 400, 377, 199, 175]
    jaw_pts = get_points(landmarks, img_w, img_h, jaw_chin)
    jaw_bottom_y = max(p[1] for p in jaw_pts)
    jaw_xs = [p[0] for p in jaw_pts]

    h, w = img.shape[:2]
    pad_y = int((jaw_bottom_y - lip_bottom_y) * 0.15)
    pad_x = int((max(jaw_xs) - min(jaw_xs)) * 0.1)

    y1 = max(0, lip_bottom_y - pad_y)
    y2 = min(h, jaw_bottom_y + pad_y)
    x1 = max(0, min(jaw_xs) - pad_x)
    x2 = min(w, max(jaw_xs) + pad_x)

    cropped = img[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    if ch < 150 or cw < 150:
        scale = max(150 / ch, 150 / cw)
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    return cropped


def crop_baju(img, landmarks, img_w, img_h):
    h, w = img.shape[:2]
    jaw_idx = [152, 148, 176, 149, 150, 136, 172, 58, 132, 361, 288, 397, 365, 379, 378, 400, 377]
    jaw_pts = get_points(landmarks, img_w, img_h, jaw_idx)
    jaw_y = max(p[1] for p in jaw_pts)
    all_x = [int(lm.x * img_w) for lm in landmarks]
    fx_min, fx_max = min(all_x), max(all_x)
    fw = fx_max - fx_min
    y1 = jaw_y - int(fw * 0.05)
    y2 = h
    x1 = max(0, fx_min - int(fw * 0.5))
    x2 = min(w, fx_max + int(fw * 0.5))
    cropped = img[y1:y2, x1:x2]
    return cropped


def process_image(input_path, output_base_dir, gender, name_prefix, age_group="25-39"):
    img = cv2.imread(input_path)
    if img is None:
        print(f"ERROR: Tidak bisa membaca {input_path}")
        return False

    img_h, img_w = img.shape[:2]
    print(f"\nProcessing: {input_path} [{age_group}]")
    print(f"  Ukuran: {img_w}x{img_h}")

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        num_faces=1,
    )

    with FaceLandmarker.create_from_options(options) as landmarker:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        result = landmarker.detect(mp_img)

        if not result.face_landmarks:
            print("  ERROR: Wajah tidak terdeteksi!")
            return False

        landmarks = result.face_landmarks[0]
        print("  Wajah terdeteksi! Memulai crop...")
        gender_dir = os.path.join(output_base_dir, gender, age_group)

        # 1. MATA (hanya 1 mata kanan, tight crop)
        pts = get_points(landmarks, img_w, img_h, LANDMARKS["mata_kanan"]["indices"])
        out = os.path.join(gender_dir, "mata", f"{name_prefix}_mata.jpg")
        cv2.imwrite(out, crop_region(img, pts, 0.3), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Mata (kanan) -> {out}")

        # 2. HIDUNG (hanya hidung, tanpa mata)
        pts = get_points(landmarks, img_w, img_h, LANDMARKS["hidung"]["indices"])
        out = os.path.join(gender_dir, "hidung", f"{name_prefix}_hidung.jpg")
        cv2.imwrite(out, crop_region(img, pts, 0.15), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Hidung -> {out}")

        # 3. BIBIR
        pts = get_points(landmarks, img_w, img_h, LANDMARKS["bibir"]["indices"])
        out = os.path.join(gender_dir, "bibir", f"{name_prefix}_bibir.jpg")
        cv2.imwrite(out, crop_region(img, pts, 0.35), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Bibir -> {out}")

        # 4. DAGU (hanya area dagu, dari bawah bibir ke ujung dagu)
        out = os.path.join(gender_dir, "dagu", f"{name_prefix}_dagu.jpg")
        cv2.imwrite(out, crop_dagu(img, landmarks, img_w, img_h), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Dagu -> {out}")

        # 5. KUPING — otomatis pilih kuping yang paling terlihat jelas
        # Strategi: bandingkan jarak tepi wajah ke tepi gambar (kiri vs kanan)
        # Sisi yang lebih jauh dari tepi gambar = kuping lebih terekspos

        # Kuping kiri
        pts_l = get_points(landmarks, img_w, img_h, LANDMARKS["kuping_kiri"]["indices"])
        xs_l = [p[0] for p in pts_l]
        ys_l = [p[1] for p in pts_l]
        face_edge_l = min(xs_l)
        ear_w_l = int((max(xs_l) - min(xs_l)) * 0.5)
        # Seberapa banyak ruang di luar wajah kiri sampai tepi gambar
        space_left = face_edge_l  # Jarak dari tepi kiri gambar ke tepi wajah kiri

        # Kuping kanan
        pts_r = get_points(landmarks, img_w, img_h, LANDMARKS["kuping_kanan"]["indices"])
        xs_r = [p[0] for p in pts_r]
        ys_r = [p[1] for p in pts_r]
        face_edge_r = max(xs_r)
        ear_w_r = int((max(xs_r) - min(xs_r)) * 0.5)
        # Seberapa banyak ruang di luar wajah kanan sampai tepi gambar
        space_right = img_w - face_edge_r

        # Pilih kuping yang paling terekspos (lebih banyak ruang = lebih terlihat)
        if space_left >= space_right:
            # Kuping KIRI lebih terlihat
            ear_pts = [(face_edge_l - ear_w_l, min(ys_l)),
                       (face_edge_l, max(ys_l))]
            chosen = "kiri"
        else:
            # Kuping KANAN lebih terlihat
            ear_pts = [(face_edge_r, min(ys_r)),
                       (face_edge_r + ear_w_r, max(ys_r))]
            chosen = "kanan"

        ear_crop = crop_region(img, ear_pts, 0.15)
        out = os.path.join(gender_dir, "kuping", f"{name_prefix}_kuping.jpg")
        cv2.imwrite(out, ear_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Kuping ({chosen}) -> {out}")

        # 6. RAMBUT (sensor wajah dengan kotak merah)
        out = os.path.join(gender_dir, "rambut", f"{name_prefix}_rambut.jpg")
        cv2.imwrite(out, crop_rambut(img, landmarks, img_w, img_h), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [OK] Rambut (wajah disensor kotak merah) -> {out}")

        # 7. BAJU
        baju = crop_baju(img, landmarks, img_w, img_h)
        if baju.size > 0:
            out = os.path.join(gender_dir, "baju", f"{name_prefix}_baju.jpg")
            cv2.imwrite(out, baju, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"  [OK] Baju -> {out}")
        else:
            print(f"  [SKIP] Baju - area terlalu kecil")

    return True


AGE_MAP = {
    "wanita_1": "25-39", "wanita_2": "25-39", "wanita_3": "25-39",
    "wanita_4": "25-39", "wanita_5": "25-39", "wanita_6": "40-65",
    "wanita_7": "25-39", "wanita_8": "25-39", "wanita_9": "25-39",
    "wanita_10": "25-39", "wanita_11": "25-39", "wanita_12": "25-39",
    "wanita_13": "25-39", "wanita_14": "25-39", "wanita_15": "25-39",
    "wanita_16": "25-39", "wanita_17": "25-39", "wanita_18": "25-39",
    "wanita_19": "25-39", "wanita_20": "25-39", "wanita_21": "25-39",
    "wanita_22": "25-39",
    "pria_1": "25-39", "pria_2": "25-39", "pria_3": "40-65",
    "pria_4": "25-39", "pria_5": "25-39", "pria_6": "40-65",
    "pria_7": "25-39", "pria_8": "25-39", "pria_9": "25-39",
    "pria_10": "40-65", "pria_11": "25-39", "pria_12": "25-39",
    "pria_13": "25-39", "pria_14": "25-39", "pria_15": "25-39",
    "pria_16": "25-39", "pria_17": "25-39", "pria_18": "25-39",
    "pria_19": "25-39", "pria_20": "25-39", "pria_21": "25-39",
    "pria_23": "25-39", "pria_24": "25-39", "pria_25": "25-39",
    "pria_26": "25-39", "pria_27": "25-39",
}


def process_all():
    """Proses semua gambar dari contoh_wanita/{usia} dan contoh_pria/{usia}."""
    base_dir = r"d:\Penyimpanan Utama\Documents\Owen\Models Muka\wajah_ai"

    success = 0
    fail = 0

    for gender, folder in [("wanita", "contoh_wanita"), ("pria", "contoh_pria")]:
        for age_group in ["25-39", "40-65"]:
            src_dir = os.path.join(base_dir, folder, age_group)
            if not os.path.exists(src_dir):
                continue
            files = sorted([f for f in os.listdir(src_dir) if f.endswith('.jpg')])
            if not files:
                continue

            print(f"\n{'#'*60}")
            print(f"# {gender.upper()} / {age_group} - {len(files)} gambar")
            print(f"{'#'*60}")

            for f in files:
                name_prefix = f.replace('.jpg', '')
                input_path = os.path.join(src_dir, f)
                ok = process_image(input_path, base_dir, gender, name_prefix, age_group)
                if ok:
                    success += 1
                else:
                    fail += 1

    print(f"\n{'='*60}")
    print(f"SELESAI! Berhasil: {success}, Gagal: {fail}")
    print(f"{'='*60}")


if __name__ == "__main__":
    process_all()
