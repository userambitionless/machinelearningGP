# ============================================================
# OMONS TRANSITION MONITOR V2
# YOLOv8 + ROBUST CNN + OpenCV
#
# Tujuan:
# 1. Membaca counter OLTC enam digit.
# 2. Menyaring frame yang kualitas gambarnya buruk.
# 3. Mencari bukti gerakan pada ROI counter.
# 4. Memulai timer hanya setelah ada bukti gerakan yang layak.
# 5. Mengakhiri timer setelah angka baru terbaca stabil dan terverifikasi.
# 6. Mencatat satu event per perpindahan yang terkonfirmasi.
#
# Catatan:
# - Ini program inferensi, bukan training ulang.
# - Ambang kualitas dan gerakan masih perlu dikalibrasi dengan video/
#   kamera counter yang sebenarnya.
# - Deteksi gerakan visual bukan bukti mutlak operasi mekanis OLTC.
#
# Tombol:
# R = pilih ROI enam digit
# C = reset ROI
# S = simpan screenshot
# Q = keluar
# ============================================================

from pathlib import Path
from collections import deque, Counter, defaultdict
from datetime import datetime
import csv
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


# ------------------------------------------------------------
# 1. PATH DAN PENGATURAN
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CAPTURE_DIR = BASE_DIR / "captures"
LOG_DIR = BASE_DIR / "logs"

YOLO_MODEL_PATHS = [
    MODEL_DIR / "best_finetune.pt",
    MODEL_DIR / "best.pt",
]
CNN_MODEL_PATTERNS = [
    "cpd_cnn_robust_best*.pt",
    "*robust*cnn*.pt",
    "*robust*cpd*.pt",
]

CAMERA_INDICES = [0, 1, 2]
DEVICE = "cpu"  # Stabil untuk kompatibilitas. Bisa diganti "0" jika GPU NVIDIA siap.

EXPECTED_DIGITS = 6
YOLO_CONFIDENCE = 0.10
YOLO_IOU = 0.50
YOLO_IMAGE_SIZE = 640
YOLO_MAX_DET = 40
YOLO_AGNOSTIC_NMS = False
USE_CLAHE_FALLBACK = True

CNN_IMAGE_SIZE = 28

# Temporal validation pembacaan angka
HISTORY_FRAMES = 11
MIN_GOOD_FRAMES = 5
MIN_POSITION_SUPPORT = 0.60
MIN_MODEL_CONFIDENCE = 0.35
MAX_INCOMPLETE_FRAMES_TO_HOLD = 2

# Image quality gate. Ini nilai awal, bukan nilai universal.
MIN_SHARPNESS = 35.0
MIN_CONTRAST_STD = 25.0

# Motion gate. Nilai ini perlu dikalibrasi dari video counter aktual.
MOTION_DIFF_THRESHOLD = 18.0
MOTION_PIXEL_THRESHOLD = 22
MIN_MOTION_RATIO = 0.012
MOTION_CONFIRM_FRAMES = 2
MOTION_HISTORY_SIZE = 5

# Validasi akhir angka baru
NEW_READING_STABLE_FRAMES = 5
TRANSITION_TIMEOUT_SECONDS = 30.0

WINDOW_NAME = "OMONS TRANSITION MONITOR V2"


# ------------------------------------------------------------
# 2. PERSIAPAN FOLDER
# ------------------------------------------------------------
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "transition_duration_log.csv"


# ------------------------------------------------------------
# 3. ARSITEKTUR CNN
# Harus sama dengan arsitektur saat training CPD CNN.
# ------------------------------------------------------------
class CPDCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ------------------------------------------------------------
# 4. LOAD MODEL
# ------------------------------------------------------------
def find_yolo_weights():
    for path in YOLO_MODEL_PATHS:
        if path.is_file():
            return path
    checked = "\n".join(str(p) for p in YOLO_MODEL_PATHS)
    raise FileNotFoundError(
        "Bobot YOLO tidak ditemukan. Pastikan file berada di folder models:\n"
        + checked
    )


def find_cnn_weights():
    for pattern in CNN_MODEL_PATTERNS:
        candidates = list(MODEL_DIR.glob(pattern))
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]

    available = list(MODEL_DIR.glob("*.pt"))
    raise FileNotFoundError(
        "Bobot CNN robust tidak ditemukan di folder models.\n"
        f"File .pt yang ditemukan: {[p.name for p in available]}"
    )


def load_cnn_model(model_path):
    try:
        checkpoint = torch.load(
            str(model_path), map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(str(model_path), map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = CPDCNN().to(DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ------------------------------------------------------------
# 5. CNN PREPROCESSING DAN KLASIFIKASI
# ------------------------------------------------------------
def to_tensor(gray):
    interpolation = (
        cv2.INTER_AREA
        if max(gray.shape[:2]) > CNN_IMAGE_SIZE
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(
        gray, (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), interpolation=interpolation
    )
    arr = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


def make_aspect_fit(gray, invert=False):
    source = cv2.bitwise_not(gray) if invert else gray.copy()
    h, w = source.shape[:2]
    if h < 1 or w < 1:
        return None

    edge = np.concatenate(
        [source[0, :], source[-1, :], source[:, 0], source[:, -1]]
    )
    background = int(np.median(edge))
    margin = 2
    available = CNN_IMAGE_SIZE - margin * 2
    scale = min(available / w, available / h)
    new_w = max(1, min(available, int(round(w * scale))))
    new_h = max(1, min(available, int(round(h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(source, (new_w, new_h), interpolation=interpolation)

    canvas = np.full(
        (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), background, dtype=np.uint8
    )
    x0 = (CNN_IMAGE_SIZE - new_w) // 2
    y0 = (CNN_IMAGE_SIZE - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def prepare_digit_tensors(crop):
    if crop is None or crop.size == 0:
        return []

    gray = (
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if crop.ndim == 3 else crop.copy()
    )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    stretched = cv2.resize(
        gray,
        (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE),
        interpolation=(
            cv2.INTER_AREA
            if max(gray.shape[:2]) > CNN_IMAGE_SIZE
            else cv2.INTER_CUBIC
        ),
    )
    views = [
        stretched,
        cv2.bitwise_not(stretched),
        make_aspect_fit(gray, False),
        make_aspect_fit(gray, True),
    ]
    return [to_tensor(v) for v in views if v is not None]


def classify_crop(cnn_model, crop):
    tensors = prepare_digit_tensors(crop)
    if not tensors:
        return None, 0.0

    batch = torch.cat(tensors, dim=0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(cnn_model(batch), dim=1)
        mean_probs = probs.mean(dim=0)
        confidence, prediction = torch.max(mean_probs, dim=0)

    return int(prediction.item()), float(confidence.item())


# ------------------------------------------------------------
# 6. YOLO DETECTION
# ------------------------------------------------------------
def crop_with_padding(frame, x1, y1, x2, y2, padding_ratio=0.18):
    h, w = frame.shape[:2]
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)
    left = max(0, x1 - pad_x)
    top = max(0, y1 - pad_y)
    right = min(w, x2 + pad_x)
    bottom = min(h, y2 + pad_y)
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right]


def make_clahe_frame(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def center_x(det):
    return (det["x1"] + det["x2"]) / 2.0


def box_iou(a, b):
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])
    inter = max(0, right - left) * max(0, bottom - top)
    area_a = max(1, a["x2"] - a["x1"]) * max(1, a["y2"] - a["y1"])
    area_b = max(1, b["x2"] - b["x1"]) * max(1, b["y2"] - b["y1"])
    return inter / max(area_a + area_b - inter, 1)


def merge_duplicate_boxes(candidates):
    ranked = sorted(
        candidates, key=lambda x: x["yolo_conf"], reverse=True
    )
    kept = []
    for item in ranked:
        duplicate = False
        item_width = max(1, item["x2"] - item["x1"])
        for prev in kept:
            prev_width = max(1, prev["x2"] - prev["x1"])
            close = abs(center_x(item) - center_x(prev)) < (
                0.35 * max(item_width, prev_width)
            )
            if box_iou(item, prev) >= 0.45 and close:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return sorted(kept, key=center_x)


def detect_yolo_boxes(yolo_model, frame, enhanced=False):
    source = make_clahe_frame(frame) if enhanced else frame
    result = yolo_model.predict(
        source=source,
        conf=YOLO_CONFIDENCE,
        imgsz=YOLO_IMAGE_SIZE,
        iou=YOLO_IOU,
        max_det=YOLO_MAX_DET,
        device=DEVICE,
        agnostic_nms=YOLO_AGNOSTIC_NMS,
        verbose=False,
    )[0]

    candidates = []
    h, w = frame.shape[:2]
    if result.boxes is None:
        return candidates

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        if class_id not in range(10):
            continue

        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))

        if x2 - x1 < 3 or y2 - y1 < 3:
            continue

        candidates.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "yolo_digit": class_id,
            "yolo_conf": confidence,
        })
    return candidates


def detect_digits(yolo_model, cnn_model, frame):
    candidates = detect_yolo_boxes(yolo_model, frame, False)
    fallback_used = False

    if USE_CLAHE_FALLBACK and len(candidates) != EXPECTED_DIGITS:
        enhanced = detect_yolo_boxes(yolo_model, frame, True)
        candidates = merge_duplicate_boxes(candidates + enhanced)
        fallback_used = True
    else:
        candidates = sorted(candidates, key=center_x)

    detections = []
    for det in candidates:
        crop = crop_with_padding(
            frame, det["x1"], det["y1"], det["x2"], det["y2"]
        )
        cnn_digit, cnn_conf = classify_crop(cnn_model, crop)
        if cnn_digit is None:
            continue
        item = dict(det)
        item["cnn_digit"] = cnn_digit
        item["cnn_conf"] = cnn_conf
        detections.append(item)

    detections.sort(key=center_x)
    return detections, fallback_used


# ------------------------------------------------------------
# 7. IMAGE QUALITY GATE
# ------------------------------------------------------------
def estimate_image_quality(frame, detections):
    sharpness_values = []
    contrast_values = []

    for det in detections:
        crop = crop_with_padding(
            frame, det["x1"], det["y1"], det["x2"], det["y2"],
            padding_ratio=0.03,
        )
        if crop is None or crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness_values.append(
            float(cv2.Laplacian(gray, cv2.CV_64F).var())
        )
        contrast_values.append(float(gray.std()))

    sharpness = (
        float(np.median(sharpness_values)) if sharpness_values else 0.0
    )
    contrast = (
        float(np.median(contrast_values)) if contrast_values else 0.0
    )
    complete = len(detections) == EXPECTED_DIGITS
    quality_ok = (
        complete
        and sharpness >= MIN_SHARPNESS
        and contrast >= MIN_CONTRAST_STD
    )
    return sharpness, contrast, quality_ok


# ------------------------------------------------------------
# 8. TEMPORAL VOTING DAN KONSENSUS
# ------------------------------------------------------------
def temporal_vote(rows, digit_key, confidence_key):
    if not rows:
        return "??????", [0.0] * EXPECTED_DIGITS

    output = []
    supports = []

    for position in range(EXPECTED_DIGITS):
        counts = Counter()
        weighted = defaultdict(float)

        for row in rows:
            digit = str(row[position][digit_key])
            confidence = float(row[position][confidence_key])
            counts[digit] += 1
            weighted[digit] += 0.25 + max(0.0, min(confidence, 1.0))

        best = max(weighted, key=lambda d: (weighted[d], counts[d]))
        support = counts[best] / len(rows)
        supports.append(support)
        required = max(3, int(np.ceil(len(rows) * MIN_POSITION_SUPPORT)))

        if len(rows) >= 3 and counts[best] >= required:
            output.append(best)
        else:
            output.append("?")

    return "".join(output), supports


def make_consensus(yolo_reading, cnn_reading):
    result = []
    for yd, cd in zip(yolo_reading, cnn_reading):
        result.append(yd if yd != "?" and yd == cd else "?")
    reading = "".join(result)
    return reading, len(reading) == EXPECTED_DIGITS and "?" not in reading


# ------------------------------------------------------------
# 9. DETEKSI GERAKAN VISUAL
# Catatan: frame difference bisa terpengaruh getaran kamera.
# Karena itu ada pemeriksaan gerakan global dan kualitas frame.
# ------------------------------------------------------------
def motion_measure(previous_gray, current_gray):
    if previous_gray is None or current_gray is None:
        return 0.0, 0.0, False

    if previous_gray.shape != current_gray.shape:
        return 0.0, 0.0, False

    # Perkiraan gerakan global untuk mengurangi false positive akibat
    # kamera bergeser atau berguncang.
    shift, response = cv2.phaseCorrelate(
        np.float32(previous_gray), np.float32(current_gray)
    )
    global_shift = float(np.hypot(shift[0], shift[1]))

    diff = cv2.absdiff(previous_gray, current_gray)
    _, motion_mask = cv2.threshold(
        diff, MOTION_PIXEL_THRESHOLD, 255, cv2.THRESH_BINARY
    )
    motion_ratio = float(np.count_nonzero(motion_mask)) / motion_mask.size
    mean_diff = float(diff.mean())

    # Bila perpindahan global besar, frame kemungkinan bergeser/guncang.
    camera_disturbed = global_shift > 2.5 or response < 0.02
    motion_detected = (
        not camera_disturbed
        and mean_diff >= MOTION_DIFF_THRESHOLD
        and motion_ratio >= MIN_MOTION_RATIO
    )
    return mean_diff, motion_ratio, motion_detected


# ------------------------------------------------------------
# 10. LOG EVENT
# ------------------------------------------------------------
def ensure_log_header():
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "event_id",
                "previous_reading",
                "new_reading",
                "transition_start",
                "transition_end",
                "duration_seconds",
                "capture_path",
                "confirmation",
            ])


def save_transition_event(old_reading, new_reading, start_time, end_time, frame):
    duration = max(0.0, end_time - start_time)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = CAPTURE_DIR / f"transition_{stamp}.jpg"
    saved = cv2.imwrite(str(image_path), frame)

    event_id = stamp
    start_text = datetime.fromtimestamp(start_time).isoformat(
        timespec="milliseconds"
    )
    end_text = datetime.fromtimestamp(end_time).isoformat(
        timespec="milliseconds"
    )

    with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            event_id,
            old_reading,
            new_reading,
            start_text,
            end_text,
            f"{duration:.3f}",
            str(image_path) if saved else "",
            "YOLO_CNN_TEMPORAL_MOTION_CONFIRMED",
        ])

    return duration, image_path if saved else None


# ------------------------------------------------------------
# 11. CAMERA
# ------------------------------------------------------------
def open_camera():
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]

    for index in CAMERA_INDICES:
        for backend_name, backend in backends:
            print(f"Mencoba kamera {index} - {backend_name}...")
            cam = cv2.VideoCapture(index, backend)
            if not cam.isOpened():
                cam.release()
                continue

            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            for _ in range(20):
                ok, frame = cam.read()
                if ok and frame is not None and frame.size:
                    print(
                        f"Kamera aktif: index={index}, backend={backend_name}"
                    )
                    return cam, frame
                time.sleep(0.1)
            cam.release()

    raise RuntimeError(
        "Webcam tidak berhasil dibuka. Tutup aplikasi lain yang memakai kamera."
    )


# ------------------------------------------------------------
# 12. MAIN
# ------------------------------------------------------------
def main():
    cv2.setNumThreads(1)
    ensure_log_header()

    print("=" * 68)
    print("OMONS TRANSITION MONITOR V2")
    print("YOLOv8 + ROBUST CNN + IMAGE QUALITY + MOTION VALIDATION")
    print("=" * 68)

    try:
        yolo_path = find_yolo_weights()
        cnn_path = find_cnn_weights()
        print("Memuat YOLO:", yolo_path)
        yolo_model = YOLO(str(yolo_path))
        print("YOLO berhasil dimuat.")
        print("Memuat CNN:", cnn_path)
        cnn_model = load_cnn_model(cnn_path)
        print("CNN berhasil dimuat.")
    except Exception as exc:
        print("\nGAGAL MEMUAT MODEL")
        print(type(exc).__name__ + ":", exc)
        input("Tekan Enter untuk keluar...")
        return

    try:
        camera, first_frame = open_camera()
    except Exception as exc:
        print("\nGAGAL MEMBUKA KAMERA")
        print(type(exc).__name__ + ":", exc)
        input("Tekan Enter untuk keluar...")
        return

    history = deque(maxlen=HISTORY_FRAMES)
    motion_history = deque(maxlen=MOTION_HISTORY_SIZE)
    roi_rect = None
    previous_gray = None
    previous_time = time.time()
    fps = 0.0
    consecutive_incomplete = 0

    last_confirmed_reading = None
    transition_active = False
    transition_start = None
    transition_old_reading = None
    motion_confirm_count = 0
    candidate_reading = None
    candidate_stable_count = 0
    transition_status = "MENUNGGU PEMBACAAN AWAL"

    pending_frame = first_frame

    print("\nR = pilih ROI | C = reset ROI | S = screenshot | Q = keluar")
    print("Pilih ROI yang mencakup keenam digit dan sedikit margin.")

    try:
        while True:
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = camera.read()
                if not ok or frame is None or frame.size == 0:
                    time.sleep(0.03)
                    continue

            display = frame.copy()
            offset_x = offset_y = 0
            process_frame = frame

            if roi_rect is not None:
                rx, ry, rw, rh = roi_rect
                fh, fw = frame.shape[:2]
                rx = max(0, min(rx, fw - 1))
                ry = max(0, min(ry, fh - 1))
                rw = max(1, min(rw, fw - rx))
                rh = max(1, min(rh, fh - ry))
                roi_rect = (rx, ry, rw, rh)
                process_frame = frame[ry:ry + rh, rx:rx + rw]
                offset_x, offset_y = rx, ry
                cv2.rectangle(
                    display, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2
                )

            inference_error = None
            try:
                detections, fallback_used = detect_digits(
                    yolo_model, cnn_model, process_frame
                )
            except Exception as exc:
                detections = []
                fallback_used = False
                inference_error = f"{type(exc).__name__}: {str(exc)[:80]}"

            count = len(detections)
            sharpness, contrast, quality_ok = estimate_image_quality(
                process_frame, detections
            )

            yolo_now = "".join(str(d["yolo_digit"]) for d in detections)
            cnn_now = "".join(str(d["cnn_digit"]) for d in detections)

            # Hanya frame berkualitas dan lengkap yang masuk voting.
            if quality_ok:
                history.append(detections)
                consecutive_incomplete = 0
            else:
                consecutive_incomplete += 1

            good_rows = list(history)
            if len(good_rows) > HISTORY_FRAMES:
                good_rows = good_rows[-HISTORY_FRAMES:]

            if len(good_rows) >= MIN_GOOD_FRAMES:
                yolo_stable, _ = temporal_vote(
                    good_rows, "yolo_digit", "yolo_conf"
                )
                cnn_stable, _ = temporal_vote(
                    good_rows, "cnn_digit", "cnn_conf"
                )
                consensus, consensus_ok = make_consensus(
                    yolo_stable, cnn_stable
                )
            else:
                yolo_stable = "??????"
                cnn_stable = "??????"
                consensus = "??????"
                consensus_ok = False

            if consecutive_incomplete > MAX_INCOMPLETE_FRAMES_TO_HOLD:
                consensus = "??????"
                consensus_ok = False

            # Motion dihitung hanya pada area ROI yang sedang dianalisis.
            gray = cv2.cvtColor(process_frame, cv2.COLOR_BGR2GRAY)
            mean_diff, motion_ratio, motion_detected = motion_measure(
                previous_gray, gray
            )
            previous_gray = gray.copy()

            if quality_ok and motion_detected:
                motion_confirm_count += 1
            else:
                motion_confirm_count = max(0, motion_confirm_count - 1)

            # Pembacaan awal yang stabil menjadi baseline, bukan event transisi.
            if last_confirmed_reading is None and consensus_ok:
                last_confirmed_reading = consensus
                transition_status = "COUNTER AWAL TERVERIFIKASI"

            # Mulai kandidat timer hanya jika:
            # - kualitas gambar baik,
            # - ada bukti gerakan terkonfirmasi,
            # - pembacaan saat ini tidak sama dengan nilai valid sebelumnya
            #   atau belum stabil selama proses gerakan.
            if (
                not transition_active
                and last_confirmed_reading is not None
                and quality_ok
                and motion_confirm_count >= MOTION_CONFIRM_FRAMES
            ):
                transition_active = True
                transition_start = time.time()
                transition_old_reading = last_confirmed_reading
                candidate_reading = None
                candidate_stable_count = 0
                transition_status = "KANDIDAT PERPINDAHAN - VERIFIKASI"

            # Selama transisi, cari nilai baru yang berbeda dan stabil.
            if transition_active:
                now = time.time()

                if consensus_ok and consensus != transition_old_reading:
                    if candidate_reading == consensus:
                        candidate_stable_count += 1
                    else:
                        candidate_reading = consensus
                        candidate_stable_count = 1
                elif not consensus_ok:
                    candidate_stable_count = 0
                    candidate_reading = None

                if (
                    candidate_reading is not None
                    and candidate_stable_count >= NEW_READING_STABLE_FRAMES
                ):
                    duration, saved_path = save_transition_event(
                        transition_old_reading,
                        candidate_reading,
                        transition_start,
                        now,
                        frame,
                    )
                    print(
                        f"TRANSISI TERVERIFIKASI: {transition_old_reading} -> "
                        f"{candidate_reading} | durasi {duration:.3f} detik"
                    )
                    if saved_path:
                        print("Foto tersimpan:", saved_path)

                    last_confirmed_reading = candidate_reading
                    transition_active = False
                    transition_start = None
                    transition_old_reading = None
                    candidate_reading = None
                    candidate_stable_count = 0
                    motion_confirm_count = 0
                    motion_history.clear()
                    transition_status = (
                        f"TRANSISI TERCATAT: {last_confirmed_reading}"
                    )

                elif now - transition_start > TRANSITION_TIMEOUT_SECONDS:
                    print(
                        "Kandidat transisi dibatalkan: melewati batas waktu "
                        "tanpa angka baru yang stabil."
                    )
                    transition_active = False
                    transition_start = None
                    transition_old_reading = None
                    candidate_reading = None
                    candidate_stable_count = 0
                    motion_confirm_count = 0
                    transition_status = "KANDIDAT DIBATALKAN - MENUNGGU STABIL"
                    history.clear()

            # Jika tidak ada transisi aktif dan pembacaan stabil sama dengan
            # baseline, perbarui status saja. Jangan membuat event duplikat.
            if not transition_active and consensus_ok:
                if last_confirmed_reading is None:
                    last_confirmed_reading = consensus
                elif consensus == last_confirmed_reading:
                    transition_status = f"COUNTER STABIL: {consensus}"

            # Gambar kotak deteksi.
            for det in detections:
                x1 = det["x1"] + offset_x
                y1 = det["y1"] + offset_y
                x2 = det["x2"] + offset_x
                y2 = det["y2"] + offset_y
                same = det["yolo_digit"] == det["cnn_digit"]
                color = (40, 200, 40) if same else (0, 165, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = (
                    f"Y:{det['yolo_digit']} {det['yolo_conf']:.2f} "
                    f"C:{det['cnn_digit']} {det['cnn_conf']:.2f}"
                )
                cv2.putText(
                    display, label, (x1, max(300, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
                )

            now = time.time()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            previous_time = now

            panel_h = 300
            cv2.rectangle(
                display, (0, 0), (display.shape[1], panel_h),
                (20, 20, 20), -1
            )

            if inference_error:
                validation = "ERROR INFERENSI - PERIKSA TERMINAL"
                validation_color = (0, 0, 255)
            elif count != EXPECTED_DIGITS:
                validation = f"DETEKSI DIGIT {count}/{EXPECTED_DIGITS}"
                validation_color = (0, 165, 255)
            elif not quality_ok:
                validation = "KUALITAS GAMBAR TIDAK LAYAK"
                validation_color = (0, 165, 255)
            elif not consensus_ok:
                validation = "YOLO/CNN BELUM SEPAKAT ATAU BELUM STABIL"
                validation_color = (0, 165, 255)
            else:
                validation = "PEMBACAAN TERVERIFIKASI"
                validation_color = (60, 230, 80)

            if transition_active and transition_start is not None:
                elapsed = time.time() - transition_start
                timer_text = f"TIMER KANDIDAT: {elapsed:.2f} detik"
                timer_color = (0, 200, 255)
            else:
                timer_text = "TIMER: BELUM AKTIF"
                timer_color = (200, 200, 200)

            lines = [
                ("OMONS TRANSITION MONITOR V2", (255, 255, 255), 0.62, 2),
                (f"YOLO sekarang: {yolo_now or '-'} | stabil: {yolo_stable}", (100, 220, 255), 0.46, 1),
                (f"CNN sekarang : {cnn_now or '-'} | stabil: {cnn_stable}", (120, 255, 120), 0.46, 1),
                (f"KONSENSUS: {consensus}", (245, 245, 245), 0.52, 1),
                (f"VALIDASI: {validation}", validation_color, 0.46, 2),
                (f"COUNTER TERAKHIR VALID: {last_confirmed_reading or '-'}", (255, 255, 255), 0.46, 1),
                (f"STATUS: {transition_status}", (0, 220, 255), 0.44, 1),
                (timer_text, timer_color, 0.50, 2),
                (f"Quality: sharp={sharpness:.1f}/{MIN_SHARPNESS:.0f} contrast={contrast:.1f}/{MIN_CONTRAST_STD:.0f} | motion={mean_diff:.1f} ratio={motion_ratio:.3f}", (210, 210, 210), 0.38, 1),
                (f"Motion confirm: {motion_confirm_count}/{MOTION_CONFIRM_FRAMES} | good frames: {len(good_rows)} | FPS: {fps:.1f}", (210, 210, 210), 0.40, 1),
                ("R pilih ROI | C reset ROI | S screenshot | Q keluar", (180, 220, 255), 0.40, 1),
            ]

            y = 23
            for text, color, scale, thickness in lines:
                cv2.putText(
                    display, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA
                )
                y += 25

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                selected = cv2.selectROI(
                    "Pilih area enam digit - ENTER untuk konfirmasi",
                    frame,
                    showCrosshair=True,
                    fromCenter=False,
                )
                cv2.destroyWindow(
                    "Pilih area enam digit - ENTER untuk konfirmasi"
                )
                sx, sy, sw, sh = [int(v) for v in selected]
                if sw > 0 and sh > 0:
                    roi_rect = (sx, sy, sw, sh)
                    history.clear()
                    previous_gray = None
                    last_confirmed_reading = None
                    transition_active = False
                    transition_start = None
                    motion_confirm_count = 0
                    transition_status = "ROI DIUBAH - MENUNGGU BASELINE BARU"
                    print("ROI aktif:", roi_rect)
            elif key in (ord("c"), ord("C")):
                roi_rect = None
                history.clear()
                previous_gray = None
                last_confirmed_reading = None
                transition_active = False
                transition_start = None
                motion_confirm_count = 0
                transition_status = "ROI RESET - MENUNGGU BASELINE BARU"
                print("ROI direset.")
            elif key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = CAPTURE_DIR / f"omons_v2_{stamp}.jpg"
                if cv2.imwrite(str(path), display):
                    print("Screenshot tersimpan:", path)

    except KeyboardInterrupt:
        print("Program dihentikan pengguna.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Kamera ditutup. OMONS selesai.")


if __name__ == "__main__":
    main()
