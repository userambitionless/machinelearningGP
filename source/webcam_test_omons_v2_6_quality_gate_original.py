# ============================================================
# OMONS V2.6 - ROI ZOOM + BLUR/CONTRAST QUALITY GATE
# YOLO + ROBUST CNN + OpenCV
#
# Improvements over V2.4:
# 1) Lower YOLO confidence threshold (0.10) to recover weak detections.
# 2) Class-aware NMS (agnostic_nms=False) so adjacent different digits
#    are less likely to suppress each other.
# 3) If the original frame does not yield exactly six boxes, retry YOLO
#    on a CLAHE-enhanced copy and merge near-identical boxes.
# 4) Temporal voting over up to 11 complete six-digit frames.
# 5) Per-position confidence-weighted voting. Conflicts remain '?' rather
#    than being forced into an unverified reading.
# 6) Quality gate: only complete, sufficiently sharp/high-contrast frames
#    enter the temporal vote. Blurry frames remain visible but are not used
#    to strengthen a candidate.
# 7) Shows a sharpness/contrast score to help diagnose focus and glare.
#
# No OCR. This does not retrain either model.
# R = select digit ROI | C = reset ROI | Q = quit | S = save screenshot
# ============================================================

from pathlib import Path
from collections import deque, Counter, defaultdict
from datetime import datetime
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


# ----------------------------
# 1. MODEL PATHS
# ----------------------------
BASE_DIR = Path(r"D:\Farrell\Semester 7 - Magang\MACHINE LEARNING")
YOLO_CANDIDATES = [
    BASE_DIR / "best" / "v2" / "best_finetune.pt",
    BASE_DIR / "best" / "v2" / "best.pt",
]
CNN_DIR = (
    BASE_DIR
    / "DATASET"
    / "DATASET GITHUB"
    / "best cdd"
    / "best revisi"
)
CNN_EXPECTED_NAME = "cpd_cnn_robust_best.pt"


# ----------------------------
# 2. SETTINGS
# ----------------------------
CAMERA_INDICES = [0, 1, 2]
YOLO_CONFIDENCE = 0.10       # Lower threshold to recover weaker digit boxes
YOLO_IOU = 0.50
YOLO_AGNOSTIC_NMS = False    # Keep class-aware NMS for adjacent different digits
YOLO_IMAGE_SIZE = 640        # Keep responsive FPS on CPU
YOLO_MAX_DET = 40
CNN_IMAGE_SIZE = 28
DEVICE = "cpu"
EXPECTED_DIGITS = 6
SMOOTHING_FRAMES = 11
MIN_COMPLETE_FRAMES = 5      # Need at least 5 complete six-digit frames
MIN_VOTE_SUPPORT = 0.60      # Winning digit must appear in >=60% of valid frames
MAX_INCOMPLETE_FRAMES_TO_HOLD = 2
USE_CLAHE_FALLBACK = True
# Initial heuristic thresholds; tune only after observing scores on your camera.
MIN_SHARPNESS = 35.0       # variance of Laplacian on original digit crops
MIN_CONTRAST_STD = 25.0    # grayscale standard deviation of digit crops
WINDOW_NAME = "OMONS - YOLO + ROBUST CNN V2.6 (QUALITY GATE)"


# ----------------------------
# 3. CNN ARCHITECTURE
# Must match the CNN trained in Colab.
# ----------------------------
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


# ----------------------------
# 4. FIND MODEL FILES
# ----------------------------
def find_yolo_weights():
    for path in YOLO_CANDIDATES:
        if path.is_file():
            return path
    checked = "\n".join(f"- {p}" for p in YOLO_CANDIDATES)
    raise FileNotFoundError(
        "Bobot YOLO tidak ditemukan. Lokasi yang diperiksa:\n" + checked
    )


def find_cnn_weights():
    if not CNN_DIR.is_dir():
        raise FileNotFoundError(f"Folder CNN tidak ditemukan:\n{CNN_DIR}")

    exact = CNN_DIR / CNN_EXPECTED_NAME
    if exact.is_file():
        return exact

    # Handles duplicate download names like "(1).pt" and "(2).pt".
    candidates = list(CNN_DIR.rglob("cpd_cnn_robust_best*.pt"))
    if not candidates:
        candidates = [
            p for p in CNN_DIR.rglob("*.pt")
            if "robust" in p.name.lower()
            and ("cnn" in p.name.lower() or "cpd" in p.name.lower())
        ]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    available = [str(p) for p in CNN_DIR.rglob("*.pt")]
    details = "\n".join(available) if available else "(tidak ada file .pt)"
    raise FileNotFoundError(
        f"Model CNN robust tidak ditemukan di:\n{CNN_DIR}\n\n"
        f"File .pt yang ditemukan:\n{details}"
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
    return model, checkpoint


# ----------------------------
# 5. CNN PREPROCESSING (V2 FOUR-VIEW AVERAGING)
# ----------------------------
def to_tensor(gray_image):
    interpolation = (
        cv2.INTER_AREA
        if max(gray_image.shape[:2]) > CNN_IMAGE_SIZE
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(
        gray_image,
        (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE),
        interpolation=interpolation,
    )
    arr = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


def make_aspect_fit(gray, invert=False):
    source = cv2.bitwise_not(gray) if invert else gray.copy()
    h, w = source.shape[:2]
    if h < 1 or w < 1:
        return None

    edge = np.concatenate([source[0, :], source[-1, :], source[:, 0], source[:, -1]])
    background = int(np.median(edge))
    margin = 2
    available = CNN_IMAGE_SIZE - margin * 2
    scale = min(available / w, available / h)
    new_w = max(1, min(available, int(round(w * scale))))
    new_h = max(1, min(available, int(round(h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(source, (new_w, new_h), interpolation=interpolation)

    canvas = np.full((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE), background, dtype=np.uint8)
    x0 = (CNN_IMAGE_SIZE - new_w) // 2
    y0 = (CNN_IMAGE_SIZE - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def prepare_digit_tensors(crop):
    if crop is None or crop.size == 0:
        return []

    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    stretched = cv2.resize(
        gray,
        (CNN_IMAGE_SIZE, CNN_IMAGE_SIZE),
        interpolation=cv2.INTER_AREA if max(gray.shape[:2]) > CNN_IMAGE_SIZE else cv2.INTER_CUBIC,
    )
    views = [
        stretched,
        cv2.bitwise_not(stretched),
        make_aspect_fit(gray, invert=False),
        make_aspect_fit(gray, invert=True),
    ]
    return [to_tensor(view) for view in views if view is not None]


def classify_crop(cnn_model, crop):
    tensors = prepare_digit_tensors(crop)
    if not tensors:
        return None, 0.0

    batch = torch.cat(tensors, dim=0).to(DEVICE)
    with torch.inference_mode():
        logits = cnn_model(batch)
        probs = torch.softmax(logits, dim=1)
        mean_probs = probs.mean(dim=0)
        confidence, prediction = torch.max(mean_probs, dim=0)
    return int(prediction.item()), float(confidence.item())


# ----------------------------
# 6. YOLO DETECTIONS + CLAHE RETRY
# ----------------------------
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


def estimate_digit_image_quality(frame, detections):
    """Estimate focus and contrast from the detected digit crops.

    This is a heuristic quality gate, not a measure of correctness.
    A frame qualifies only if it contains six detections and the median
    sharpness/contrast exceed the configured thresholds.
    """
    sharpness_scores = []
    contrast_scores = []

    for det in detections:
        crop = crop_with_padding(
            frame,
            det["x1"], det["y1"], det["x2"], det["y2"],
            padding_ratio=0.03,
        )
        if crop is None or crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        # Laplacian variance is a common approximate sharpness metric.
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())

        if np.isfinite(sharpness):
            sharpness_scores.append(sharpness)
        if np.isfinite(contrast):
            contrast_scores.append(contrast)

    sharpness_median = float(np.median(sharpness_scores)) if sharpness_scores else 0.0
    contrast_median = float(np.median(contrast_scores)) if contrast_scores else 0.0

    enough_digits = len(detections) == EXPECTED_DIGITS
    quality_ok = (
        enough_digits
        and sharpness_median >= MIN_SHARPNESS
        and contrast_median >= MIN_CONTRAST_STD
    )
    return sharpness_median, contrast_median, quality_ok


def make_clahe_frame(frame):
    """Improve local contrast for a fallback detection pass only."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def box_iou(a, b):
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])
    inter = max(0, right - left) * max(0, bottom - top)
    area_a = max(1, a["x2"] - a["x1"]) * max(1, a["y2"] - a["y1"])
    area_b = max(1, b["x2"] - b["x1"]) * max(1, b["y2"] - b["y1"])
    return inter / max(area_a + area_b - inter, 1)


def center_x(det):
    return (det["x1"] + det["x2"]) / 2.0


def merge_duplicate_boxes(candidates):
    """Merge same-position predictions from original and enhanced passes."""
    ranked = sorted(candidates, key=lambda item: item["yolo_conf"], reverse=True)
    kept = []
    for candidate in ranked:
        duplicate = False
        candidate_width = max(1, candidate["x2"] - candidate["x1"])
        for previous in kept:
            previous_width = max(1, previous["x2"] - previous["x1"])
            close_centers = abs(center_x(candidate) - center_x(previous)) < (
                0.35 * max(candidate_width, previous_width)
            )
            # A strong spatial overlap plus close centers means this is likely
            # the same physical digit detected on both passes.
            if box_iou(candidate, previous) >= 0.45 and close_centers:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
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
            "cx": (x1 + x2) / 2.0,
            "yolo_digit": class_id,
            "yolo_conf": confidence,
            "source": "CLAHE" if enhanced else "ORIGINAL",
        })
    return candidates


def detect_digits(yolo_model, frame):
    # First pass on original webcam frame.
    candidates = detect_yolo_boxes(yolo_model, frame, enhanced=False)
    used_fallback = False

    # Retry on a contrast-enhanced frame only when count is not exactly six.
    # This limits the performance cost and avoids double-processing every frame.
    if USE_CLAHE_FALLBACK and len(candidates) != EXPECTED_DIGITS:
        enhanced_candidates = detect_yolo_boxes(yolo_model, frame, enhanced=True)
        candidates = merge_duplicate_boxes(candidates + enhanced_candidates)
        used_fallback = True
    else:
        candidates = sorted(candidates, key=center_x)

    # Run CNN on original-frame crops, not on the contrast-modified image.
    detections = []
    for det in candidates:
        crop = crop_with_padding(
            frame, det["x1"], det["y1"], det["x2"], det["y2"]
        )
        cnn_digit, cnn_conf = classify_crop(cnn_model_global, crop)
        if cnn_digit is None:
            continue
        item = dict(det)
        item["cnn_digit"] = cnn_digit
        item["cnn_conf"] = cnn_conf
        detections.append(item)

    detections.sort(key=center_x)
    return detections, used_fallback


# ----------------------------
# 7. CAMERA HELPERS
# ----------------------------
def open_camera():
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]
    for camera_index in CAMERA_INDICES:
        for backend_name, backend in backends:
            print(f"Mencoba kamera {camera_index} - {backend_name}...")
            camera = cv2.VideoCapture(camera_index, backend)
            if not camera.isOpened():
                camera.release()
                continue

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(20):
                ok, frame = camera.read()
                if ok and frame is not None and frame.size > 0:
                    print(f"Webcam aktif: index={camera_index}, backend={backend_name}")
                    return camera, frame
                time.sleep(0.1)
            camera.release()

    raise RuntimeError(
        "Webcam tidak berhasil mengirim frame. Tutup aplikasi lain yang memakai kamera; "
        "jika memakai webcam eksternal, pastikan terhubung."
    )


# ----------------------------
# 8. TEMPORAL VOTING PER DIGIT
# ----------------------------
def temporal_vote(rows, digit_key, confidence_key):
    """Confidence-weighted vote at each position using complete six-digit rows."""
    if not rows:
        return "??????", [0.0] * EXPECTED_DIGITS

    output = []
    supports = []

    for position in range(EXPECTED_DIGITS):
        counts = Counter()
        weighted = defaultdict(float)
        for row in rows:
            detection = row[position]
            digit = str(detection[digit_key])
            confidence = float(detection[confidence_key])
            counts[digit] += 1
            # A small floor ensures even a lower-confidence correct vote counts,
            # while higher-confidence votes modestly influence ties.
            weighted[digit] += 0.25 + max(0.0, min(confidence, 1.0))

        best_digit = sorted(
            weighted.keys(),
            key=lambda d: (weighted[d], counts[d]),
            reverse=True,
        )[0]
        vote_count = counts[best_digit]
        support = vote_count / len(rows)
        supports.append(support)
        required_votes = max(3, int(np.ceil(len(rows) * MIN_VOTE_SUPPORT)))

        if len(rows) >= 3 and vote_count >= required_votes:
            output.append(best_digit)
        else:
            output.append("?")

    return "".join(output), supports


def make_consensus(yolo_stable, cnn_stable):
    candidate = []
    unresolved = []
    for position, (y_digit, c_digit) in enumerate(
        zip(yolo_stable, cnn_stable), start=1
    ):
        if y_digit != "?" and c_digit != "?" and y_digit == c_digit:
            candidate.append(y_digit)
        else:
            candidate.append("?")
            unresolved.append(position)
    return "".join(candidate), unresolved, len(unresolved) == 0


# ----------------------------
# 9. MAIN PROGRAM
# ----------------------------
# detect_digits uses the loaded CNN model; stored here to keep its helper signature tidy.
cnn_model_global = None


def main():
    global cnn_model_global
    cv2.setNumThreads(1)

    print("=" * 64)
    print("OMONS V2.6 - SIX DIGITS + ROI + IMAGE QUALITY GATE")
    print("=" * 64)
    print("YOLO confidence:", YOLO_CONFIDENCE)
    print("YOLO image size:", YOLO_IMAGE_SIZE)
    print("Temporal history:", SMOOTHING_FRAMES, "frames")
    print("Target length:", EXPECTED_DIGITS, "digits")
    print("Quality gate: sharpness >=", MIN_SHARPNESS, "and contrast >=", MIN_CONTRAST_STD)

    try:
        yolo_path = find_yolo_weights()
        print("YOLO:", yolo_path)
        yolo_model = YOLO(str(yolo_path))
        print("YOLO berhasil dimuat.")

        cnn_path = find_cnn_weights()
        print("CNN :", cnn_path)
        cnn_model_global, checkpoint = load_cnn_model(cnn_path)
        print("CNN berhasil dimuat.")
        if isinstance(checkpoint, dict):
            if "best_epoch" in checkpoint:
                print("CNN best epoch:", checkpoint["best_epoch"])
            if "val_robust_accuracy" in checkpoint:
                print(
                    f"Validation robust: {checkpoint['val_robust_accuracy'] * 100:.2f}%"
                )
    except Exception as error:
        print("\nGAGAL MEMUAT MODEL")
        print(type(error).__name__ + ":", error)
        input("Tekan Enter untuk menutup program...")
        return

    try:
        camera, pending_frame = open_camera()
    except Exception as error:
        print("\nGAGAL MEMBUKA WEBCAM")
        print(type(error).__name__ + ":", error)
        input("Tekan Enter untuk menutup program...")
        return

    frame_history = deque(maxlen=SMOOTHING_FRAMES)
    roi_rect = None  # (x, y, width, height), selected with R
    previous_time = time.time()
    fps = 0.0
    failed_reads = 0
    consecutive_incomplete = 0
    fallback_used = False

    print("\nWEBCAM AKTIF | R = pilih area 6 digit | C = reset area | Q = keluar | S = screenshot")
    print("Pilih ROI yang mencakup keenam digit beserta sedikit margin, bukan seluruh layar.")

    try:
        while True:
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = camera.read()
                if not ok or frame is None or frame.size == 0:
                    failed_reads += 1
                    if failed_reads >= 15:
                        print("Webcam gagal memberi frame 15 kali berturut-turut.")
                        break
                    time.sleep(0.05)
                    continue
                failed_reads = 0

            display = frame.copy()
            inference_error = None

            # If ROI is selected, infer only on that crop. This makes the digit
            # row occupy more of YOLO's inference canvas and reduces background clutter.
            # Coordinates returned by YOLO stay ROI-relative until drawing.
            offset_x = 0
            offset_y = 0
            process_frame = frame

            if roi_rect is not None:
                rx, ry, rw, rh = roi_rect
                frame_h, frame_w = frame.shape[:2]
                rx = max(0, min(int(rx), frame_w - 1))
                ry = max(0, min(int(ry), frame_h - 1))
                rw = max(1, min(int(rw), frame_w - rx))
                rh = max(1, min(int(rh), frame_h - ry))
                roi_rect = (rx, ry, rw, rh)
                process_frame = frame[ry:ry + rh, rx:rx + rw]
                offset_x, offset_y = rx, ry
                cv2.rectangle(
                    display, (rx, ry), (rx + rw, ry + rh),
                    (255, 190, 0), 2
                )

            try:
                detections, fallback_used = detect_digits(yolo_model, process_frame)
            except Exception as error:
                detections = []
                inference_error = f"{type(error).__name__}: {str(error)[:90]}"
                fallback_used = False

            detections.sort(key=center_x)
            current_count = len(detections)
            sharpness_score, contrast_score, quality_ok = estimate_digit_image_quality(
                process_frame, detections
            )

            # Keep all frames in the history, but only sharp, complete frames
            # are allowed to vote. This prevents blurry frames from reinforcing
            # unstable digits. Bad-quality frames are still shown on screen.
            frame_history.append({
                "detections": detections,
                "quality_ok": quality_ok,
                "count": current_count,
            })

            if current_count == EXPECTED_DIGITS:
                consecutive_incomplete = 0
            else:
                consecutive_incomplete += 1

            yolo_now = "".join(str(d["yolo_digit"]) for d in detections)
            cnn_now = "".join(str(d["cnn_digit"]) for d in detections)

            # Vote only on recent frames with exactly six detections AND good image quality.
            complete_rows = [
                entry["detections"]
                for entry in frame_history
                if entry["count"] == EXPECTED_DIGITS and entry["quality_ok"]
            ]
            complete_count = len(complete_rows)

            if complete_count:
                yolo_stable, yolo_support = temporal_vote(
                    complete_rows, "yolo_digit", "yolo_conf"
                )
                cnn_stable, cnn_support = temporal_vote(
                    complete_rows, "cnn_digit", "cnn_conf"
                )
                consensus, unresolved_positions, consensus_ok = make_consensus(
                    yolo_stable, cnn_stable
                )
            else:
                yolo_stable = "??????"
                cnn_stable = "??????"
                consensus = "??????"
                unresolved_positions = list(range(1, EXPECTED_DIGITS + 1))
                consensus_ok = False
                yolo_support = [0.0] * EXPECTED_DIGITS
                cnn_support = [0.0] * EXPECTED_DIGITS

            # Do not use an old candidate indefinitely if recent frames are incomplete.
            if consecutive_incomplete > MAX_INCOMPLETE_FRAMES_TO_HOLD:
                consensus = "??????"
                consensus_ok = False
                unresolved_positions = list(range(1, EXPECTED_DIGITS + 1))

            # Validation message.
            if inference_error:
                validation_text = "INFERENCE ERROR - LIHAT TERMINAL"
                validation_color = (0, 0, 255)
            elif current_count == 0:
                validation_text = f"MENUNGGU DETEKSI (0/{EXPECTED_DIGITS})"
                validation_color = (180, 180, 180)
            elif current_count != EXPECTED_DIGITS:
                validation_text = (
                    f"DETEKSI {current_count}/{EXPECTED_DIGITS}; CARI 6 DIGIT"
                )
                validation_color = (0, 165, 255)
            elif not quality_ok:
                validation_text = "FRAME KURANG TAJAM/KONTRAS - TUNGGU FOKUS"
                validation_color = (0, 165, 255)
            elif complete_count < MIN_COMPLETE_FRAMES:
                validation_text = f"STABILISASI FRAME TAJAM {complete_count}/{MIN_COMPLETE_FRAMES}"
                validation_color = (0, 200, 255)
            elif consecutive_incomplete > MAX_INCOMPLETE_FRAMES_TO_HOLD:
                validation_text = "FRAME TIDAK LENGKAP BERULANG - KANDIDAT DITAHAN"
                validation_color = (0, 165, 255)
            elif consensus_ok:
                validation_text = "YOLO + CNN SEPAKAT SECARA TEMPORAL"
                validation_color = (60, 230, 80)
            else:
                validation_text = "BELUM SEPAKAT POS " + ",".join(map(str, unresolved_positions))
                validation_color = (0, 165, 255)

            # Draw boxes in original full-frame coordinates. The inference may
            # operate on a selected ROI, so add the ROI origin back to each box.
            for item in detections:
                x1 = item["x1"] + offset_x
                y1 = item["y1"] + offset_y
                x2 = item["x2"] + offset_x
                y2 = item["y2"] + offset_y
                same = item["yolo_digit"] == item["cnn_digit"]
                color = (40, 200, 40) if same else (0, 165, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = (
                    f"Y:{item['yolo_digit']} {item['yolo_conf']:.2f} "
                    f"C:{item['cnn_digit']} {item['cnn_conf']:.2f}"
                )
                label_y = max(285, y1 - 6)
                cv2.putText(
                    display, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA,
                )

            now = time.time()
            instantaneous_fps = 1.0 / max(now - previous_time, 1e-6)
            fps = instantaneous_fps if fps == 0 else 0.85 * fps + 0.15 * instantaneous_fps
            previous_time = now

            panel_height = 282
            cv2.rectangle(display, (0, 0), (display.shape[1], panel_height), (20, 20, 20), -1)
            fallback_label = "YA" if fallback_used else "TIDAK"
            lines = [
                ("OMONS V2.5 | SIX DIGITS + ROI ZOOM + TEMPORAL CONSENSUS", (255, 255, 255), 0.60, 2),
                (f"YOLO sekarang ({current_count}/{EXPECTED_DIGITS}): {yolo_now or '-'}", (100, 220, 255), 0.52, 1),
                (f"YOLO stabil: {yolo_stable}", (100, 220, 255), 0.52, 1),
                (f"CNN sekarang ({current_count}/{EXPECTED_DIGITS}): {cnn_now or '-'}", (120, 255, 120), 0.52, 1),
                (f"CNN stabil : {cnn_stable}", (120, 255, 120), 0.52, 1),
                (f"KANDIDAT   : {consensus}  (? = belum sepakat)", (245, 245, 245), 0.52, 1),
                (f"VALIDASI: {validation_text}", validation_color, 0.50, 2),
                (f"Frame tajam: {complete_count}/{SMOOTHING_FRAMES} | CLAHE: {fallback_label} | FPS: {fps:.1f}", (200, 200, 200), 0.42, 1),
                (f"Kualitas gambar: sharpness={sharpness_score:.0f}/{MIN_SHARPNESS:.0f} | contrast={contrast_score:.0f}/{MIN_CONTRAST_STD:.0f} | layak={'YA' if quality_ok else 'TIDAK'}", (120, 255, 120) if quality_ok else (0, 165, 255), 0.40, 1),
                ((f"ROI AKTIF {roi_rect[2]}x{roi_rect[3]} | R pilih ulang | C reset ROI | S screenshot | Q keluar") if roi_rect else "ROI: FULL FRAME | Tekan R untuk pilih area enam digit | C reset ROI", (180, 220, 255), 0.40, 1),
            ]
            y = 22
            for text, color, scale, thickness in lines:
                cv2.putText(
                    display, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA,
                )
                y += 25

            if inference_error:
                cv2.putText(
                    display, inference_error[:110], (12, panel_height + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2, cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                # Select only the row of six target digits. Do not include
                # labels such as "km", browser chrome, or unrelated objects.
                try:
                    selected = cv2.selectROI(
                        "Pilih area enam digit - tekan ENTER untuk konfirmasi",
                        frame,
                        showCrosshair=True,
                        fromCenter=False,
                    )
                    cv2.destroyWindow(
                        "Pilih area enam digit - tekan ENTER untuk konfirmasi"
                    )
                    sx, sy, sw, sh = [int(v) for v in selected]
                    if sw > 0 and sh > 0:
                        roi_rect = (sx, sy, sw, sh)
                        frame_history.clear()
                        consecutive_incomplete = 0
                        print("ROI diaktifkan:", roi_rect)
                    else:
                        print("Pemilihan ROI dibatalkan; pengaturan tetap.")
                except cv2.error as error:
                    print("Gagal memilih ROI:", error)
            elif key in (ord("c"), ord("C")):
                roi_rect = None
                frame_history.clear()
                consecutive_incomplete = 0
                print("ROI direset. Deteksi kembali memakai seluruh frame.")
            elif key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out = BASE_DIR / f"omons_v2_6_{stamp}.png"
                if cv2.imwrite(str(out), display):
                    print("Screenshot tersimpan:", out)
                else:
                    print("Gagal menyimpan screenshot.")

    except KeyboardInterrupt:
        print("Program dihentikan oleh pengguna.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam ditutup. OMONS selesai.")


if __name__ == "__main__":
    main()
