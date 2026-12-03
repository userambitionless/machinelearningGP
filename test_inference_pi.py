# Uji inferensi sementara untuk handover Tim 1 -> Tim 2
# Memakai fungsi dari V2.6 original, tanpa GUI, tanpa mengubah source.
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path("/home/omons/omons")
V26 = ROOT / "source" / "webcam_test_omons_v2_6_quality_gate_original.py"
YOLO_PATH = ROOT / "models" / "best_finetune.pt"
CNN_PATH = ROOT / "models" / "cpd_cnn_robust_best.pt"
TEST_DIR = ROOT / "test_images"

cv2.setNumThreads(1)
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location("omons_v26", str(V26))
v26 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v26)

print("=" * 70)
print("UJI INFERENSI OMONS DI RASPBERRY PI (GAMBAR SIMULASI)")
print("=" * 70)
print("YOLO :", YOLO_PATH)
print("CNN  :", CNN_PATH)
print("threshold shar/contrast awal:", v26.MIN_SHARPNESS, "/", v26.MIN_CONTRAST_STD)

started = time.time()
yolo = YOLO(str(YOLO_PATH))
cnn_model, checkpoint = v26.load_cnn_model(str(CNN_PATH))
v26.cnn_model_global = cnn_model
print(f"Model dimuat dalam {time.time() - started:.2f} detik")
print("CNN best_epoch:", checkpoint.get("best_epoch", "-") if isinstance(checkpoint, dict) else "-")

images = sorted(
    p for p in TEST_DIR.iterdir()
    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
)
if not images:
    print("TIDAK ADA GAMBAR DI", TEST_DIR)
    sys.exit(1)

for path in images:
    frame = cv2.imread(str(path))
    if frame is None:
        print("GAGAL MEMBACA:", path)
        continue

    print("\n" + "-" * 70)
    print("GAMBAR:", path.name, "| ukuran:", f"{frame.shape[1]}x{frame.shape[0]}")

    started = time.time()
    try:
        detections, fallback_used = v26.detect_digits(yolo, frame)
    except Exception as exc:
        print("ERROR INFERENSI:", type(exc).__name__, exc)
        continue
    elapsed = time.time() - started

    sharpness, contrast, quality_ok = v26.estimate_digit_image_quality(frame, detections)
    print(f"Jumlah deteksi: {len(detections)}/6 | CLAHE fallback: {'YA' if fallback_used else 'TIDAK'}")
    print(f"Waktu inferensi YOLO+CNN: {elapsed:.2f} detik")
    print(f"Kualitas: sharpness={sharpness:.1f}/{v26.MIN_SHARPNESS:.0f} "
          f"contrast={contrast:.1f}/{v26.MIN_CONTRAST_STD:.0f} layak={'YA' if quality_ok else 'TIDAK'}")

    if not detections:
        print("Tidak ada digit terdeteksi.")
        annotated = frame.copy()
    else:
        yolo_now = "".join(str(d["yolo_digit"]) for d in detections)
        cnn_now = "".join(str(d["cnn_digit"]) for d in detections)
        print("YOLO sekarang :", yolo_now)
        print("CNN sekarang  :", cnn_now)
        for idx, det in enumerate(detections, start=1):
            agree = "SAMA" if det["yolo_digit"] == det["cnn_digit"] else "BEDA"
            print(
                f"  pos {idx}: box=({det['x1']},{det['y1']})-({det['x2']},{det['y2']}) "
                f"Y={det['yolo_digit']} ({det['yolo_conf']:.2f}) "
                f"C={det['cnn_digit']} ({det['cnn_conf']:.2f}) {agree} "
                f"src={det.get('source', '-')}"
            )

        # Uji mekanisme temporal voting dengan 11 frame identik.
        rows = [detections for _ in range(v26.SMOOTHING_FRAMES)]
        yolo_stable, yolo_support = v26.temporal_vote(rows, "yolo_digit", "yolo_conf")
        cnn_stable, cnn_support = v26.temporal_vote(rows, "cnn_digit", "cnn_conf")
        consensus, unresolved, consensus_ok = v26.make_consensus(yolo_stable, cnn_stable)
        print("Temporal (11 frame identik - uji mekanisme):")
        print("  YOLO stabil:", yolo_stable, "| CNN stabil:", cnn_stable)
        print("  Konsensus  :", consensus, "| sepakat:", consensus_ok, "| posisi bermasalah:", unresolved)

        annotated = frame.copy()
        for det in detections:
            color = (40, 200, 40) if det["yolo_digit"] == det["cnn_digit"] else (0, 165, 255)
            cv2.rectangle(annotated, (det["x1"], det["y1"]), (det["x2"], det["y2"]), color, 2)
            label = f"Y:{det['yolo_digit']} C:{det['cnn_digit']}"
            cv2.putText(annotated, label, (det["x1"], max(20, det["y1"] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    out_path = TEST_DIR / f"annotated_{path.stem}.jpg"
    cv2.imwrite(str(out_path), annotated)
    print("Gambar anotasi:", out_path)

print("\nSELESAI")
