#!/usr/bin/env python3
# ============================================================
# OMONS TRANSITION MONITOR - RASPBERRY PI 4
#adaptasi dari:
#  - omons_transition_monitor_v2_original.py (motion, timer, CSV)
#  - webcam_test_omons_v2_6_quality_gate_original.py (YOLO+CNN, quality gate, voting)
#
# Perbedaan penting terhadap program original:
#  - Webcam/cv2.VideoCapture -> Picamera2
#  - OpenCV Headless: tanpa imshow/waitKey/selectROI
#  - ROI berupa koordinat normalisasi di config_pi.json, bukan pilih manual
#  - Hanya models/best_finetune.pt yang dipakai (best.pt tidak dipakai)
#  - File original di source/ tidak diubah
# ============================================================
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SOURCE_V26 = ROOT / "source" / "webcam_test_omons_v2_6_quality_gate_original.py"
CONFIG_PATH = ROOT / "config_pi.json"
CAPTURE_DIR = ROOT / "captures"
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "transition_duration_log.csv"

DEFAULT_CONFIG = {
    "yolo_model": "models/best_finetune.pt",
    "cnn_model": "models/cpd_cnn_robust_best.pt",
    "roi_normalized": [0.0, 0.0, 1.0, 1.0],
    "camera": {"width": 1280, "height": 720, "fps": 8, "warmup_frames": 5},
    "detection": {
        "confidence": 0.10,
        "iou": 0.50,
        "imgsz": 640,
        "max_det": 40,
        "agnostic_nms": False,
        "clahe_fallback": True,
        "expected_digits": 6,
    },
    "quality": {"min_sharpness": 35.0, "min_contrast_std": 25.0},
    "temporal": {
        "history_frames": 11,
        "min_good_frames": 5,
        "min_position_support": 0.60,
        "max_incomplete_frames_to_hold": 2,
    },
    "motion": {
        "diff_threshold": 18.0,
        "pixel_threshold": 22,
        "min_ratio": 0.012,
        "confirm_frames": 2,
        "camera_shift_limit": 2.5,
        "min_correlation": 0.02,
    },
    "transition": {"new_reading_stable_frames": 5, "timeout_seconds": 30.0},
    "storage": {"max_captures": 200},
}


def deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=CONFIG_PATH):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            cfg = deep_merge(cfg, json.load(handle))
    else:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(cfg, handle, indent=2)
        print("Config default dibuat:", path)
    return cfg


def load_v26_helpers(cfg):
    if not SOURCE_V26.is_file():
        raise FileNotFoundError(f"File referensi V2.6 tidak ada: {SOURCE_V26}")
    spec = importlib.util.spec_from_file_location("omons_v26_pi", str(SOURCE_V26))
    v26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v26)

    detection = cfg["detection"]
    quality = cfg["quality"]
    temporal = cfg["temporal"]

    v26.DEVICE = "cpu"
    v26.EXPECTED_DIGITS = int(detection["expected_digits"])
    v26.YOLO_CONFIDENCE = float(detection["confidence"])
    v26.YOLO_IOU = float(detection["iou"])
    v26.YOLO_IMAGE_SIZE = int(detection["imgsz"])
    v26.YOLO_MAX_DET = int(detection["max_det"])
    v26.YOLO_AGNOSTIC_NMS = bool(detection["agnostic_nms"])
    v26.USE_CLAHE_FALLBACK = bool(detection["clahe_fallback"])
    v26.MIN_SHARPNESS = float(quality["min_sharpness"])
    v26.MIN_CONTRAST_STD = float(quality["min_contrast_std"])
    v26.SMOOTHING_FRAMES = int(temporal["history_frames"])
    v26.MIN_COMPLETE_FRAMES = int(temporal["min_good_frames"])
    v26.MIN_VOTE_SUPPORT = float(temporal["min_position_support"])
    v26.MAX_INCOMPLETE_FRAMES_TO_HOLD = int(temporal["max_incomplete_frames_to_hold"])
    return v26


def load_models(cfg, v26):
    yolo_path = ROOT / cfg["yolo_model"]
    cnn_path = ROOT / cfg["cnn_model"]
    for path in (yolo_path, cnn_path):
        if not path.is_file():
            raise FileNotFoundError(f"Model tidak ditemukan: {path}")
    print("YOLO:", yolo_path)
    print("CNN :", cnn_path)
    yolo = YOLO(str(yolo_path))
    cnn_model, checkpoint = v26.load_cnn_model(str(cnn_path))
    v26.cnn_model_global = cnn_model
    if isinstance(checkpoint, dict) and "best_epoch" in checkpoint:
        print("CNN best epoch:", checkpoint["best_epoch"])
    print("Model berhasil dimuat.")
    return yolo, cnn_model


def roi_from_config(frame, roi_normalized):
    x, y, w, h = [float(v) for v in roi_normalized]
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, min(int(round(x * frame_w)), frame_w - 1))
    y1 = max(0, min(int(round(y * frame_h)), frame_h - 1))
    x2 = max(x1 + 1, min(int(round((x + w) * frame_w)), frame_w))
    y2 = max(y1 + 1, min(int(round((y + h) * frame_h)), frame_h))
    return (x1, y1, x2 - x1, y2 - y1)


def motion_measure(previous_gray, current_gray, cfg):
    if previous_gray is None or current_gray is None:
        return 0.0, 0.0, False, 0.0
    if previous_gray.shape != current_gray.shape:
        return 0.0, 0.0, False, 0.0

    motion = cfg["motion"]
    shift, response = cv2.phaseCorrelate(
        np.float32(previous_gray), np.float32(current_gray)
    )
    global_shift = float(np.hypot(shift[0], shift[1]))
    diff = cv2.absdiff(previous_gray, current_gray)
    _, motion_mask = cv2.threshold(
        diff, int(motion["pixel_threshold"]), 255, cv2.THRESH_BINARY
    )
    ratio = float(np.count_nonzero(motion_mask)) / motion_mask.size
    mean_diff = float(diff.mean())
    disturbed = (
        global_shift > float(motion["camera_shift_limit"])
        or response < float(motion["min_correlation"])
    )
    detected = (
        not disturbed
        and mean_diff >= float(motion["diff_threshold"])
        and ratio >= float(motion["min_ratio"])
    )
    return mean_diff, ratio, detected, global_shift


def ensure_log_header():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8-sig") as handle:
            csv.writer(handle).writerow([
                "event_id", "previous_reading", "new_reading",
                "transition_start", "transition_end", "duration_seconds",
                "capture_path", "confirmation",
            ])


def rotate_captures(max_captures):
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        (p for p in CAPTURE_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")),
        key=lambda p: p.stat().st_mtime,
    )
    for old in files[:-max_captures] if max_captures > 0 else []:
        try:
            old.unlink()
        except OSError:
            pass


def save_event(old_reading, new_reading, start_time, end_time, frame, cfg):
    duration = max(0.0, end_time - start_time)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = CAPTURE_DIR / f"transition_{stamp}.jpg"
    cv2.imwrite(str(image_path), frame)
    rotate_captures(int(cfg["storage"]["max_captures"]))

    with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerow([
            stamp,
            old_reading,
            new_reading,
            datetime.fromtimestamp(start_time).isoformat(timespec="milliseconds"),
            datetime.fromtimestamp(end_time).isoformat(timespec="milliseconds"),
            f"{duration:.3f}",
            str(image_path),
            "YOLO_CNN_TEMPORAL_MOTION_CONFIRMED",
        ])
    print(
        f"TRANSISI TERVERIFIKASI: {old_reading} -> {new_reading} "
        f"| durasi {duration:.3f} detik | {image_path}"
    )
    return duration


def system_stats():
    temp = "?"
    try:
        temp = f"{int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000:.1f}C"
    except (OSError, ValueError):
        pass
    mem_free = "?"
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                mem_free = f"{int(line.split()[1]) / 1024:.0f}MB"
                break
    except OSError:
        pass
    try:
        disk = shutil.disk_usage(str(ROOT))
        disk_free = f"{disk.free / (1024 ** 3):.1f}GB"
    except OSError:
        disk_free = "?"
    return temp, mem_free, disk_free


class Monitor:
    def __init__(self, cfg, v26, yolo):
        self.cfg = cfg
        self.v26 = v26
        self.yolo = yolo
        self.history = deque(maxlen=int(cfg["temporal"]["history_frames"]))
        self.consecutive_incomplete = 0
        self.previous_gray = None
        self.motion_confirm = 0
        self.last_reading = None
        self.transition_active = False
        self.transition_start = None
        self.old_reading = None
        self.candidate = None
        self.candidate_count = 0
        self.frames = 0
        self.elapsed_total = 0.0

    def process(self, frame_bgr):
        cfg = self.cfg
        v26 = self.v26
        started = time.time()
        self.frames += 1

        x, y, rw, rh = roi_from_config(frame_bgr, cfg["roi_normalized"])
        process_frame = frame_bgr[y:y + rh, x:x + rw]
        display = frame_bgr.copy()
        cv2.rectangle(display, (x, y), (x + rw, y + rh), (255, 190, 0), 1)

        detections, fallback = v26.detect_digits(self.yolo, process_frame)
        detections.sort(key=v26.center_x)
        count = len(detections)
        sharpness, contrast, quality_ok = v26.estimate_digit_image_quality(
            process_frame, detections
        )

        for det in detections:
            x1 = det["x1"] + x
            y1 = det["y1"] + y
            x2 = det["x2"] + x
            y2 = det["y2"] + y
            same = det["yolo_digit"] == det["cnn_digit"]
            cv2.rectangle(display, (x1, y1), (x2, y2),
                          (40, 200, 40) if same else (0, 165, 255), 2)
            label = f"Y:{det['yolo_digit']} C:{det['cnn_digit']}"
            cv2.putText(display, label, (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (40, 200, 40) if same else (0, 165, 255), 1, cv2.LINE_AA)

        expected = int(cfg["detection"]["expected_digits"])
        # Hanya frame dengan jumlah digit tepat dan kualitas layak yang boleh voting.
        strict_ok = quality_ok and count == expected
        if strict_ok:
            self.history.append(detections)
            self.consecutive_incomplete = 0
        else:
            self.consecutive_incomplete += 1

        good_rows = list(self.history)
        if len(good_rows) >= int(cfg["temporal"]["min_good_frames"]):
            yolo_stable, _ = v26.temporal_vote(
                good_rows, "yolo_digit", "yolo_conf"
            )
            cnn_stable, _ = v26.temporal_vote(
                good_rows, "cnn_digit", "cnn_conf"
            )
            consensus, unresolved, consensus_ok = v26.make_consensus(
                yolo_stable, cnn_stable
            )
        else:
            yolo_stable = cnn_stable = consensus = "?" * expected
            unresolved, consensus_ok = list(range(1, expected + 1)), False

        if self.consecutive_incomplete > int(
            cfg["temporal"]["max_incomplete_frames_to_hold"]
        ):
            consensus, consensus_ok = "?" * expected, False

        gray = cv2.cvtColor(process_frame, cv2.COLOR_BGR2GRAY)
        mean_diff, ratio, motion_detected, shift = motion_measure(
            self.previous_gray, gray, cfg
        )
        self.previous_gray = gray.copy()
        if strict_ok and motion_detected:
            self.motion_confirm += 1
        else:
            self.motion_confirm = max(0, self.motion_confirm - 1)

        if self.last_reading is None and consensus_ok:
            self.last_reading = consensus
            print("COUNTER AWAL TERVERIFIKASI:", consensus)

        if (
            not self.transition_active
            and self.last_reading is not None
            and strict_ok
            and self.motion_confirm >= int(cfg["motion"]["confirm_frames"])
        ):
            self.transition_active = True
            self.transition_start = time.time()
            self.old_reading = self.last_reading
            self.candidate = None
            self.candidate_count = 0
            print("KANDIDAT PERPINDAHAN - TIMER AKTIF")

        now = time.time()
        if self.transition_active:
            if consensus_ok and consensus != self.old_reading:
                if self.candidate == consensus:
                    self.candidate_count += 1
                else:
                    self.candidate, self.candidate_count = consensus, 1
            elif not consensus_ok:
                self.candidate, self.candidate_count = None, 0

            stable_needed = int(cfg["transition"]["new_reading_stable_frames"])
            if self.candidate is not None and self.candidate_count >= stable_needed:
                save_event(
                    self.old_reading, self.candidate, self.transition_start,
                    now, display, cfg,
                )
                self.last_reading = self.candidate
                self.transition_active = False
                self.transition_start = None
                self.old_reading = None
                self.candidate = None
                self.candidate_count = 0
                self.motion_confirm = 0
            elif now - self.transition_start > float(
                cfg["transition"]["timeout_seconds"]
            ):
                print("Kandidat dibatalkan: timeout tanpa angka baru stabil.")
                self.transition_active = False
                self.transition_start = None
                self.old_reading = None
                self.candidate = None
                self.candidate_count = 0
                self.motion_confirm = 0
                self.history.clear()

        elapsed = time.time() - started
        self.elapsed_total += elapsed
        status = {
            "count": count,
            "fallback": fallback,
            "sharpness": sharpness,
            "contrast": contrast,
            "quality_ok": quality_ok,
            "strict_ok": strict_ok,
            "yolo_now": "".join(str(d["yolo_digit"]) for d in detections),
            "cnn_now": "".join(str(d["cnn_digit"]) for d in detections),
            "yolo_stable": yolo_stable,
            "cnn_stable": cnn_stable,
            "consensus": consensus,
            "consensus_ok": consensus_ok,
            "motion": motion_detected,
            "motion_mean": mean_diff,
            "motion_ratio": ratio,
            "motion_shift": shift,
            "good_frames": len(good_rows),
            "timer": (now - self.transition_start) if self.transition_active else 0.0,
            "elapsed": elapsed,
        }
        return display, status


def log_status(status, monitor, verbose=True):
    if not verbose:
        return
    timer = f"{status['timer']:.2f}s" if status["timer"] else "-"
    print(
        f"#{monitor.frames:04d} deteksi={status['count']}/6 "
        f"Y={status['yolo_now'] or '-'} C={status['cnn_now'] or '-'} "
        f"konsensus={status['consensus']} "
        f"kualitas={status['sharpness']:.0f}/{status['contrast']:.0f} "
        f"layak={'Y' if status['strict_ok'] else 'T'} "
        f"motion={status['motion']}({status['motion_mean']:.1f},{status['motion_ratio']:.3f}) "
        f"confirm={monitor.motion_confirm} frame_baik={status['good_frames']} "
        f"timer={timer} inferensi={status['elapsed']:.2f}s"
    )


def run_camera(cfg, monitor, duration, verbose, stats_interval):
    from picamera2 import Picamera2

    camera_cfg = cfg["camera"]
    width = int(camera_cfg["width"])
    height = int(camera_cfg["height"])
    target_fps = float(camera_cfg["fps"])

    picam2 = Picamera2()
    preview = picam2.create_preview_configuration(
        main={"size": (width, height), "format": "RGB888"}
    )
    picam2.configure(preview)
    picam2.start()
    time.sleep(max(1, int(camera_cfg["warmup_frames"])) / max(target_fps, 1.0))
    print(f"Picamera2 aktif: {width}x{height} @ target {target_fps} fps")

    started = time.time()
    last_stats = 0.0
    try:
        while True:
            if duration and time.time() - started >= duration:
                print("Durasi uji selesai.")
                break
            array = picam2.capture_array()
            if array.ndim == 3 and array.shape[2] == 4:
                frame_bgr = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
            else:
                frame_bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            _, status = monitor.process(frame_bgr)
            log_status(status, monitor, verbose)
            if stats_interval and time.time() - last_stats >= stats_interval:
                temp, mem, disk = system_stats()
                fps = monitor.frames / max(monitor.elapsed_total, 1e-6)
                print(f"[STATS] FPS~{fps:.2f} (waktu inferensi) | CPU {temp} | RAM {mem} | SD {disk}")
                last_stats = time.time()
            delay = 1.0 / target_fps - status["elapsed"]
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("Dihentikan pengguna.")
    finally:
        picam2.stop()
        print("Kamera ditutup.")


def run_self_test(cfg, monitor, repeats, verbose, image_path=""):
    test_dir = ROOT / "test_images"
    if image_path:
        single = Path(image_path)
        images = [single] if single.is_file() else []
        if not images:
            print("Gambar tidak ditemukan:", image_path)
            return
    else:
        images = sorted(
            p for p in test_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            and not p.name.startswith("annotated_")
        )
    if not images:
        print("Tidak ada gambar uji di", test_dir)
        return
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            print("Gagal membaca:", path)
            continue
        print("\nSELF-TEST:", path.name, frame.shape[1], "x", frame.shape[0])
        for _ in range(max(1, repeats)):
            annotated, status = monitor.process(frame)
            log_status(status, monitor, verbose)
        out = test_dir / f"annotated_{path.stem}_pi.jpg"
        cv2.imwrite(str(out), annotated)
        print("Tersimpan:", out)


def main():
    parser = argparse.ArgumentParser(description="OMONS Transition Monitor untuk Raspberry Pi 4")
    parser.add_argument("--self-test", action="store_true", help="uji memakai gambar di test_images/")
    parser.add_argument("--image", type=str, default="", help="uji satu gambar, mis. captures/framing_check.jpg")
    parser.add_argument("--repeats", type=int, default=1, help="ulang frame pada self-test (uji voting)")
    parser.add_argument("--duration", type=float, default=0.0, help="durasi kamera detik, 0 = sampai Ctrl+C")
    parser.add_argument("--roi", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                        help="ROI normalisasi 0..1, menimpa config")
    parser.add_argument("--quiet", action="store_true", help="ringkas output")
    parser.add_argument("--stats-interval", type=float, default=30.0, help="interval stats detik")
    args = parser.parse_args()

    cfg = load_config()
    if args.roi:
        cfg["roi_normalized"] = list(args.roi)
    v26 = load_v26_helpers(cfg)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    ensure_log_header()
    yolo, _ = load_models(cfg, v26)
    monitor = Monitor(cfg, v26, yolo)

    print("ROI normalisasi:", cfg["roi_normalized"])
    print("Quality gate:", cfg["quality"])
    print("Motion gate:", cfg["motion"])
    print("Kontrol: Ctrl+C untuk berhenti. Tidak ada jendela GUI.")

    if args.self_test:
        run_self_test(cfg, monitor, args.repeats, not args.quiet, args.image)
    else:
        run_camera(cfg, monitor, args.duration, not args.quiet, args.stats_interval)


if __name__ == "__main__":
    main()
