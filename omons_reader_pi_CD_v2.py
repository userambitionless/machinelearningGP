#!/usr/bin/env python3
# ============================================================
# OMONS READER PI - CD V2
# File baru hasil pengembangan CD. Tidak menimpa file Tim 1 / Tim 2.
#
# Fokus V2:
# - ROI dan enam zona digit yang dikalibrasi dari snapshot kamera terbaru.
# - Kandidat YOLO di luar posisi/geometri digit ditolak sebelum CNN.
# - Maksimal satu kandidat untuk setiap zona; zona ambigu ditolak.
# - Anotasi menampilkan ROI, enam zona, kandidat diterima/ditolak,
#   confidence YOLO/CNN, hasil kedua model, dan status validasi.
# - Logika interval 10 detik, delta, counter tidak turun, dan alert 60 detik
#   dipertahankan dari program CD sebelumnya.
#
# PENTING:
# - Menggunakan hanya models/best_finetune.pt sebagai model YOLO.
# - CNN: models/cpd_cnn_robust_best.pt.
# - Tidak membaca / mengubah config_pi.json atau config_reader_CD.json.
# - Source V2.6 hanya diimpor sebagai referensi fungsi CNN/YOLO; tidak diedit.
# - Tidak ada pengiriman HTTP ke website. Hasil valid/alert masuk outbox lokal.
# ============================================================
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE_V26 = ROOT / "source" / "webcam_test_omons_v2_6_quality_gate_original.py"
CONFIG_PATH = ROOT / "config_reader_CD_v2.json"
STATE_PATH = ROOT / "state_reader_CD_v2.json"
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "reader_log_CD_v2.csv"
OUTBOX_DIR = ROOT / "outbox" / "pending_CD_v2"
DEBUG_DIR = ROOT / "captures_debug_CD_v2"
CAPTURE_DIR = ROOT / "captures_CD_v2"
IMAGE_RESULT_DIR = ROOT / "test_images" / "hasil_CD_v2"

DEFAULT_CONFIG: dict[str, Any] = {
    "yolo_model": "models/best_finetune.pt",
    "cnn_model": "models/cpd_cnn_robust_best.pt",
    # ROI sementara berdasarkan snapshot kamera 1280x720 tanggal 03-12-2026.
    # Harus diverifikasi lagi pada hasil anotasi; bukan ROI produksi final.
    "roi_normalized": [0.24, 0.35, 0.64, 0.37],
    "camera": {
        "width": 1280,
        "height": 720,
        "warmup_seconds": 2.0,
        "warmup_frames": 5,
        "rgb_swap": False,
        "lock_focus": True,
        "lens_position": 3.0,
    },
    "detection": {
        "confidence": 0.10,
        "iou": 0.50,
        "imgsz": 640,
        "max_det": 40,
        "agnostic_nms": False,
        "clahe_fallback": True,
        "expected_digits": 6,
    },
    "slots": {
        # Fraksi pusat slot terhadap lebar ROI, dari kiri ke kanan.
        "centers": [0.110, 0.255, 0.425, 0.590, 0.745, 0.905],
        "half_width": 0.065,
        "min_y_center": 0.08,
        "max_y_center": 0.92,
        "min_box_width_ratio": 0.015,
        "max_box_width_ratio": 0.22,
        "min_box_height_ratio": 0.15,
        "max_box_height_ratio": 0.95,
        "min_aspect_ratio": 0.08,
        "max_aspect_ratio": 1.10,
        # Jika dua kandidat dalam satu zona sama-sama kuat, zona dianggap ambigu.
        "ambiguous_confidence_ratio": 0.75,
        "ambiguous_score_margin": 0.12,
    },
    "quality": {
        "min_sharpness": 35.0,
        "min_contrast_std": 25.0,
    },
    "reader": {
        "device_code": "OMONS-01",
        "interval_seconds": 10.0,
        "invalid_alert_seconds": 60.0,
        "max_delta": 1,
        "allow_decrease": False,
        # Belum dinaikkan sembarangan; confidence per digit ditampilkan
        # dahulu dan ambang ditentukan dari hasil uji nyata.
        "min_confidence": 0.0,
        "max_outbox_files": 1000,
        "keep_rejected": 0,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.is_file():
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            cfg = deep_merge(cfg, json.load(handle))
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    roi = cfg.get("roi_normalized", [])
    if len(roi) != 4:
        raise ValueError("roi_normalized harus berisi [x, y, width, height].")
    x, y, w, h = [float(v) for v in roi]
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("ROI harus berada di dalam gambar dengan nilai normalisasi 0..1.")
    expected = int(cfg["detection"]["expected_digits"])
    centers = cfg["slots"]["centers"]
    if len(centers) != expected:
        raise ValueError(f"Jumlah slot centers harus {expected}.")
    if sorted(float(v) for v in centers) != [float(v) for v in centers]:
        raise ValueError("Slot centers harus berurutan dari kiri ke kanan.")
    if any(not 0 <= float(v) <= 1 for v in centers):
        raise ValueError("Slot centers harus berada pada rentang 0..1.")
    tol = float(cfg["slots"]["half_width"])
    if tol <= 0 or tol >= 0.25:
        raise ValueError("slots.half_width harus lebih besar dari 0 dan lebih kecil dari 0.25.")


def roi_from_config(frame, roi_normalized):
    x, y, w, h = [float(v) for v in roi_normalized]
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, min(int(round(x * frame_w)), frame_w - 1))
    y1 = max(0, min(int(round(y * frame_h)), frame_h - 1))
    x2 = max(x1 + 1, min(int(round((x + w) * frame_w)), frame_w))
    y2 = max(y1 + 1, min(int(round((y + h) * frame_h)), frame_h))
    return x1, y1, x2 - x1, y2 - y1


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass
class ReadResult:
    count: int = 0
    expected: int = 6
    yolo: str = "??????"
    cnn: str = "??????"
    quality_ok: bool = False
    sharpness: float = 0.0
    contrast: float = 0.0
    confidence: float = 0.0
    fallback: bool = False
    elapsed: float = 0.0
    error: str = ""
    annotated: Any = None
    raw_count: int = 0
    rejected_count: int = 0
    slot_status: list[str] = field(default_factory=list)
    detections: list[dict] = field(default_factory=list)

    @property
    def models_agree(self) -> bool:
        return (
            not self.error
            and self.count == self.expected
            and len(self.yolo) == self.expected
            and self.yolo.isdigit()
            and self.yolo == self.cnn
        )


@dataclass
class Decision:
    action: str
    reason: str
    reading: str = ""
    previous: str = ""
    delta: int = 0
    invalid_elapsed: float = 0.0


class Decider:
    def __init__(self, reader_cfg, expected_digits=6, last_reading=None,
                 tolerance_seconds=1.0):
        self.expected = int(expected_digits)
        self.max_delta = int(reader_cfg["max_delta"])
        self.allow_decrease = bool(reader_cfg["allow_decrease"])
        self.min_conf = float(reader_cfg["min_confidence"])
        self.alert_after = float(reader_cfg["invalid_alert_seconds"])
        self.tolerance = float(tolerance_seconds)
        self.last_reading = last_reading
        self.invalid_since = None
        self.alert_sent = False

    def _validate(self, r: ReadResult):
        if r.error:
            return False, f"error_inferensi:{r.error}"
        if r.count != self.expected:
            return False, f"slot_valid_{r.count}_dari_{self.expected}"
        if not r.quality_ok:
            return False, "kualitas_gambar_rendah"
        if not r.models_agree:
            return False, "model_tidak_sepakat_atau_bacaan_tidak_lengkap"
        if r.confidence < self.min_conf:
            return False, "confidence_rendah"
        if self.last_reading is not None:
            delta = int(r.yolo) - int(self.last_reading)
            if delta < 0 and not self.allow_decrease:
                return False, f"angka_turun_{delta}"
            if delta > self.max_delta:
                return False, f"lonjakan_delta_{delta}"
        return True, "ok"

    def evaluate(self, now, r: ReadResult) -> Decision:
        ok, reason = self._validate(r)
        if ok:
            self.invalid_since = None
            self.alert_sent = False
            if self.last_reading is None:
                self.last_reading = r.yolo
                return Decision("KIRIM", "bacaan_awal", r.yolo, "", 0)
            if r.yolo == self.last_reading:
                return Decision("DUPLIKAT", "sama_dengan_kiriman_terakhir",
                                r.yolo, self.last_reading, 0)
            delta = int(r.yolo) - int(self.last_reading)
            previous = self.last_reading
            self.last_reading = r.yolo
            return Decision("KIRIM", "angka_berubah", r.yolo, previous, delta)

        if self.invalid_since is None:
            self.invalid_since = now
        elapsed = now - self.invalid_since
        if elapsed >= self.alert_after - self.tolerance and not self.alert_sent:
            self.alert_sent = True
            return Decision("ALERT", reason, "", self.last_reading or "", 0, elapsed)
        return Decision("TOLAK", reason, "", self.last_reading or "", 0, elapsed)


class DigitReader:
    def __init__(self, cfg):
        import cv2
        import torch
        from ultralytics import YOLO

        self.cfg = cfg
        cv2.setNumThreads(1)
        torch.set_num_threads(4)

        if not SOURCE_V26.is_file():
            raise FileNotFoundError(f"File referensi V2.6 tidak ditemukan: {SOURCE_V26}")
        spec = importlib.util.spec_from_file_location("omons_v26_cd_v2", str(SOURCE_V26))
        if spec is None or spec.loader is None:
            raise ImportError(f"Tidak dapat memuat modul referensi: {SOURCE_V26}")
        v26 = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = v26
        spec.loader.exec_module(v26)

        det = cfg["detection"]
        qua = cfg["quality"]
        v26.DEVICE = "cpu"
        v26.EXPECTED_DIGITS = int(det["expected_digits"])
        v26.YOLO_CONFIDENCE = float(det["confidence"])
        v26.YOLO_IOU = float(det["iou"])
        v26.YOLO_IMAGE_SIZE = int(det["imgsz"])
        v26.YOLO_MAX_DET = int(det["max_det"])
        v26.YOLO_AGNOSTIC_NMS = bool(det["agnostic_nms"])
        v26.USE_CLAHE_FALLBACK = bool(det["clahe_fallback"])
        v26.MIN_SHARPNESS = float(qua["min_sharpness"])
        v26.MIN_CONTRAST_STD = float(qua["min_contrast_std"])
        self.v26 = v26
        self.expected = int(det["expected_digits"])

        yolo_path = ROOT / cfg["yolo_model"]
        cnn_path = ROOT / cfg["cnn_model"]
        for path in (yolo_path, cnn_path):
            if not path.is_file():
                raise FileNotFoundError(f"Model tidak ditemukan: {path}")

        print("YOLO (satu-satunya model aktif):", yolo_path)
        print("CNN:", cnn_path)
        self.yolo = YOLO(str(yolo_path))
        cnn_model, checkpoint = v26.load_cnn_model(str(cnn_path))
        v26.cnn_model_global = cnn_model
        print("CNN berhasil dimuat.")
        if isinstance(checkpoint, dict) and "best_epoch" in checkpoint:
            print("CNN best epoch:", checkpoint["best_epoch"])
        print("Model berhasil dimuat.")

    def _candidate_geometry(self, item, roi_w, roi_h):
        scfg = self.cfg["slots"]
        bw = max(1, int(item["x2"]) - int(item["x1"]))
        bh = max(1, int(item["y2"]) - int(item["y1"]))
        cx = (float(item["x1"]) + float(item["x2"])) / 2.0 / roi_w
        cy = (float(item["y1"]) + float(item["y2"])) / 2.0 / roi_h
        wr = bw / roi_w
        hr = bh / roi_h
        ar = bw / bh
        centers = [float(v) for v in scfg["centers"]]
        nearest = min(range(len(centers)), key=lambda i: abs(cx - centers[i]))
        distance = abs(cx - centers[nearest])
        item["center_rx"] = cx
        item["center_ry"] = cy
        item["slot"] = nearest
        item["slot_distance"] = distance

        if distance > float(scfg["half_width"]):
            return False, "di_luar_zona_digit"
        if not float(scfg["min_y_center"]) <= cy <= float(scfg["max_y_center"]):
            return False, "posisi_vertikal"
        if not float(scfg["min_box_width_ratio"]) <= wr <= float(scfg["max_box_width_ratio"]):
            return False, "lebar_box_tidak_wajar"
        if not float(scfg["min_box_height_ratio"]) <= hr <= float(scfg["max_box_height_ratio"]):
            return False, "tinggi_box_tidak_wajar"
        if not float(scfg["min_aspect_ratio"]) <= ar <= float(scfg["max_aspect_ratio"]):
            return False, "rasio_box_tidak_wajar"
        return True, "kandidat_zona"

    def _select_slots(self, candidates, roi_w, roi_h):
        scfg = self.cfg["slots"]
        groups = [[] for _ in range(self.expected)]
        rejected = []
        for item in candidates:
            valid, reason = self._candidate_geometry(item, roi_w, roi_h)
            item["selected"] = False
            item["reject_reason"] = ""
            if not valid:
                item["reject_reason"] = reason
                rejected.append(item)
                continue
            slot = int(item["slot"])
            tolerance = max(float(scfg["half_width"]), 1e-6)
            distance_score = max(0.0, 1.0 - float(item["slot_distance"]) / tolerance)
            item["selection_score"] = float(item["yolo_conf"]) + 0.20 * distance_score
            groups[slot].append(item)

        selected = [None] * self.expected
        statuses = []
        for slot, group in enumerate(groups):
            if not group:
                statuses.append("KOSONG")
                continue
            group.sort(key=lambda d: d["selection_score"], reverse=True)
            best = group[0]
            if len(group) > 1:
                second = group[1]
                score_gap = float(best["selection_score"]) - float(second["selection_score"])
                conf_ratio = float(second["yolo_conf"]) / max(float(best["yolo_conf"]), 1e-6)
                ambiguous = (
                    score_gap < float(scfg["ambiguous_score_margin"])
                    and conf_ratio >= float(scfg["ambiguous_confidence_ratio"])
                )
                if ambiguous:
                    statuses.append("AMBIGU")
                    for item in group:
                        item["reject_reason"] = "dua_kandidat_sama_kuat_di_zona"
                        rejected.append(item)
                    continue
            best["selected"] = True
            selected[slot] = best
            statuses.append("KANDIDAT")
            for extra in group[1:]:
                extra["reject_reason"] = "kandidat_tambahan_di_zona"
                rejected.append(extra)
        return selected, rejected, statuses

    def read(self, frame_bgr):
        import cv2

        started = time.time()
        result = ReadResult(expected=self.expected)
        try:
            x, y, roi_w, roi_h = roi_from_config(frame_bgr, self.cfg["roi_normalized"])
            crop = frame_bgr[y:y + roi_h, x:x + roi_w]
            det_cfg = self.cfg["detection"]

            original = self.v26.detect_yolo_boxes(self.yolo, crop, enhanced=False)
            selected, rejected, statuses = self._select_slots(original, roi_w, roi_h)
            fallback_used = False

            # Fallback berdasarkan kelengkapan enam zona, bukan hanya jumlah raw boxes.
            if bool(det_cfg["clahe_fallback"]) and any(v is None for v in selected):
                enhanced = self.v26.detect_yolo_boxes(self.yolo, crop, enhanced=True)
                combined = self.v26.merge_duplicate_boxes(original + enhanced)
                selected, rejected, statuses = self._select_slots(combined, roi_w, roi_h)
                original = combined
                fallback_used = True

            result.raw_count = len(original)
            result.fallback = fallback_used
            result.slot_status = statuses
            result.rejected_count = len(rejected)

            yolo_chars = ["?"] * self.expected
            cnn_chars = ["?"] * self.expected
            accepted_detections = []
            for index, item in enumerate(selected):
                if item is None:
                    continue
                digit_crop = self.v26.crop_with_padding(
                    crop, item["x1"], item["y1"], item["x2"], item["y2"],
                    padding_ratio=0.18,
                )
                cnn_digit, cnn_conf = self.v26.classify_crop(
                    self.v26.cnn_model_global, digit_crop
                )
                if cnn_digit is None:
                    item["reject_reason"] = "cnn_gagal_mengklasifikasi"
                    item["selected"] = False
                    rejected.append(item)
                    result.rejected_count += 1
                    statuses[index] = "CNN_GAGAL"
                    continue
                item["cnn_digit"] = int(cnn_digit)
                item["cnn_conf"] = float(cnn_conf)
                item["selected"] = True
                accepted_detections.append(item)
                yolo_chars[index] = str(int(item["yolo_digit"]))
                cnn_chars[index] = str(int(cnn_digit))
                statuses[index] = "TERISI"

            result.count = len(accepted_detections)
            result.yolo = "".join(yolo_chars)
            result.cnn = "".join(cnn_chars)
            result.detections = accepted_detections

            if result.count == self.expected:
                sharp, contrast, quality_ok = self.v26.estimate_digit_image_quality(
                    crop, accepted_detections
                )
            else:
                sharp, contrast, quality_ok = 0.0, 0.0, False
            result.sharpness = float(sharp)
            result.contrast = float(contrast)
            result.quality_ok = bool(quality_ok)
            if accepted_detections:
                result.confidence = min(
                    min(float(d["yolo_conf"]), float(d["cnn_conf"]))
                    for d in accepted_detections
                )

            annotated = frame_bgr.copy()
            x2_roi, y2_roi = x + roi_w, y + roi_h
            cv2.rectangle(annotated, (x, y), (x2_roi, y2_roi), (255, 210, 0), 2)

            scfg = self.cfg["slots"]
            for slot_idx, center in enumerate(scfg["centers"]):
                half = float(scfg["half_width"])
                sx1 = x + int(round((float(center) - half) * roi_w))
                sx2 = x + int(round((float(center) + half) * roi_w))
                sx1 = max(x, sx1)
                sx2 = min(x2_roi, sx2)
                cv2.rectangle(annotated, (sx1, y), (sx2, y2_roi), (255, 150, 0), 1)
                cv2.putText(annotated, f"Z{slot_idx + 1}:{statuses[slot_idx]}",
                            (sx1 + 2, max(16, y + 16)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.36, (255, 220, 80), 1, cv2.LINE_AA)

            # Draw rejected raw candidates in red, including candidates outside all slots.
            for item in rejected:
                bx1, by1 = int(item["x1"] + x), int(item["y1"] + y)
                bx2, by2 = int(item["x2"] + x), int(item["y2"] + y)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                label = f"TOLAK Y:{item['yolo_digit']} {float(item['yolo_conf']):.2f} {item.get('reject_reason', 'ditolak')}"
                cv2.putText(annotated, label[:58], (bx1, max(14, by1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 255), 1, cv2.LINE_AA)

            # Draw accepted candidate boxes and both model predictions.
            for item in accepted_detections:
                bx1, by1 = int(item["x1"] + x), int(item["y1"] + y)
                bx2, by2 = int(item["x2"] + x), int(item["y2"] + y)
                agree = int(item["yolo_digit"]) == int(item["cnn_digit"])
                color = (40, 210, 40) if agree else (0, 165, 255)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, 2)
                label = (f"Z{int(item['slot']) + 1} Y:{item['yolo_digit']}({float(item['yolo_conf']):.2f}) "
                         f"C:{item['cnn_digit']}({float(item['cnn_conf']):.2f})")
                cv2.putText(annotated, label, (bx1, max(14, by1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

            status = "AGREEMENT" if result.models_agree else "INVALID / BELUM SEPAKAT"
            status_color = (40, 210, 40) if result.models_agree else (0, 80, 255)
            headline = f"YOLO {result.yolo} | CNN {result.cnn} | {status}"
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 42), (18, 18, 18), -1)
            cv2.putText(annotated, headline, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, status_color, 2, cv2.LINE_AA)
            footer = (f"ROI {roi_w}x{roi_h} | raw={result.raw_count} valid={result.count}/6 "
                      f"rejected={result.rejected_count} | sharp={result.sharpness:.0f} "
                      f"contrast={result.contrast:.0f} | CLAHE={fallback_used}")
            cv2.putText(annotated, footer, (12, annotated.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
            result.annotated = annotated
        except Exception as exc:
            result.error = f"{type(exc).__name__}:{exc}"
        result.elapsed = time.time() - started
        return result


class PiCamera:
    def __init__(self, cam_cfg):
        from picamera2 import Picamera2

        self.cam_cfg = cam_cfg
        width, height = int(cam_cfg["width"]), int(cam_cfg["height"])
        self.picam2 = Picamera2()
        conf = self.picam2.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self.picam2.configure(conf)
        self.picam2.start()
        time.sleep(float(cam_cfg.get("warmup_seconds", 2.0)))
        for _ in range(max(0, int(cam_cfg.get("warmup_frames", 5)))):
            self.picam2.capture_array()
        self._setup_focus()
        print(f"Picamera2 aktif: {width}x{height}")

    def _setup_focus(self):
        try:
            from libcamera import controls
            lens = self.cam_cfg.get("lens_position")
            if lens is not None:
                self.picam2.set_controls({
                    "AfMode": controls.AfModeEnum.Manual,
                    "LensPosition": float(lens),
                })
                print("Fokus manual dikunci, LensPosition =", lens)
            elif self.cam_cfg.get("lock_focus", True):
                self.picam2.set_controls({"AfMode": controls.AfModeEnum.Auto})
                ok = self.picam2.autofocus_cycle()
                lens_now = self.picam2.capture_metadata().get("LensPosition")
                if lens_now is not None:
                    self.picam2.set_controls({
                        "AfMode": controls.AfModeEnum.Manual,
                        "LensPosition": float(lens_now),
                    })
                print(f"Autofocus sekali ({'berhasil' if ok else 'tidak pasti'}), lalu dikunci di {lens_now}")
        except Exception as exc:
            print("Peringatan pengaturan fokus:", type(exc).__name__, exc)

    def capture(self, raw=False):
        import cv2
        import numpy as np
        array = self.picam2.capture_array()
        if array.ndim == 3 and array.shape[2] == 4:
            array = array[:, :, :3]
        if not raw and self.cam_cfg.get("rgb_swap", False):
            array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(array)

    def close(self):
        try:
            self.picam2.stop()
        except Exception:
            pass
        print("Kamera ditutup.")


def load_state():
    if STATE_PATH.is_file():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            value = str(data.get("last_reading", ""))
            if value.isdigit() and len(value) == 6:
                return value
        except (OSError, ValueError):
            pass
    return None


def save_state(reading):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"last_reading": reading, "updated": now_iso()}, indent=2),
                   encoding="utf-8")
    tmp.replace(STATE_PATH)


def ensure_log_header():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([
                "waktu", "keputusan", "alasan", "yolo", "cnn", "jumlah_slot_valid",
                "raw_candidates", "rejected", "slot_status", "ketajaman", "kontras",
                "confidence", "inferensi_detik", "gagal_berturut_detik",
            ])


def append_log(decision, r):
    with LOG_FILE.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow([
            now_iso(), decision.action, decision.reason, r.yolo, r.cnn, r.count,
            r.raw_count, r.rejected_count, "|".join(r.slot_status),
            f"{r.sharpness:.1f}", f"{r.contrast:.1f}", f"{r.confidence:.3f}",
            f"{r.elapsed:.2f}", f"{decision.invalid_elapsed:.1f}",
        ])


def enqueue(decision, r, cfg, status):
    import cv2
    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    event_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_name = f"{event_id}.jpg"
    image_path = OUTBOX_DIR / image_name
    if r.annotated is None:
        raise RuntimeError("Tidak ada gambar anotasi untuk event outbox.")
    if not cv2.imwrite(str(image_path), r.annotated, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError("Gagal menyimpan gambar anotasi ke outbox.")
    payload = {
        "event_id": event_id,
        "device_code": cfg["reader"]["device_code"],
        "status": status,
        "reading": decision.reading or None,
        "previous_reading": decision.previous or None,
        "delta": decision.delta,
        "yolo": r.yolo,
        "cnn": r.cnn,
        "confidence": round(r.confidence, 4),
        "reason": decision.reason,
        "invalid_seconds": round(decision.invalid_elapsed, 1),
        "captured_at": now_iso(),
        "timestamp_source": "system_clock",
        "image_file": image_name,
        "valid_digit_slots": r.count,
        "raw_candidate_count": r.raw_count,
        "rejected_candidate_count": r.rejected_count,
    }
    json_path = OUTBOX_DIR / f"{event_id}.json"
    temp_path = json_path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(json_path)

    limit = int(cfg["reader"]["max_outbox_files"])
    items = sorted(OUTBOX_DIR.glob("*.json"))
    while limit > 0 and len(items) > limit:
        old = items.pop(0)
        print("PERINGATAN: antrean penuh, menghapus event tertua:", old.name)
        old.unlink(missing_ok=True)
        old.with_suffix(".jpg").unlink(missing_ok=True)
    return event_id


def keep_rejected_image(r, frame, keep, counter):
    if keep <= 0:
        return
    import cv2
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    image = r.annotated if r.annotated is not None else frame
    out = DEBUG_DIR / f"ditolak_{counter % keep:02d}.jpg"
    cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 90])


def truth_label(truth, r):
    if not truth:
        return "-"
    if not r.models_agree:
        return "TIDAK_SEPAKAT_ATAU_INVALID"
    return "BENAR" if r.yolo == truth else "SALAH_SEPAKAT"


def run_snapshot(cfg):
    import cv2
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    camera = PiCamera(cfg["camera"])
    try:
        raw = camera.capture(raw=True)
    finally:
        camera.close()
    swapped = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    a = CAPTURE_DIR / "snapshot_CD_v2_apa_adanya.jpg"
    b = CAPTURE_DIR / "snapshot_CD_v2_merah_biru_ditukar.jpg"
    cv2.imwrite(str(a), raw)
    cv2.imwrite(str(b), swapped)
    print("Tersimpan:", a)
    print("Tersimpan:", b)
    print("Mode snapshot selesai; tidak menjalankan YOLO/CNN dan tidak menulis state/outbox.")


def run_images(cfg, reader, args):
    import cv2
    IMAGE_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    for path_text in args.image:
        path = Path(path_text)
        frame = cv2.imread(str(path)) if path.is_file() else None
        if frame is None:
            print("Gagal membaca gambar:", path)
            continue
        result = reader.read(frame)
        print(f"\nGAMBAR: {path.name} ({frame.shape[1]}x{frame.shape[0]})")
        print(f"  kandidat YOLO mentah : {result.raw_count}")
        print(f"  slot valid           : {result.count}/{result.expected}")
        print(f"  kandidat ditolak     : {result.rejected_count}")
        print(f"  status enam slot     : {' | '.join(result.slot_status)}")
        print(f"  YOLO                 : {result.yolo}")
        print(f"  CNN                  : {result.cnn}")
        print(f"  sepakat              : {'YA' if result.models_agree else 'TIDAK'}")
        print(f"  kualitas             : sharpness={result.sharpness:.1f}, contrast={result.contrast:.1f}, layak={'YA' if result.quality_ok else 'TIDAK'}")
        print(f"  confidence minimum   : {result.confidence:.3f}")
        print(f"  CLAHE fallback       : {'YA' if result.fallback else 'TIDAK'}")
        print(f"  inferensi            : {result.elapsed:.2f} detik")
        if result.error:
            print("  ERROR                :", result.error)
        if args.truth:
            print(f"  pembanding truth     : {truth_label(args.truth, result)} (asli={args.truth})")
        if result.annotated is not None:
            out = IMAGE_RESULT_DIR / f"{path.stem}_CD_v2.jpg"
            cv2.imwrite(str(out), result.annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])
            print("  anotasi              :", out)
    print("\nMode --image tidak mengubah state, CSV, maupun outbox.")


def run_loop(cfg, reader, args):
    reader_cfg = cfg["reader"]
    interval = float(reader_cfg["interval_seconds"])
    last = load_state()
    if args.baseline:
        last = args.baseline
        save_state(last)
    decider = Decider(reader_cfg, cfg["detection"]["expected_digits"], last)
    print("Interval:", interval, "detik | alert setelah", reader_cfg["invalid_alert_seconds"],
          "detik gagal | max_delta", reader_cfg["max_delta"])
    print("Bacaan terakhir tersimpan:", last or "(belum ada)")
    print("Ctrl+C untuk berhenti. Tidak ada pengiriman langsung ke website.")

    ensure_log_header()
    camera = PiCamera(cfg["camera"])
    tally = {"total": 0, "KIRIM": 0, "DUPLIKAT": 0, "TOLAK": 0, "ALERT": 0}
    rejected_counter = 0
    started = time.monotonic()
    next_tick = started

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        while True:
            if args.duration and time.monotonic() - started >= args.duration:
                print("Durasi uji selesai.")
                break
            wait = next_tick - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            frame = camera.capture()
            result = reader.read(frame)
            decision = decider.evaluate(time.monotonic(), result)
            tally["total"] += 1
            tally[decision.action] += 1
            stamp = datetime.now().strftime("%H:%M:%S")

            if decision.action == "KIRIM":
                event = enqueue(decision, result, cfg, "valid")
                save_state(decision.reading)
                print(f"[{stamp}] KIRIM {decision.reading} ({decision.reason}, delta {decision.delta}) -> {event}")
            elif decision.action == "ALERT":
                if result.annotated is None:
                    result.annotated = frame
                event = enqueue(decision, result, cfg, "alert")
                print(f"[{stamp}] ALERT gagal {decision.invalid_elapsed:.0f}s ({decision.reason}) -> {event}")
            elif decision.action == "DUPLIKAT":
                print(f"[{stamp}] DUPLIKAT {decision.reading} dibuang")
            else:
                rejected_counter += 1
                keep_rejected_image(result, frame, int(reader_cfg["keep_rejected"]), rejected_counter)
                print(f"[{stamp}] TOLAK {decision.reason} | Y={result.yolo} C={result.cnn} "
                      f"slot={result.count}/6 | gagal {decision.invalid_elapsed:.0f}s")

            append_log(decision, result)
            next_tick += interval
            if time.monotonic() > next_tick:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        print("\nDihentikan pengguna.")
    finally:
        camera.close()
        print("RINGKASAN:", tally)


def run_test_3_photos(cfg, reader):
    """Ambil dan analisis tiga foto secara independen tanpa menyentuh data produksi."""
    import cv2

    photo_count = 3
    interval_seconds = 5.0
    output_root = ROOT / "test_images" / "pengujian_3_foto_CD_v2"
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    original_dir = run_dir / "foto_asli"
    annotated_dir = run_dir / "hasil_anotasi"
    original_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 68)
    print("OMONS - PENGUJIAN 3 FOTO")
    print(f"Jumlah foto       : {photo_count}")
    print(f"Interval target   : {interval_seconds:.1f} detik antarawal foto")
    print(f"Folder hasil      : {run_dir}")
    print("Baseline/max_delta: TIDAK DITERAPKAN")
    print("State/CSV/outbox  : TIDAK DIUBAH")
    print("HTTP website      : TIDAK ADA")
    print("=" * 68)

    camera = PiCamera(cfg["camera"])
    records = []
    next_capture_deadline = None
    try:
        for index in range(1, photo_count + 1):
            if next_capture_deadline is not None:
                remaining = next_capture_deadline - time.monotonic()
                if remaining > 0:
                    print(f"\nMenunggu {remaining:.2f} detik menuju foto {index}...")
                    time.sleep(remaining)

            capture_started = time.monotonic()
            captured_at = now_iso()
            filename = f"foto_{index:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            original_path = original_dir / filename
            annotated_path = annotated_dir / f"anotasi_{filename}"

            print(f"\n[{index}/{photo_count}] Mengambil foto...")
            frame = camera.capture()
            if not cv2.imwrite(str(original_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise RuntimeError(f"Gagal menyimpan foto asli: {original_path}")
            print("Foto asli tersimpan:", original_path)

            print(f"[{index}/{photo_count}] Menganalisis dengan YOLO + CNN...")
            result = reader.read(frame)

            saved_annotation = None
            if result.annotated is not None:
                if not cv2.imwrite(
                    str(annotated_path), result.annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, 94]
                ):
                    raise RuntimeError(f"Gagal menyimpan anotasi: {annotated_path}")
                saved_annotation = annotated_path
                print("Anotasi tersimpan:", annotated_path)

            record = {
                "photo_number": index,
                "captured_at": captured_at,
                "original_image": str(original_path.relative_to(ROOT)),
                "annotated_image": (
                    str(saved_annotation.relative_to(ROOT))
                    if saved_annotation else None
                ),
                "yolo": result.yolo,
                "cnn": result.cnn,
                "models_agree": result.models_agree,
                "valid_slots": result.count,
                "expected_slots": result.expected,
                "slot_status": result.slot_status,
                "raw_candidates": result.raw_count,
                "rejected_candidates": result.rejected_count,
                "quality_ok": result.quality_ok,
                "sharpness": round(result.sharpness, 2),
                "contrast": round(result.contrast, 2),
                "minimum_confidence": round(result.confidence, 4),
                "clahe_fallback_used": result.fallback,
                "inference_seconds": round(result.elapsed, 3),
                "error": result.error or None,
            }
            records.append(record)

            print("Hasil YOLO        :", result.yolo)
            print("Hasil CNN         :", result.cnn)
            print("Model sepakat     :", "YA" if result.models_agree else "TIDAK")
            print(f"Slot valid        : {result.count}/{result.expected}")
            print("Kualitas gambar   :", "LAYAK" if result.quality_ok else "TIDAK LAYAK")
            print(f"Confidence minimum: {result.confidence:.3f}")
            print(f"Waktu inferensi   : {result.elapsed:.2f} detik")
            if result.error:
                print("ERROR             :", result.error)

            # Target interval dihitung antarawal pengambilan foto.
            # Bila inferensi melebihi 5 detik, foto berikutnya diambil
            # segera setelah inferensi selesai; proses tetap serial.
            next_capture_deadline = capture_started + interval_seconds

        report = {
            "test_name": "pengujian_3_foto_CD_v2",
            "run_id": run_id,
            "photo_count": photo_count,
            "target_capture_interval_seconds": interval_seconds,
            "interval_definition": "antarawal pengambilan foto",
            "processing_mode": "setiap foto dianalisis secara independen",
            "baseline_comparison": False,
            "max_delta_validation": False,
            "state_csv_outbox_modified": False,
            "http_upload": False,
            "completed_at": now_iso(),
            "results": records,
        }
        report_path = run_dir / "hasil_analisis.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 68)
        print("RINGKASAN PENGUJIAN")
        for item in records:
            print(
                f"Foto {item['photo_number']}: YOLO={item['yolo']} | "
                f"CNN={item['cnn']} | "
                f"sepakat={'YA' if item['models_agree'] else 'TIDAK'} | "
                f"slot={item['valid_slots']}/{item['expected_slots']}"
            )
        print("Laporan JSON:", report_path)
        print("Seluruh hasil:", run_dir)
        print("State, CSV produksi, dan outbox tidak disentuh.")
        print("=" * 68)
    finally:
        camera.close()


def main():
    parser = argparse.ArgumentParser(
        description="OMONS Reader Pi CD V2: deteksi enam posisi digit dengan anotasi"
    )
    parser.add_argument("--image", nargs="+", metavar="FILE", help="uji gambar statis; tanpa kamera/state/outbox")
    parser.add_argument("--snapshot", action="store_true", help="ambil snapshot dua versi warna saja")
    parser.add_argument("--truth", type=str, default="", help="angka sebenarnya, enam digit, contoh 784193")
    parser.add_argument("--baseline", type=str, default="", help="paksa baseline enam digit dan simpan ke state CD V2")
    parser.add_argument("--duration", type=float, default=0.0, help="durasi loop kamera dalam detik; 0 sampai Ctrl+C")
    parser.add_argument("--roi", nargs=4, type=float, metavar=("X", "Y", "W", "H"), help="ROI normalisasi, hanya untuk pengujian ini")
    args = parser.parse_args()

    for name in ("truth", "baseline"):
        value = getattr(args, name)
        if value and not (value.isdigit() and len(value) == 6):
            parser.error(f"--{name} harus tepat 6 digit")
    if args.duration < 0:
        parser.error("--duration tidak boleh negatif")

    cfg = load_config()
    if args.roi:
        cfg["roi_normalized"] = list(args.roi)
        validate_config(cfg)

    if args.snapshot:
        run_snapshot(cfg)
        return

    reader = DigitReader(cfg)
    if args.image:
        run_images(cfg, reader, args)
    else:
        run_test_3_photos(cfg, reader)


if __name__ == "__main__":
    main()
