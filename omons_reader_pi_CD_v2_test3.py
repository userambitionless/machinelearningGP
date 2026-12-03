#!/usr/bin/env python3
"""
OMONS Reader Pi CD V2 - Pengujian 3 Foto

- Mengambil 3 foto secara berurutan.
- Jarak target antarawal pengambilan foto: 5 detik.
- Setiap foto dianalisis sendiri menggunakan pipeline YOLO + CNN V2.
- Tidak menjalankan Decider dan tidak menerapkan max_delta/baseline.
- Tidak menulis state, CSV produksi, outbox, atau mengirim HTTP.
- Semua hasil disimpan dalam folder run tersendiri agar riwayat uji tidak tertimpa.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import cv2

import omons_reader_pi_CD_v2 as base


PHOTO_COUNT = 3
CAPTURE_INTERVAL_SECONDS = 5.0
OUTPUT_ROOT = base.ROOT / "test_images" / "pengujian_3_foto_CD_v2"


def timestamp_for_filename() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def save_image(path: Path, image, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or not cv2.imwrite(
        str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]
    ):
        raise RuntimeError(f"Gagal menyimpan {description}: {path}")


def result_to_dict(index: int, captured_at: str, original_path: Path,
                   annotated_path: Path | None, result) -> dict:
    return {
        "photo_number": index,
        "captured_at": captured_at,
        "original_image": str(original_path.relative_to(base.ROOT)),
        "annotated_image": (
            str(annotated_path.relative_to(base.ROOT))
            if annotated_path is not None else None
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


def main() -> int:
    cfg = base.load_config()

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / run_id
    original_dir = run_dir / "foto_asli"
    annotated_dir = run_dir / "hasil_anotasi"
    original_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 68)
    print("OMONS - PENGUJIAN 3 FOTO")
    print(f"Jumlah foto       : {PHOTO_COUNT}")
    print(f"Interval target   : {CAPTURE_INTERVAL_SECONDS:.1f} detik antarawal foto")
    print(f"Folder hasil      : {run_dir}")
    print("Validasi baseline : NONAKTIF")
    print("max_delta         : TIDAK DITERAPKAN")
    print("State/CSV/outbox  : TIDAK DIUBAH")
    print("HTTP website      : TIDAK ADA")
    print("=" * 68)

    print("\nMemuat model YOLO dan CNN V2...")
    reader = base.DigitReader(cfg)
    camera = None
    records = []

    try:
        camera = base.PiCamera(cfg["camera"])

        next_capture_deadline = None
        for index in range(1, PHOTO_COUNT + 1):
            if next_capture_deadline is not None:
                remaining = next_capture_deadline - time.monotonic()
                if remaining > 0:
                    print(f"\nMenunggu {remaining:.2f} detik menuju foto {index}...")
                    time.sleep(remaining)

            capture_started = time.monotonic()
            captured_at = base.now_iso()
            filename = f"foto_{index:02d}_{timestamp_for_filename()}.jpg"
            original_path = original_dir / filename
            annotated_path = annotated_dir / f"anotasi_{filename}"

            print(f"\n[{index}/{PHOTO_COUNT}] Mengambil foto...")
            frame = camera.capture()
            save_image(original_path, frame, "foto asli")
            print(f"Foto asli tersimpan: {original_path}")

            print(f"[{index}/{PHOTO_COUNT}] Menganalisis foto dengan YOLO + CNN...")
            result = reader.read(frame)

            if result.annotated is not None:
                save_image(annotated_path, result.annotated, "hasil anotasi")
                saved_annotation = annotated_path
                print(f"Anotasi tersimpan : {annotated_path}")
            else:
                saved_annotation = None

            record = result_to_dict(
                index, captured_at, original_path, saved_annotation, result
            )
            records.append(record)

            print(f"Hasil YOLO        : {result.yolo}")
            print(f"Hasil CNN         : {result.cnn}")
            print(f"Model sepakat     : {'YA' if result.models_agree else 'TIDAK'}")
            print(f"Slot valid        : {result.count}/{result.expected}")
            print(f"Kualitas gambar   : {'LAYAK' if result.quality_ok else 'TIDAK LAYAK'}")
            print(f"Confidence minimum: {result.confidence:.3f}")
            print(f"Waktu inferensi   : {result.elapsed:.2f} detik")
            if result.error:
                print(f"Error             : {result.error}")

            # Jadwalkan awal foto berikutnya 5 detik setelah awal foto ini.
            # Jika inferensi lebih lama dari 5 detik, lanjut segera setelah
            # inferensi selesai; kamera dan inferensi tidak pernah overlap.
            next_capture_deadline = capture_started + CAPTURE_INTERVAL_SECONDS

        report = {
            "test_name": "pengujian_3_foto_CD_v2",
            "run_id": run_id,
            "photo_count": PHOTO_COUNT,
            "target_capture_interval_seconds": CAPTURE_INTERVAL_SECONDS,
            "interval_definition": "antarawal pengambilan foto",
            "processing_mode": "setiap foto dianalisis secara independen",
            "baseline_comparison": False,
            "max_delta_validation": False,
            "state_csv_outbox_modified": False,
            "http_upload": False,
            "completed_at": base.now_iso(),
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
                f"Foto {item['photo_number']}: "
                f"YOLO={item['yolo']} | CNN={item['cnn']} | "
                f"sepakat={'YA' if item['models_agree'] else 'TIDAK'} | "
                f"slot={item['valid_slots']}/{item['expected_slots']}"
            )
        print(f"\nLaporan JSON: {report_path}")
        print(f"Seluruh hasil: {run_dir}")
        print("Pengujian selesai. State, CSV produksi, dan outbox tidak disentuh.")
        print("=" * 68)
        return 0

    finally:
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
