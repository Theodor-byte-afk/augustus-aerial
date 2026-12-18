#!/usr/bin/env python3
"""
Phase 4.3 – Hard-Example-Miner (`training/hard_example_miner.py`):
Speichert automatisch schwierige Flugbilder (max. 1 Bild alle 2 s) nach `dataset/hard/` bei:
- YOLO-Konfidenz im Unsicherheitsband 0.30..0.60
- Widerspruch zwischen YOLO und SegFormer an derselben Bildposition
- Nach Nachsehen verworfener Landmarke
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


class HardExampleMiner:
    """Rate-limitierter Active-Learning-Sammler für das Vision-Modell (<= 1 Frame / 2 s)."""

    def __init__(self, out_dir: str = "dataset/hard", min_interval_s: float = 2.0, max_saved: int = 1000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = max(1.0, float(min_interval_s))
        self.max_saved = int(max_saved)
        self._last_save_ts: float = 0.0
        self.saved_count: int = len(list(self.out_dir.glob("*.jpg")))

    def maybe_capture(
        self,
        raw_frame: Optional[np.ndarray],
        detections: List[Dict[str, Any]],
        aerial_map: Optional[np.ndarray] = None,
        aerial_names: Optional[List[str]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        if raw_frame is None or self.saved_count >= self.max_saved:
            return None
        now = time.monotonic()
        if (now - self._last_save_ts) < self.min_interval_s:
            return None

        reasons: List[str] = []
        hard_objs: List[Dict[str, Any]] = []
        for d in detections:
            if d.get("source") == "panoptic":
                continue
            conf = float(d.get("conf", 1.0))
            if 0.30 <= conf <= 0.60:
                reasons.append(f"low_conf:{d.get('label')}({conf:.2f})")
                hard_objs.append({"label": d.get("label"), "conf": conf, "bbox_norm": d.get("bbox_norm")})
            # Widerspruch YOLO vs. SegFormer prüfen (z.B. YOLO sagt Auto/Person, SegFormer sagt sky/building_wall)
            if aerial_map is not None and aerial_names and d.get("bbox_norm"):
                x1n, y1n, x2n, y2n = d["bbox_norm"]
                cx = min(aerial_map.shape[1] - 1, max(0, int(((x1n + x2n) * 0.5) * aerial_map.shape[1])))
                cy = min(aerial_map.shape[0] - 1, max(0, int(((y1n + y2n) * 0.5) * aerial_map.shape[0])))
                ci = int(aerial_map[cy, cx])
                seg_lbl = aerial_names[ci] if 0 <= ci < len(aerial_names) else "unknown"
                if d.get("label") in ("car", "truck", "person") and seg_lbl in ("sky", "water_body"):
                    reasons.append(f"conflict:{d.get('label')}_vs_{seg_lbl}")
                    hard_objs.append({"label": d.get("label"), "segformer": seg_lbl, "bbox_norm": d.get("bbox_norm")})

        if not reasons:
            return None

        self._last_save_ts = now
        stem = f"hard_{time.strftime('%Y%m%d_%H%M%S')}_{int((now % 1) * 1000):03d}"
        img_p = self.out_dir / f"{stem}.jpg"
        meta_p = self.out_dir / f"{stem}.json"
        cv2.imwrite(str(img_p), raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        meta = {
            "image": img_p.name,
            "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reasons": reasons[:6],
            "hard_objects": hard_objs[:8],
            "telemetry": {
                "alt_m": (telemetry or {}).get("rel_alt_m"),
                "gimbal_deg": (telemetry or {}).get("gimbal_pitch_deg"),
                "sim_level": (telemetry or {}).get("sim_level"),
            },
            "reviewed": False,
            "approved": None,
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.saved_count += 1
        return img_p

    def list_pending_reviews(self, limit: int = 30) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for mp in sorted(self.out_dir.glob("*.json"), reverse=True):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                if not m.get("reviewed"):
                    m["stem"] = mp.stem
                    out.append(m)
                    if len(out) >= limit:
                        break
            except Exception:
                pass
        return out

    def mark_review(self, stem: str, approved: bool, corrected_label: Optional[str] = None) -> Dict[str, Any]:
        mp = self.out_dir / f"{Path(stem).name}.json"
        if not mp.exists():
            return {"ok": False, "error": "Hard-Example nicht gefunden."}
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["reviewed"] = True
        m["approved"] = bool(approved)
        if corrected_label:
            m["corrected_label"] = str(corrected_label).strip()
        mp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "stem": stem, "approved": bool(approved)}
