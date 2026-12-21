"""
Augustus Aerial v2 — Feste Datenverträge zwischen den sechs Schichten (`augustus/contracts.py`)
===============================================================================================
Alle Schichten kommunizieren ausschließlich über diese typisierten Datenklassen.
WICHTIG (Datenschutz): Rohbilder (`frame_bgr`) bleiben ausschließlich in Schicht 1→2 im RAM
und erscheinen NIEMALS in `to_dict()`-Exporten, Cloud-Aufrufen oder Audit-Logs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CameraPose:
    """Position & Ausrichtung eines Kamera-Sensors in lokalen ENU-Metern."""

    cam_id: str
    kind: str = "fixed_4k"  # fixed_4k | ptz_4k | drone | video_file | webcam
    enu_m: Tuple[float, float, float] = (0.0, 0.0, 12.0)
    yaw_deg: float = 0.0
    pitch_deg: float = -25.0
    fov_h_deg: float = 72.0
    width_px: int = 1920
    height_px: int = 1080


@dataclass(frozen=True)
class LaserPoint:
    """Einzelne Laser-Entfernungsmessung auf einem Bildpunkt `(u_norm, v_norm)` in echten Metern."""

    u_norm: float
    v_norm: float
    distance_m: float
    quality: float = 1.0
    sensor_id: str = "laser_0"
    ts_wall: float = field(default_factory=time.time)


@dataclass
class SensorFrame:
    """Ausgabe von Schicht 1 (Sensoren) → Schicht 2 (Wahrnehmung)."""

    cam_id: str
    pose: CameraPose
    frame_bgr: Any  # np.ndarray (nur flüchtig im RAM, niemals serialisiert!)
    ts_wall: float = field(default_factory=time.time)
    ts_mono: float = field(default_factory=time.monotonic)
    laser_points: List[LaserPoint] = field(default_factory=list)
    frame_seq: int = 0


@dataclass
class HeadPoint:
    """Einzelner erkannter Kopfpunkt im Bildraum (Schicht 2)."""

    u_norm: float
    v_norm: float
    conf: float
    source: str = "head_yolo"  # head_yolo | p2pnet | apgcc | visdrone


@dataclass
class PerceptionFrame:
    """Ausgabe von Schicht 2 (Wahrnehmung) → Schicht 3 (Raum)."""

    cam_id: str
    pose: CameraPose
    ts_wall: float
    ts_mono: float
    frame_w: int
    frame_h: int
    detections: List[Dict[str, Any]] = field(default_factory=list)
    head_points: List[HeadPoint] = field(default_factory=list)
    depth_map_rel: Any = None  # Optional[np.ndarray]
    aerial_map: Any = None  # Optional[np.ndarray]
    aerial_list: Optional[List[str]] = None
    pose_result: Dict[str, Any] = field(default_factory=dict)
    laser_points: List[LaserPoint] = field(default_factory=list)
    inference_ms: float = 0.0


@dataclass
class Person3D:
    """Anonyme 3D-Personenposition in ENU-Metern (Schicht 3, keine Biometrie!)."""

    track_id: int
    e_m: float
    n_m: float
    z_m: float = 1.65
    vx_ms: float = 0.0
    vy_ms: float = 0.0
    u_norm: float = 0.5
    v_norm: float = 0.5
    hits: int = 1
    state: str = "tracked"  # tracked | coasting
    missed_s: float = 0.0
    posture: str = "unknown"  # normal | sitting | lying | slumped | scuffle | unknown
    has_skeleton: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.track_id,
            "enu_m": [round(self.e_m, 2), round(self.n_m, 2), round(self.z_m, 2)],
            "vel_ms": [round(self.vx_ms, 2), round(self.vy_ms, 2)],
            "uv": [round(self.u_norm, 4), round(self.v_norm, 4)],
            "hits": self.hits,
            "state": self.state,
            "posture": self.posture,
            "has_skeleton": bool(self.has_skeleton),
        }


@dataclass
class SpatialFrame:
    """Ausgabe von Schicht 3 (Raum) → Schicht 4 (Lage)."""

    cam_id: str
    ts_wall: float
    persons: List[Person3D] = field(default_factory=list)
    vehicles: List[Dict[str, Any]] = field(default_factory=list)
    depth_scale: float = 1.0
    depth_shift_m: float = 0.0
    depth_calib_source: str = "default"  # laser | ground_plane | default
    laser_points_used: int = 0
    map3d_rev: int = 0


@dataclass
class AlertProposal:
    """
    Deterministischer, nachvollziehbarer Warnvorschlag aus Schicht 4 (Lage).
    Wird NIEMALS vom LLM erzeugt — der Mensch im Leitstand bestätigt oder verwirft!
    """

    proposal_id: str
    rule_id: str
    severity: str  # info | warn | critical
    title: str
    reason: str
    enu_m: Tuple[float, float] = (0.0, 0.0)
    metrics: Dict[str, Any] = field(default_factory=dict)
    ts_wall: float = field(default_factory=time.time)
    status: str = "pending"  # pending | approved | dismissed
    event_key: str = ""
    decided_by: str = ""
    decided_at: str = ""
    dispatched_to: str = ""
    updated_count: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.proposal_id,
            "event_key": self.event_key or self.rule_id,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "title": self.title,
            "reason": self.reason,
            "enu_m": [round(self.enu_m[0], 2), round(self.enu_m[1], 2)],
            "metrics": self.metrics,
            "ts_wall": round(self.ts_wall, 2),
            "status": self.status,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at,
            "dispatched_to": self.dispatched_to,
            "updated_count": int(self.updated_count),
        }


@dataclass
class SituationSnapshot:
    """Ausgabe von Schicht 4 (Lage) → Schicht 5 (Assistenz) & Schicht 6 (Leitstand)."""

    ts_wall: float
    cam_id: str
    person_count: int = 0
    moving_count: int = 0
    max_density_pm2: float = 0.0
    helbing_pressure: float = 0.0
    divergence: float = 0.0
    counterflow_ratio: float = 0.0
    stop_and_go_index: float = 0.0
    risk_level: str = "NORMAL"  # NORMAL | ERHOEHT | KRITISCH
    depth_calib_source: str = "default"
    is_calibrated: bool = False
    hotspot_enu: Tuple[float, float] = (0.0, 0.0)
    hotspot_uv: Optional[Tuple[float, float]] = None
    hotspot_persons: int = 0
    active_alerts: List[Dict[str, Any]] = field(default_factory=list)
    proposals: List[AlertProposal] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts_wall": round(self.ts_wall, 2),
            "cam_id": self.cam_id,
            "person_count": self.person_count,
            "moving_count": self.moving_count,
            "max_density_pm2": round(self.max_density_pm2, 2),
            "is_calibrated": bool(self.is_calibrated),
            "hotspot_enu": [round(self.hotspot_enu[0], 2), round(self.hotspot_enu[1], 2)],
            "hotspot_uv": [round(self.hotspot_uv[0], 4), round(self.hotspot_uv[1], 4)] if self.hotspot_uv else None,
            "hotspot_persons": int(self.hotspot_persons),
            "helbing_pressure": round(self.helbing_pressure, 3),
            "divergence": round(self.divergence, 3),
            "counterflow_ratio": round(self.counterflow_ratio, 3),
            "stop_and_go_index": round(self.stop_and_go_index, 3),
            "risk_level": self.risk_level,
            "depth_calib_source": self.depth_calib_source,
            "active_alerts": list(self.active_alerts),
            "proposals": [p.to_dict() for p in self.proposals],
        }


@dataclass
class AssistantBriefing:
    """Ausgabe von Schicht 5 (Assistenz/LLM) — strikt beratend (`advisory_only=True`)."""

    summary_de: str
    camera_priorities: List[str] = field(default_factory=list)
    draft_message: str = ""
    model: str = "rules_only"
    advisory_only: bool = True
    ts_wall: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary_de": self.summary_de,
            "camera_priorities": list(self.camera_priorities),
            "draft_message": self.draft_message,
            "model": self.model,
            "advisory_only": True,
            "ts_wall": round(self.ts_wall, 2),
        }
