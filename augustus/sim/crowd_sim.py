"""
Augustus Aerial v2 — 3D-Crowd-Simulation mit JuPedSim, GPS & virtuellem Laser (`augustus/sim/crowd_sim.py`)
===========================================================================================================
Vollautomatisch per Agent steuerbare 3D-Simulationsumgebung für Schichten 1, 3, 4, 5 & 6:
  - Physikalisch echte Fußgängerdynamik über `JuPedSim` (Forschungszentrum Jülich)
  - 4 Szenarien: `engpass_stau`, `gegenstrom`, `panik_flucht`, `normallage`
  - Virtuelle 3D-Kamera (`1280x720`, ENU-Pose + WGS84-GPS-Anker Dresden Altmarkt)
  - Virtueller Laser-Entfernungsmesser (3 Messpunkte mit realistischem ±4 cm Rauschen)
    zur echten Prüfung von `LaserDepthCalibrator` (wahre Skala `1.75` vs. geschätzte Skala)
  - Live-Ground-Truth-Vergleich (Personenzahl, Maximaldichte Pers./m², GPS-Hotspot, Vorwarnzeit)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import jupedsim as jps
import numpy as np
from shapely import Polygon

from augustus.contracts import CameraPose, HeadPoint, LaserPoint, PerceptionFrame, SensorFrame
from camera_model import CameraModel

DEFAULT_HOME_LAT = 51.049329
DEFAULT_HOME_LON = 13.738144

SCENARIOS = ("engpass_stau", "gegenstrom", "panik_flucht", "normallage")


def enu_to_gps(
    e_m: float,
    n_m: float,
    home_lat: float = DEFAULT_HOME_LAT,
    home_lon: float = DEFAULT_HOME_LON,
) -> Tuple[float, float]:
    """Konvertiert lokale ENU-Meter exakt in WGS84-GPS-Koordinaten `(lat, lon)`."""
    lat = home_lat + (n_m / 111320.0)
    lon = home_lon + (e_m / max(1.0, 111320.0 * math.cos(math.radians(home_lat))))
    return round(lat, 6), round(lon, 6)


class CrowdSim3D:
    """JuPedSim-basierte 3D-Weihnachtsmarkt-Simulation mit virtuellem Laser, GPS & Ground Truth."""

    TRUE_DEPTH_SCALE = 1.75  # Unkalibrierte relative Tiefe = wahre Tiefe / 1.75

    def __init__(
        self,
        scenario: str = "engpass_stau",
        cam_id: str = "sim_cam_4k",
        home_lat: float = DEFAULT_HOME_LAT,
        home_lon: float = DEFAULT_HOME_LON,
        seed: int = 42,
    ) -> None:
        self.scenario = scenario if scenario in SCENARIOS else "engpass_stau"
        self.cam_id = cam_id
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self.width_px = 1280
        self.height_px = 720
        self.pose = CameraPose(
            cam_id=cam_id,
            kind="sim_jupedsim",
            enu_m=(0.0, 0.0, 16.0),
            yaw_deg=0.0,
            pitch_deg=-32.0,
            fov_h_deg=72.0,
            width_px=self.width_px,
            height_px=self.height_px,
        )
        self.cam = CameraModel(
            width_px=self.width_px,
            height_px=self.height_px,
            height_m=self.pose.enu_m[2],
            pitch_deg=self.pose.pitch_deg,
            fov_h_deg=self.pose.fov_h_deg,
            yaw_deg=self.pose.yaw_deg,
        )

        # Statische 3D-Strukturen für UnifiedMap3D & 3D-Kamera-Renderer:
        # [id, kind, e, n, z0, w, l, h, yaw_deg]
        self.static_blocks: List[List[Any]] = [
            ["SIM_GEB_NORD", "building", 0.0, 44.0, 0.0, 40.0, 10.0, 16.0, -8.0],
            ["SIM_GEB_WEST", "building", -22.0, 22.0, 0.0, 8.0, 32.0, 14.0, 0.0],
            ["SIM_GEB_OST", "building", 22.0, 22.0, 0.0, 8.0, 32.0, 14.0, 0.0],
            ["BUDE_WEST", "stall", -7.2, 19.0, 0.0, 9.6, 5.6, 3.2, 0.0],
            ["BUDE_OST", "stall", 7.2, 19.0, 0.0, 9.6, 5.6, 3.2, 0.0],
            ["WEIHNACHTSBAUM", "tree", 11.5, 29.0, 0.0, 5.0, 5.0, 14.0, 0.0],
        ]

        self._sim: Any = None
        self._sim_time_s = 0.0
        self._frame_seq = 0
        self._prev_pos: Dict[int, Tuple[float, float]] = {}
        self._first_warn_sim_s: Optional[float] = None
        self._peak_density_sim_s: Optional[float] = None
        self._last_gt: Dict[str, Any] = {}
        self._build_simulation()

    def _build_simulation(self) -> None:
        """Erstellt die JuPedSim-Geometrie und startet die Agenten für das gewählte Szenario."""
        self._sim_time_s = 0.0
        self._prev_pos.clear()
        self._first_warn_sim_s = None
        self._peak_density_sim_s = None

        # Platz: E in [-16, 16], N in [4, 38], mit zwei Marktbuden als Engstelle (4.4 m Breite in der Mitte)
        holes = [
            [(-12.0, 16.2), (-2.2, 16.2), (-2.2, 21.8), (-12.0, 21.8)],
            [(2.2, 16.2), (12.0, 16.2), (12.0, 21.8), (2.2, 21.8)],
        ]
        if self.scenario == "panik_flucht":
            # Offenerer Platz für radiale Flucht in alle 4 Richtungen
            holes = [
                [(-12.5, 17.0), (-6.0, 17.0), (-6.0, 21.0), (-12.5, 21.0)],
                [(6.0, 17.0), (12.5, 17.0), (12.5, 21.0), (6.0, 21.0)],
            ]

        geom = Polygon([(-16.0, 4.0), (16.0, 4.0), (16.0, 38.0), (-16.0, 38.0)], holes=holes)
        sim = jps.Simulation(model=jps.CollisionFreeSpeedModel(), geometry=geom, dt=0.05)

        ex_n = sim.add_exit_stage([(-3.5, 36.4), (3.5, 36.4), (3.5, 37.8), (-3.5, 37.8)])
        ex_s = sim.add_exit_stage([(-3.5, 4.2), (3.5, 4.2), (3.5, 5.6), (-3.5, 5.6)])
        j_north = sim.add_journey(jps.JourneyDescription([ex_n]))
        j_south = sim.add_journey(jps.JourneyDescription([ex_s]))

        if self.scenario == "engpass_stau":
            spawn = Polygon([(-11.0, 6.5), (11.0, 6.5), (11.0, 15.5), (-11.0, 15.5)])
            pts = jps.distribute_by_number(
                polygon=spawn, number_of_agents=185, distance_to_agents=0.42, distance_to_polygon=0.3, seed=self.seed
            )
            for p in pts:
                sim.add_agent(
                    jps.CollisionFreeSpeedModelAgentParameters(
                        journey_id=j_north, stage_id=ex_n, position=p, desired_speed=1.35
                    )
                )

        elif self.scenario == "gegenstrom":
            sp_s = Polygon([(-9.0, 7.0), (9.0, 7.0), (9.0, 15.2), (-9.0, 15.2)])
            sp_n = Polygon([(-9.0, 22.8), (9.0, 22.8), (9.0, 31.0), (-9.0, 31.0)])
            for p in jps.distribute_by_number(polygon=sp_s, number_of_agents=95, distance_to_agents=0.45, distance_to_polygon=0.3, seed=self.seed):
                sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(journey_id=j_north, stage_id=ex_n, position=p, desired_speed=1.3))
            for p in jps.distribute_by_number(polygon=sp_n, number_of_agents=95, distance_to_agents=0.45, distance_to_polygon=0.3, seed=self.seed + 1):
                sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(journey_id=j_south, stage_id=ex_s, position=p, desired_speed=1.3))

        elif self.scenario == "panik_flucht":
            ex_w = sim.add_exit_stage([(-15.8, 15.0), (-14.5, 15.0), (-14.5, 23.0), (-15.8, 23.0)])
            ex_e = sim.add_exit_stage([(14.5, 15.0), (15.8, 15.0), (15.8, 23.0), (14.5, 23.0)])
            j_w = sim.add_journey(jps.JourneyDescription([ex_w]))
            j_e = sim.add_journey(jps.JourneyDescription([ex_e]))
            center = Polygon([(-5.2, 14.0), (5.2, 14.0), (5.2, 24.0), (-5.2, 24.0)])
            pts = jps.distribute_by_number(polygon=center, number_of_agents=150, distance_to_agents=0.44, distance_to_polygon=0.25, seed=self.seed)
            for p in pts:
                dx, dy = p[0], p[1] - 19.0
                if abs(dx) >= abs(dy):
                    jid, stg = (j_e, ex_e) if dx >= 0 else (j_w, ex_w)
                else:
                    jid, stg = (j_north, ex_n) if dy >= 0 else (j_south, ex_s)
                sim.add_agent(
                    jps.CollisionFreeSpeedModelAgentParameters(
                        journey_id=jid, stage_id=stg, position=p, desired_speed=2.6
                    )
                )

        else:  # normallage
            spawn = Polygon([(-13.0, 6.0), (13.0, 6.0), (13.0, 15.0), (-13.0, 15.0)])
            pts = jps.distribute_by_number(polygon=spawn, number_of_agents=36, distance_to_agents=1.4, distance_to_polygon=0.5, seed=self.seed)
            for p in pts:
                sim.add_agent(
                    jps.CollisionFreeSpeedModelAgentParameters(
                        journey_id=j_north, stage_id=ex_n, position=p, desired_speed=1.05
                    )
                )

        self._sim = sim

    def _project_enu_to_px(self, e: float, n: float, z: float) -> Optional[Tuple[float, float, float]]:
        """Projiziert einen 3D-Weltpunkt `(e, n, z)` exakt in die virtuelle Kamera `(u_px, v_px, dist_m)`."""
        ce, cn, cz = self.pose.enu_m
        de, dn, dz = e - ce, n - cn, z - cz
        # Kamera blickt Richtung +N (yaw=0), pitch < 0 (nach unten)
        p_rad = math.radians(abs(self.pose.pitch_deg))
        cos_p, sin_p = math.cos(p_rad), math.sin(p_rad)
        z_cam = dn * cos_p - dz * sin_p
        if z_cam <= 1.5:
            return None
        y_down = -dn * sin_p - dz * cos_p
        x_right = de
        fx = (self.width_px * 0.5) / math.tan(math.radians(self.pose.fov_h_deg * 0.5))
        u_px = self.width_px * 0.5 + (x_right / z_cam) * fx
        v_px = self.height_px * 0.5 + (y_down / z_cam) * fx
        if not (0.0 <= u_px < self.width_px and 0.0 <= v_px < self.height_px):
            return None
        dist = math.sqrt(de * de + dn * dn + dz * dz)
        return u_px, v_px, dist

    def _render_synthetic_frame(self, agents_3d: List[Tuple[int, float, float, float, float]]) -> Tuple[np.ndarray, List[HeadPoint], np.ndarray, List[LaserPoint]]:
        img = np.full((self.height_px, self.width_px, 3), (14, 18, 25), dtype=np.uint8)

        # 1) Boden-Raster in 3D-Perspektive
        for g in range(-16, 18, 4):
            p1 = self._project_enu_to_px(float(g), 6.0, 0.0)
            p2 = self._project_enu_to_px(float(g), 38.0, 0.0)
            if p1 and p2:
                cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (28, 36, 48), 1, cv2.LINE_AA)
        for gn in range(6, 40, 4):
            p1 = self._project_enu_to_px(-16.0, float(gn), 0.0)
            p2 = self._project_enu_to_px(16.0, float(gn), 0.0)
            if p1 and p2:
                cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (28, 36, 48), 1, cv2.LINE_AA)

        # 2) Marktbuden & Gebäude als 3D-Wireframe/Flächen
        for bid, kind, ce, cn, z0, w, l, h, _yaw in self.static_blocks:
            col = (55, 130, 195) if kind == "stall" else ((50, 150, 90) if kind == "tree" else (80, 95, 115))
            corners = [
                (ce - w / 2, cn - l / 2),
                (ce + w / 2, cn - l / 2),
                (ce + w / 2, cn + l / 2),
                (ce - w / 2, cn + l / 2),
            ]
            bot = [self._project_enu_to_px(x, y, z0) for x, y in corners]
            top = [self._project_enu_to_px(x, y, z0 + h) for x, y in corners]
            if all(bot) and all(top):
                pts_t = np.array([[int(p[0]), int(p[1])] for p in top], dtype=np.int32)
                cv2.fillConvexPoly(img, pts_t, (col[0] // 2, col[1] // 2, col[2] // 2))
                cv2.polylines(img, [pts_t], True, col, 1, cv2.LINE_AA)
                for b_p, t_p in zip(bot, top):
                    cv2.line(img, (int(b_p[0]), int(b_p[1])), (int(t_p[0]), int(t_p[1])), col, 1, cv2.LINE_AA)

        # 3) Animierte JuPedSim-Personen als realistische 3D-Silhouetten (Schatten, Beine, Oberkörper, Schultern, Kopf)
        #    damit echte Vision-Modelle (VisDrone-YOLO11s, HeadYOLO, P2PNet, M3 Pose) darauf ansprechen!
        heads: List[HeadPoint] = []
        jacket_palette = (
            (58, 66, 82), (76, 62, 54), (48, 72, 64), (88, 68, 58),
            (65, 58, 78), (92, 86, 78), (52, 56, 64), (105, 76, 62),
        )
        # Hellerer Pflaster-Untergrund für klaren Kontrast der Personen-Silhouetten
        p_fl = [self._project_enu_to_px(x, y, 0.0) for x, y in ((-16.0, 4.0), (16.0, 4.0), (16.0, 38.0), (-16.0, 38.0))]
        if all(p_fl):
            pts_fl = np.array([[int(p[0]), int(p[1])] for p in p_fl], dtype=np.int32)
            cv2.fillConvexPoly(img, pts_fl, (54, 58, 66))
            for g in range(-16, 18, 4):
                p1 = self._project_enu_to_px(float(g), 6.0, 0.0)
                p2 = self._project_enu_to_px(float(g), 38.0, 0.0)
                if p1 and p2:
                    cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (68, 74, 84), 1, cv2.LINE_AA)

        # Tiefensortierung (hinten nach vorne)
        for aid, e, n, vx, vy in sorted(agents_3d, key=lambda a: -a[2]):
            p_foot = self._project_enu_to_px(e, n, 0.0)
            p_hip = self._project_enu_to_px(e, n, 0.85)
            p_sh = self._project_enu_to_px(e, n, 1.38)
            p_head = self._project_enu_to_px(e, n, 1.65)
            if p_head is None:
                continue
            hx, hy = int(p_head[0]), int(p_head[1])
            person_h = max(8, int(abs((p_foot[1] if p_foot else hy + 18) - hy)))
            head_r = max(2, int(round(person_h * 0.13)))
            sh_w = max(3, int(round(person_h * 0.24)))
            j_col = jacket_palette[aid % len(jacket_palette)]

            # Bodenschatten
            if p_foot is not None:
                fx_i, fy_i = int(p_foot[0]), int(p_foot[1])
                cv2.ellipse(img, (fx_i, fy_i), (max(3, sh_w), max(2, head_r)), 0, 0, 360, (32, 35, 40), -1)
                # Beine
                hip_y = int(p_hip[1]) if p_hip else int((fy_i + hy) * 0.52)
                leg_dx = max(1, sh_w // 3)
                cv2.line(img, (fx_i - leg_dx, fy_i), (fx_i - max(1, leg_dx // 2), hip_y), (34, 38, 46), max(2, head_r), cv2.LINE_AA)
                cv2.line(img, (fx_i + leg_dx, fy_i), (fx_i + max(1, leg_dx // 2), hip_y), (34, 38, 46), max(2, head_r), cv2.LINE_AA)
                # Oberkörper / Jacke
                sh_y = int(p_sh[1]) if p_sh else (hy + head_r + 1)
                cv2.rectangle(img, (hx - sh_w, sh_y), (hx + sh_w, hip_y), j_col, -1)
                cv2.rectangle(img, (hx - sh_w, sh_y), (hx + sh_w, hip_y), (120, 128, 140), 1)
            # Kopf (Hautton + dunkle Haare oben)
            cv2.circle(img, (hx, hy), head_r, (168, 192, 224), -1, cv2.LINE_AA)
            cv2.ellipse(img, (hx, hy - max(1, head_r // 3)), (head_r, max(1, int(head_r * 0.65))), 0, 180, 360, (38, 34, 32), -1)

            heads.append(
                HeadPoint(
                    u_norm=round(p_head[0] / float(self.width_px), 5),
                    v_norm=round(p_head[1] / float(self.height_px), 5),
                    conf=0.92,
                    source="jupedsim_gt",
                )
            )

        # 4) Synthetische unkalibrierte Tiefenkarte (64x36) + 3 virtuelle Laser-Messpunkte (±4 cm Rauschen)
        dw, dh = 64, 36
        rel_depth = np.full((dh, dw), 20.0, dtype=np.float32)
        us = (np.arange(dw, dtype=np.float64) + 0.5) * (self.width_px / dw)
        vs = (np.arange(dh, dtype=np.float64) + 0.5) * (self.height_px / dh)
        uu, vv = np.meshgrid(us, vs)
        _r, _f, up = self.cam.ray_components(uu, vv)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_true = np.where(up < -0.02, -self.pose.enu_m[2] / up, 80.0)
        t_true = np.clip(t_true, 4.0, 90.0)
        rel_depth = (t_true / self.TRUE_DEPTH_SCALE).astype(np.float32)

        laser_pts: List[LaserPoint] = []
        for (le, ln) in ((-4.0, 12.0), (0.0, 19.0), (4.0, 28.0)):
            lp = self._project_enu_to_px(le, ln, 0.0)
            if lp is not None:
                dist_noisy = float(lp[2] + self._rng.normal(0.0, 0.04))
                laser_pts.append(
                    LaserPoint(
                        u_norm=round(lp[0] / float(self.width_px), 4),
                        v_norm=round(lp[1] / float(self.height_px), 4),
                        distance_m=round(dist_noisy, 3),
                        quality=0.98,
                        sensor_id="sim_laser_1",
                    )
                )
                # Laser-Messpunkt im Bild dezent als rotes Fadenkreuz anzeigen
                lx, ly = int(lp[0]), int(lp[1])
                cv2.drawMarker(img, (lx, ly), (80, 90, 250), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

        return img, heads, rel_depth, laser_pts

    def step(self, substeps: int = 4) -> Tuple[SensorFrame, PerceptionFrame, Dict[str, Any]]:
        """Schreitet die JuPedSim-Simulation um `substeps * 0.05 s` voran und liefert Schicht 1 + 2 + Ground Truth."""
        for _ in range(max(1, int(substeps))):
            if self._sim.agent_count() < 5:
                self._build_simulation()
                break
            self._sim.iterate()
            self._sim_time_s += 0.05

        dt_step = max(0.05, substeps * 0.05)
        agents_3d: List[Tuple[int, float, float, float, float]] = []
        cell_bins: Dict[Tuple[int, int], int] = {}
        for ag in self._sim.agents():
            aid = int(ag.id)
            e, n = float(ag.position[0]), float(ag.position[1])
            pe, pn = self._prev_pos.get(aid, (e, n))
            vx, vy = (e - pe) / dt_step, (n - pn) / dt_step
            self._prev_pos[aid] = (e, n)
            agents_3d.append((aid, e, n, vx, vy))
            ckey = (int(math.floor(e / 2.0)), int(math.floor(n / 2.0)))
            cell_bins[ckey] = cell_bins.get(ckey, 0) + 1

        gt_max_dens = 0.0
        gt_hot_enu = (0.0, 19.0)
        for (ix, iy), cnt in cell_bins.items():
            d = cnt / 4.0
            if d > gt_max_dens:
                gt_max_dens = d
                gt_hot_enu = ((ix + 0.5) * 2.0, (iy + 0.5) * 2.0)

        if gt_max_dens >= 4.0 and self._peak_density_sim_s is None:
            self._peak_density_sim_s = self._sim_time_s

        bgr, heads, rel_depth, laser_pts = self._render_synthetic_frame(agents_3d)
        self._frame_seq += 1
        now_w = time.time()
        now_m = time.monotonic()

        sf = SensorFrame(
            cam_id=self.cam_id,
            pose=self.pose,
            frame_bgr=bgr,
            ts_wall=now_w,
            ts_mono=now_m,
            laser_points=laser_pts,
            frame_seq=self._frame_seq,
        )
        pf = PerceptionFrame(
            cam_id=self.cam_id,
            pose=self.pose,
            ts_wall=now_w,
            ts_mono=now_m,
            frame_w=self.width_px,
            frame_h=self.height_px,
            detections=[],
            head_points=heads,
            depth_map_rel=rel_depth,
            laser_points=laser_pts,
            inference_ms=1.5,
        )

        hot_gps = enu_to_gps(gt_hot_enu[0], gt_hot_enu[1], self.home_lat, self.home_lon)
        self._last_gt = {
            "scenario": self.scenario,
            "sim_time_s": round(self._sim_time_s, 1),
            "gt_persons": len(agents_3d),
            "gt_visible_heads": len(heads),
            "gt_max_density_pm2": round(gt_max_dens, 2),
            "gt_hotspot_enu": [round(gt_hot_enu[0], 1), round(gt_hot_enu[1], 1)],
            "gt_hotspot_gps": [hot_gps[0], hot_gps[1]],
            "true_depth_scale": self.TRUE_DEPTH_SCALE,
            "laser_points": len(laser_pts),
        }
        return sf, pf, dict(self._last_gt)
