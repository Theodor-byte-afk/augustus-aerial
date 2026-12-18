#!/usr/bin/env python3
"""
Tests für das erweiterte RosettaDrone-Protokoll (M1–M9 + H12):
- M1: 1-Hz GCS-Heartbeat an RosettaDrone (hält 1.5-s-PC-Watchdog wach)
- M2: PARAM_SET-Sync für RD_MAX_HSPD / RD_MAX_VSPD / RD_MAX_YAWR + PARAM_VALUE-Rücklesen
- M4: Piloten-Übernahme via STATUSTEXT (RD_PILOT_OVERRIDE -> Skill-Stopp + Bewegungs-Sperre -> CLEAR)
- M5: DISTANCE_SENSOR (max_distance + 1 = freie Sicht 30 m) + OBSTACLE_DISTANCE (4 Sektoren) + RD_DJI_BRAKING
- M6: Einheitliche Boot-Uhr über SYSTEM_TIME / ATTITUDE / MOUNT_ORIENTATION
- H12: set_gimbal sendet ausschließlich DO_SET_SERVO (Kanal 9), kein RC_CHANNELS_OVERRIDE / DO_MOUNT_CONTROL
"""

import time
import unittest
from types import SimpleNamespace

from pymavlink import mavutil

from drone_bridge import RosettaDroneBridge


class _FakeMavInner:
    def __init__(self) -> None:
        self.heartbeats = []
        self.param_sets = []
        self.cmd_longs = []
        self.rc_overrides = []

    def heartbeat_send(self, *args):
        self.heartbeats.append(args)

    def param_set_send(self, sysid, compid, param_id, param_value, param_type):
        self.param_sets.append((param_id, param_value, param_type))

    def command_long_send(self, *args):
        self.cmd_longs.append(args)

    def rc_channels_override_send(self, *args):
        self.rc_overrides.append(args)


class _FakeMavConn:
    def __init__(self) -> None:
        self.target_system = 1
        self.target_component = 1
        self.mav = _FakeMavInner()


def _msg(mtype: str, **kwargs):
    ns = SimpleNamespace(**kwargs)
    ns.get_type = lambda: mtype
    return ns


class TestRosettaProtocol(unittest.TestCase):
    def _make_live_bridge(self):
        b = RosettaDroneBridge()
        b.running = True
        b.mav = _FakeMavConn()
        b.last_heartbeat = time.monotonic()
        b.armed = True
        b.rel_alt_m = 4.0
        b.lat = 47.641468
        b.lon = -122.140165
        b.safety.set_home(47.641468, -122.140165)
        return b

    def test_m1_gcs_heartbeat_1hz(self) -> None:
        b = self._make_live_bridge()
        b._send_gcs_heartbeat_if_due()
        self.assertEqual(len(b.mav.mav.heartbeats), 1)
        self.assertEqual(b.mav.mav.heartbeats[0][0], mavutil.mavlink.MAV_TYPE_GCS)
        # Innerhalb von 0.9 s kein Doppel-Heartbeat
        b._send_gcs_heartbeat_if_due()
        self.assertEqual(len(b.mav.mav.heartbeats), 1)

    def test_m2_param_set_sync_and_readback(self) -> None:
        b = self._make_live_bridge()
        res = b.set_flight_profile("outdoor_free")
        self.assertTrue(res["ok"])
        self.assertTrue(res["rosetta_synced"])
        sent = {pid: val for pid, val, _ in b.mav.mav.param_sets}
        self.assertAlmostEqual(sent[b"RD_MAX_HSPD"], 2.0, places=2)
        self.assertAlmostEqual(sent[b"RD_MAX_VSPD"], 1.0, places=2)
        self.assertAlmostEqual(sent[b"RD_MAX_YAWR"], 25.0, places=2)

        # PARAM_VALUE Rückmeldung von RosettaDrone
        b._handle_mavlink_msg(_msg("PARAM_VALUE", param_id="RD_MAX_HSPD\x00", param_value=2.0))
        self.assertEqual(b.get_status()["rosetta_params"]["RD_MAX_HSPD"], 2.0)

    def test_m4_pilot_override_stops_skill_and_blocks_motion(self) -> None:
        b = self._make_live_bridge()
        stopped = []
        b.attach_pilot_override_cb(lambda reason: stopped.append(reason))

        b._handle_mavlink_msg(_msg("STATUSTEXT", text="RD_PILOT_OVERRIDE:5s"))
        self.assertEqual(stopped, ["pilot_override"])
        self.assertTrue(b.get_status()["pilot_override_active"])

        # PC-Bewegung muss sofort abgelehnt werden!
        res = b.move_velocity(forward_mps=0.3, duration_s=0.4, desk_mode=False)
        self.assertFalse(res["ok"])
        self.assertIn("PILOT_OVERRIDE", res["error"])

        # Nach CLEAR wieder frei
        b._handle_mavlink_msg(_msg("STATUSTEXT", text="RD_PILOT_OVERRIDE_CLEAR"))
        self.assertFalse(b.get_status()["pilot_override_active"])

    def test_m5_free_sight_obstacle_distance_and_braking(self) -> None:
        b = self._make_live_bridge()
        # max_distance + 1 (3001 cm) = freie Sicht (30.0 m, KEIN None!)
        b._handle_mavlink_msg(
            _msg("DISTANCE_SENSOR", current_distance=3001, min_distance=70, max_distance=3000, orientation=0)
        )
        self.assertEqual(b.get_status()["front_stereo_m"], 30.0)

        # Sektor-genaue OBSTACLE_DISTANCE (4 Front-Stereo-Sektoren)
        dists = [3001, 420, 510, 3001] + [65535] * 68
        b._handle_mavlink_msg(
            _msg("OBSTACLE_DISTANCE", distances=dists, min_distance=70, max_distance=3000)
        )
        st = b.get_status()
        self.assertEqual(st["front_obstacle_sectors_m"], [30.0, 4.2, 5.1, 30.0])
        self.assertEqual(st["front_stereo_m"], 4.2)

        # DJI-Autobremse melden
        b._handle_mavlink_msg(_msg("STATUSTEXT", text="RD_DJI_BRAKING:1"))
        self.assertTrue(b.get_status()["dji_is_braking"])
        b._handle_mavlink_msg(_msg("STATUSTEXT", text="RD_DJI_BRAKING:0"))
        self.assertFalse(b.get_status()["dji_is_braking"])

    def test_m6_unified_boot_clock_and_h12_clean_gimbal(self) -> None:
        b = self._make_live_bridge()
        b._handle_mavlink_msg(_msg("SYSTEM_TIME", time_boot_ms=123456))
        b._handle_mavlink_msg(_msg("ATTITUDE", time_boot_ms=123500, yaw=1.5708))
        b._handle_mavlink_msg(_msg("MOUNT_ORIENTATION", time_boot_ms=123500, pitch=-25.0))
        self.assertIsNotNone(b.get_status()["drone_boot_offset_ms"])
        self.assertEqual(b.last_attitude_boot_ms, 123500)
        self.assertEqual(b.last_gimbal_boot_ms, 123500)
        self.assertEqual(b.get_status()["gimbal_pitch_deg"], -25.0)

        # H12: set_gimbal sendet NUR DO_SET_SERVO Kanal 9, kein RC_CHANNELS_OVERRIDE & kein DO_MOUNT_CONTROL!
        res = b.set_gimbal(-30.0)
        self.assertTrue(res["ok"])
        self.assertEqual(len(b.mav.mav.cmd_longs), 1)
        self.assertEqual(b.mav.mav.cmd_longs[0][2], mavutil.mavlink.MAV_CMD_DO_SET_SERVO)
        self.assertEqual(len(b.mav.mav.rc_overrides), 0)


if __name__ == "__main__":
    unittest.main()
