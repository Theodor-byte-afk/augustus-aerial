"""Tests für die Engpass-Blockade-Erkennung & Jev-Entscheidungspipeline (Schicht 4 + 5 + Audit)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from augustus.assistant.jev_triage import JevBottleneckDecisionLayer
from augustus.command.audit import AnonymousAuditLogger
from augustus.contracts import Person3D, SpatialFrame
from augustus.situation.bottleneck import BottleneckMonitor


def test_bottleneck_free_corridor_no_alarm():
    mon = BottleneckMonitor()
    jev_layer = JevBottleneckDecisionLayer(enable_deepseek_second_opinion=False)
    now = time.time()
    sp = SpatialFrame(
        cam_id="cam_main",
        ts_wall=now,
        persons=[Person3D(track_id=1, e_m=-1.5, n_m=18.0, vx_ms=0.0, vy_ms=1.1, hits=5)],
    )
    bn = mon.measure(sp, now_wall=now)
    assert bn["corridor_blocked"] is False
    assert bn["free_corridor_width_m"] >= 3.5
    dec, prop = jev_layer.evaluate(bn, allow_deepseek=False)
    assert dec["status"] == "ENGPASS_FREI"
    assert dec["alarm"] == "nein"
    assert prop is None


def test_bottleneck_blocked_triggers_proposal_unit_and_audit(tmp_path: Path):
    audit_p = tmp_path / "v2_audit.jsonl"
    audit = AnonymousAuditLogger(log_path=audit_p)
    mon = BottleneckMonitor()
    jev_layer = JevBottleneckDecisionLayer(audit_logger=audit, enable_deepseek_second_opinion=False)

    now = time.time()
    # 16 Personen quer über den 5,2m-Engpass verteilt -> freie Breite < 1.5 m, Abfluss stockt!
    persons = [
        Person3D(
            track_id=i + 1,
            e_m=-2.2 + (i % 8) * 0.62,
            n_m=17.0 + (i // 8) * 1.4,
            vx_ms=0.0,
            vy_ms=0.15,
            hits=6,
        )
        for i in range(16)
    ]
    sp = SpatialFrame(cam_id="cam_main", ts_wall=now, persons=persons)
    bn = mon.measure(sp, now_wall=now)
    assert bn["corridor_blocked"] is True
    assert bn["free_corridor_width_m"] < 2.2
    dec, prop = jev_layer.evaluate(bn, allow_deepseek=False)
    assert dec["status"] == "ENGPASS_BLOCKIERT"
    assert dec["risk_score"] >= 0.60
    assert dec["recommended_unit"]["id"] == "sec_1"
    assert prop is not None and prop.rule_id == "JEV_BOTTLENECK_BLOCKED"
    lines = audit_p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1 and json.loads(lines[0])["event"] == "jev_bottleneck_evaluation"


def test_bottleneck_stale_data_skips_jev():
    mon = BottleneckMonitor()
    jev_layer = JevBottleneckDecisionLayer(enable_deepseek_second_opinion=False)
    now = time.time()
    sp = SpatialFrame(cam_id="cam_main", ts_wall=now - 6.0, persons=[])
    bn = mon.measure(sp, now_wall=now)
    assert bn["is_stale"] is True
    dec, prop = jev_layer.evaluate(bn, allow_deepseek=False)
    assert dec["status"] == "LAGE_UNKLAR"
    assert dec["jev_mode"] == "skipped_stale"
    assert prop is None
