"""
Augustus Aerial — DeepSeek 3D-Szenen-Rekonstruktion per Tool-Calling (`scene_reconstructor_3d.py`)
=================================================================================================
2-Stufen-Hybrid fuer saubere, schraege 3D-Gebaeude & Strukturen ohne LiDAR:
  Stufe 1 (Lokal, 100% gemessen):
    `UnifiedMap3D.export_geometry_summary_for_ai()` liefert die per Depth Anything V2 + SegFormer
    und 2D-RANSAC gemessenen Fassaden-Linien (Start/Ende ENU, echter Winkel `yaw_deg`, Hoehe, Distanz),
    Buden-Cluster, Baeume, Boden-Ausdehnung und Menschenmenge.
  Stufe 2 (DeepSeek API Tool-Calling):
    DeepSeek bekommt diese kompakte, metrische JSON-Geometrie und ruft strukturierte 3D-Tools auf:
      - `place_angled_building(...)` (schraege Gebaeude/Buden/Buehnen mit realistischer Bautiefe)
      - `place_landmark(...)` (Baeume, Riesenrad, Absperrungen)
      - `finalize_scene(...)` (Abschlussbericht)
    Jeder erzeugte 3D-Koerper wird validiert, geclampt und direkt in `UnifiedMap3D` (`S.b` mit `yaw`)
    eingetragen. Falls kein API-Key vorliegt oder die API nicht erreichbar ist, greift sauber der
    lokale RANSAC-Geometrie-Fallback.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "place_angled_building",
            "description": (
                "Platziert ein sauber ausgerichtetes, schraeges 3D-Gebaeude, eine Markt-Budenreihe oder eine Buehne "
                "in der ENU-3D-Karte. Verankert an den gemessenen Fassaden-Segmenten (nicht frei erfunden!)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Kurzer sachlicher Name (z. B. GEBAEUDE_NORD, FLUEGEL_OST, BUDENREIHE_1)"},
                    "kind": {"type": "string", "enum": ["building", "stall", "stage"], "description": "Strukturtyp"},
                    "center_e": {"type": "number", "description": "Mittelpunkt Ost-Koordinate in Metern (ENU)"},
                    "center_n": {"type": "number", "description": "Mittelpunkt Nord-Koordinate in Metern (ENU)"},
                    "width_m": {"type": "number", "description": "Laenge entlang der Fassade in Metern (3..70 m)"},
                    "depth_m": {"type": "number", "description": "Bautiefe senkrecht hinter der Fassade in Metern (2.5..24 m)"},
                    "height_m": {"type": "number", "description": "Gebaeudehoehe in Metern (2.5..30 m)"},
                    "yaw_deg": {"type": "number", "description": "Winkel der Fassade gegen Ost (+E) in Grad (-90..90)"},
                },
                "required": ["label", "kind", "center_e", "center_n", "width_m", "depth_m", "height_m", "yaw_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_landmark",
            "description": "Platziert einen markanten 3D-Koerper (Baum, Riesenrad, Absperrung) an gemessener Position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Kurzer Name (z. B. WEIHNACHTSBAUM, RIESENRAD, ABSPERRUNG)"},
                    "kind": {"type": "string", "enum": ["tree", "ferris_wheel", "barrier"], "description": "Landmark-Typ"},
                    "center_e": {"type": "number", "description": "Ost-Koordinate in Metern"},
                    "center_n": {"type": "number", "description": "Nord-Koordinate in Metern"},
                    "diameter_m": {"type": "number", "description": "Durchmesser / Breite in Metern (1.2..24 m)"},
                    "height_m": {"type": "number", "description": "Hoehe in Metern (1.2..32 m)"},
                    "yaw_deg": {"type": "number", "description": "Ausrichtung in Grad (-90..90)"},
                },
                "required": ["label", "kind", "center_e", "center_n", "diameter_m", "height_m"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_scene",
            "description": "Beendet die 3D-Rekonstruktion und gibt eine kurze deutsche Zusammenfassung aus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Kurze deutsche Zusammenfassung der rekonstruierten 3D-Strukturen"},
                },
                "required": ["summary"],
            },
        },
    },
]


SYSTEM_PROMPT = """Du bist der 3D-Szenen-Architekt von Augustus Aerial.
Deine Aufgabe: Aus gemessenen 3D-Fassaden-Segmenten (Depth Anything V2 + SegFormer + 2D-RANSAC) eine saubere, architektonisch realistische 3D-Umgebungskarte aus rotierten 3D-Koerpern bauen.

STRENGE REGELN:
1. NUR GEMESSENE STRUKTUREN VERANKERN: Erfinde KEINE Gebaeude an Orten ohne Messung! Jedes platzierte Objekt muss direkt auf den gemessenen Segmenten in `measured_structures` basieren.
2. SCHRAEGE FASSADEN ERHALTEN: Behalte den echten Winkel `yaw_deg` jedes Gebaeudefluegels bei! Wenn mehrere Segmente unterschiedliche Winkel haben (z. B. -22° links, +18° rechts), platziere sie als getrennte schraege Gebaeude. Nur direkt benachbarte Segmente mit sehr aehnlichem Winkel (|Δyaw| < 10°) duerfen zu einem Fluegel verschmolzen werden.
3. REALISTISCHE BAUTIEFE WEG VON DER KAMERA: Die Kamera sieht nur die Vorderseite (`facade_start_enu` -> `facade_end_enu`). Behalte die Vorderseite an der gemessenen Linie und extrudiere die Bautiefe (`depth_m`: 11..18 m fuer grosse Gebaeude, 3.2..5.0 m fuer Marktbuden) WEG von der Kamera (`camera_en`), damit KEIN Gebaeude in die Menschenmenge (`crowd`) hineinragt!
4. RAUSCHEN ENTFERNEN: Ignoriere winzige Artefakte (`voxels <= 2`), wenn sie isoliert im freien Raum schweben.
5. Nutze mehrere parallele `place_angled_building` / `place_landmark` Tool-Aufrufe in EINER Antwort und schliesse mit `finalize_scene` ab. Keine Emojis!"""


class SceneReconstructor3D:
    """DeepSeek Tool-Calling 3D-Szenen-Rekonstruktion fuer `UnifiedMap3D`."""

    def __init__(self, model: Optional[str] = None) -> None:
        # Fuer paralleles Tool-Calling explizit deepseek-chat verwenden (schnell & strikte Tool-Calls)
        self.model = model or os.getenv("DEEPSEEK_3D_MODEL", "deepseek-chat")
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self._client: Optional[OpenAI] = (
            OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=35.0)
            if api_key
            else None
        )

    @property
    def api_available(self) -> bool:
        return self._client is not None

    @staticmethod
    def _sanitize_label(raw: str, fallback: str) -> str:
        cleaned = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(raw or fallback).upper())
        cleaned = cleaned.strip("_")[:24]
        return cleaned or fallback

    def _validate_and_add_block(
        self,
        out_blocks: List[List[Any]],
        tool_name: str,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(args, dict) or "center_e" not in args or "center_n" not in args:
            return {"ok": False, "error": "Ungueltige oder unvollstaendige Tool-Argumente (ignoriert)."}
        idx = len(out_blocks)
        if tool_name == "place_angled_building":
            kind = str(args.get("kind") or "building").lower()
            if kind not in ("building", "stall", "stage"):
                kind = "building"
            label = self._sanitize_label(args.get("label", f"{kind}_{idx:02d}"), f"{kind}_{idx:02d}")
            ce = float(max(-120.0, min(120.0, float(args.get("center_e", 0.0)))))
            cn = float(max(-120.0, min(120.0, float(args.get("center_n", 0.0)))))
            w = float(max(2.0, min(75.0, float(args.get("width_m", 10.0)))))
            d = float(max(2.0, min(28.0, float(args.get("depth_m", 12.0 if kind == "building" else 4.0)))))
            h = float(max(2.2, min(32.0, float(args.get("height_m", 12.0 if kind == "building" else 3.2)))))
            yaw = float(args.get("yaw_deg", 0.0))
            while yaw > 90.0:
                yaw -= 180.0
            while yaw < -90.0:
                yaw += 180.0
            out_blocks.append([label, kind, round(ce, 2), round(cn, 2), 0.0, round(w, 2), round(d, 2), round(h, 2), round(yaw, 1)])
            return {"ok": True, "id": label, "kind": kind}

        if tool_name == "place_landmark":
            kind = str(args.get("kind") or "tree").lower()
            if kind not in ("tree", "ferris_wheel", "barrier"):
                kind = "tree"
            label = self._sanitize_label(args.get("label", f"{kind}_{idx:02d}"), f"{kind}_{idx:02d}")
            ce = float(max(-120.0, min(120.0, float(args.get("center_e", 0.0)))))
            cn = float(max(-120.0, min(120.0, float(args.get("center_n", 0.0)))))
            diam = float(max(1.2, min(26.0, float(args.get("diameter_m", 5.0)))))
            h = float(max(1.2, min(35.0, float(args.get("height_m", 10.0)))))
            yaw = float(args.get("yaw_deg", 0.0))
            l_dim = round(diam * 0.28, 2) if kind == "ferris_wheel" else round(diam, 2)
            out_blocks.append([label, kind, round(ce, 2), round(cn, 2), 0.0, round(diam, 2), l_dim, round(h, 2), round(yaw, 1)])
            return {"ok": True, "id": label, "kind": kind}

        return {"ok": False, "error": f"Unbekanntes Tool: {tool_name}"}

    def reconstruct(
        self,
        unified_map: Any,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fuehrt die 2-Stufen-3D-Rekonstruktion aus:
          1. Extrahiert gemessene schraege Fassaden aus `unified_map`
          2. Laesst DeepSeek per Tool-Calling saubere 3D-Koerper bauen
          3. Schreibt Ergebnis direkt in `unified_map`
        """
        t0 = time.perf_counter()
        geo_summary = unified_map.export_geometry_summary_for_ai()
        if extra_context:
            geo_summary["scene_hints"] = extra_context

        measured = geo_summary.get("measured_structures") or []
        if not measured:
            return {
                "ok": False,
                "error": "Noch keine gemessenen 3D-Strukturen vorhanden. Bitte erst einige Frames laufen lassen.",
            }

        # Fallback wenn kein DeepSeek-API-Key gesetzt ist
        if self._client is None:
            unified_map.set_geometry_mode(True)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "mode": "geometric_fallback",
                "model": "ransac_local",
                "summary": f"Kein DEEPSEEK_API_KEY gefunden — lokale RANSAC-Fassaden-Geometrie aktiv ({len(measured)} Strukturen).",
                "blocks_count": len(measured),
                "elapsed_ms": dt_ms,
                "rev": unified_map._static_rev,
            }

        user_prompt = (
            "Hier ist die gemessene 3D-Geometrie der aktuellen Szene (ENU-Koordinaten in Metern, Kamera bei camera_en):\n"
            + json.dumps(geo_summary, ensure_ascii=False, separators=(",", ":"))
            + "\n\nRekonstruiere daraus jetzt saubere, schraege 3D-Gebaeudekoerper, Buden und Landmarks per Tool-Calling "
            "und beende mit `finalize_scene`."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        reconstructed_blocks: List[List[Any]] = []
        summary_text = ""
        tool_calls_total = 0

        try:
            for step in range(3):
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="required" if (step == 0 and not reconstructed_blocks) else "auto",
                    temperature=0.15,
                    max_tokens=1600,
                )
                msg = resp.choices[0].message
                tcalls = getattr(msg, "tool_calls", None) or []

                assistant_entry: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
                if tcalls:
                    assistant_entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in tcalls
                    ]
                messages.append(assistant_entry)

                if not tcalls:
                    if not summary_text and msg.content:
                        summary_text = str(msg.content).strip()[:280]
                    break

                finished = False
                for tc in tcalls:
                    tool_calls_total += 1
                    fn_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        args = {}
                    if fn_name == "finalize_scene":
                        summary_text = str(args.get("summary") or "3D-Rekonstruktion abgeschlossen.").strip()
                        res_obj = {"ok": True, "blocks_placed": len(reconstructed_blocks)}
                        finished = True
                    else:
                        res_obj = self._validate_and_add_block(reconstructed_blocks, fn_name, args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(res_obj, ensure_ascii=False),
                    })
                if finished:
                    break
        except Exception as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            unified_map.set_geometry_mode(True)
            return {
                "ok": False,
                "error": f"DeepSeek API Fehler: {exc}",
                "fallback": "ransac_local",
                "elapsed_ms": dt_ms,
            }

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not reconstructed_blocks:
            return {
                "ok": False,
                "error": "DeepSeek hat keine 3D-Strukturen platziert (lokale RANSAC-Geometrie bleibt aktiv).",
                "elapsed_ms": dt_ms,
            }

        meta = {
            "model": self.model,
            "summary": summary_text or f"{len(reconstructed_blocks)} schraege 3D-Strukturen rekonstruiert.",
            "blocks_count": len(reconstructed_blocks),
            "measured_input": len(measured),
            "tool_calls": tool_calls_total,
            "elapsed_ms": dt_ms,
            "ts": round(time.time(), 1),
        }
        apply_res = unified_map.apply_ai_reconstructed_blocks(reconstructed_blocks, meta=meta)
        return {
            "ok": True,
            "mode": "deepseek_tool_calling",
            "model": self.model,
            "summary": meta["summary"],
            "blocks_count": apply_res["blocks"],
            "rev": apply_res["rev"],
            "tool_calls": tool_calls_total,
            "elapsed_ms": dt_ms,
            "blocks": reconstructed_blocks,
        }
