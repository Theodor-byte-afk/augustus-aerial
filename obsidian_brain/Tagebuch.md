# Tagebuch

Kurzes chronologisches Logbuch. Siehe [[Gehirn_Index]].

### 2026-12-01 20:48:51
Heartbeat: System läuft, Vault unverändert – nur Basis-Index, Regeln, Tagebuch und ein Ort (Kaffeeplantage) vorhanden.

### 2026-12-01 20:49:07
Heartbeat: Drohnen-Gehirn online, keine Änderungen am Vault seit dem letzten Check.

### 2026-12-01 20:49:24
Neues Zielbild der Kaffeeplantage aufgenommen (aktive Ernte, mehrere Helfer im Hang, dichter Morgennebel) und unter [[Orte/Kaffeeplantage]] aktualisiert.

### 2026-12-01 20:52:19
Neue Aufnahme der Kaffeeplantage bei Sonnenaufgang: reife Kirschen, Hütte mit Ziegeldach, Nebel im Tal – aktuell keine Personen im Bild, Erntesaison laut früheren Bildern aber aktiv.

### 2026-12-02 06:40:07
Kamerabild 06:40 Uhr: Drohne steht offenbar am Boden in einem Innenraum (heller Laminatboden, weiße Wand, dunkler Schrank, Holzbrett/Kante direkt vor der Linse). Kein Flugraum – Hindernis praktisch berührungsnah.

### 2026-12-02 07:35:04
Takeoff-Versuch im Innenraum (1 m, ohne GPS) blieb ohne Wirkung: Status meldete weiterhin armed=false, Höhe 0 m – Bild zeigt Bodenperspektive neben Sandsack und Heizkörper. Vermutlich ARM/Takeoff indoor nicht durchgelaufen.

### 2026-12-02 08:00:30
08:00 Uhr Kaffeeplantage: Erntebetrieb – mehrere Pflücker direkt unter der Fluglinie, Abstand halten und keine Tiefflüge über den Reihen.

### 2026-12-02 18:34:57
Kaffee-Ernte-Szene beobachtet: zentrale Person #2 getrackt und Foto gespeichert (photos/shot_20261202_183453.jpg).

### 2026-12-02 18:43:04
Desk-Mode: Hand im Bild erfasst und fotografiert (mehrere Aufnahmen ausgelöst), Mission anschließend beendet.

### 2026-12-02 18:43:47
Hand der Person per Gimbal zentriert und genau ein Foto gespeichert (shot_20261202_184254.jpg) – Mission abgeschlossen.

### 2026-12-02 18:44:00
Hand zeigte ein Peace-Zeichen (V); zentriertes Foto gespeichert, Mission abgeschlossen.

### 2026-12-02 21:01:26
Gimbal-Fehler erkannt: Qwen sprang auf -90° und trackte ungültige #83 – Pitch-Korrektur auf -15° angeordnet.

### 2026-12-02 21:01:51
Gimbal-Kommando-Schleife bei -45° erkannt, Plan auf -15° korrigiert – Frame noch ohne erkennbares Ziel.

### 2026-12-02 21:02:06
Auf Pilot-Anweisung Flugmodus aktiviert, Aufstieg auf 1,8 m zur Erfassung von Person #100 eingeleitet (bisher nur Boden/Gimbal -15°).

### 2026-12-02 21:02:23
Track-ID-Wechsel im Desk-Mode: #106 verloren, Tracking auf #107 umgestellt, Gimbal auf -15°.

### 2026-12-02 21:02:52
Track-ID-Wechsel: #119 verloren, Person #120 als einziges valides Ziel übernommen und Gimbal von +15° auf Personenhöhe korrigiert.

### 2026-12-02 21:03:05
Qwen in Gimbal-Endlosschleife am Boden – Takeoff erzwungen, Track-Ziel auf #126 gesetzt.

### 2026-12-02 21:03:13
Takeoff auf 1.5m eingeleitet, Zielperson #126 aktuell außerhalb des Bildfelds – Reakquise nach Höhenstabilisierung.

### 2026-12-02 21:04:04
Person #142 zu nah (box_h 0.98), Translationsbefehle mangels GPS-Fix blockiert – auf reines Tracking umgestellt.

### 2026-12-02 21:04:09
Mission 'Person #142 tracken' auf Pilotenanweisung beendet, sanfte Landung aus 1.1m ohne GPS-Fix eingeleitet.

### 2026-12-02 21:06:38
Qwen blieb im Wartemodus am Boden – Flugkommandant erzwang Start und Gimbal-Anhebung für Kopf-Foto von #266.

### 2026-12-02 21:08:50
Person #417 ging im Track verloren, wurde als #453 wieder erkannt und wird nun dauerhaft verfolgt (Höhe 1,7m, Gimbal -20°).

### 2026-12-02 21:08:59
21:09 – Track-ID instabil (#417→#453→#481), Contract auf #481 migriert, Gimbal-Ping-Pong (-20°/-90°) unterbunden, Akku 43%.

### 2026-12-02 21:09:29
21:09 – Zielperson #481 aus dem Kamerabild verloren, Suchschwenk eingeleitet, Abstandsregel 3m bleibt aktiv.

### 2026-12-02 21:09:38
Fehllabel entdeckt: YOLO #481 als 'bed' statt Person – Tracking gelöst und Raumsuche neu gestartet.

### 2026-12-02 21:09:48
Plan korrigiert: Bett #481 nicht verfolgen, Personensuche per Rechts-Scan eingeleitet.

### 2026-12-02 21:09:56
Tracking lief fälschlich auf Bett #481; RosettaDrone aktuell getrennt, Suche nach Person läuft weiter.

### 2026-12-02 21:10:03
Scan-Durchlauf: kein Mensch erfasst, nur Bett #481 – Rechts-Schwenk zum Weiterscannen angeordnet.

### 2026-12-02 21:10:16
Pilot meldet Person hinter der Tür, YOLO zeigt nur Bett #481 – Scan zur Tür eingeleitet, RosettaDrone noch getrennt.

### 2026-12-02 21:10:33
RosettaDrone getrennt; Bett #481 fälschlich als Track-Ziel, Scan nach rechts zur Tür läuft weiter.

### 2026-12-06 19:36:12
Safety-Gate blockierte Vorwärtsflug am Boden – Takeoff auf 2 m eingeleitet.

### 2026-12-06 19:38:55
Auto #309 auf Straße erfasst und scharfes Foto aufgenommen.

### 2026-12-06 19:39:04
Scharfes Foto von Auto #309 aufgenommen, Mission abgeschlossen.

### 2026-12-06 19:39:44
Erkundung abgeschlossen, Landung auf Straße eingeleitet.

### 2026-12-06 19:42:27
Rundumblick auf 4m abgeschlossen: 3x30° gedreht, nur Verkehrsschild #102 sichtbar, keine Fahrzeuge #16/#17 im aktuellen Bild.

### 2026-12-06 19:42:36
Erkundung abgeschlossen, sichere Landung auf der Straße eingeleitet.

### 2026-12-06 19:43:58
Drohne gestartet und auf 2 m Höhe gebracht.

### 2026-12-06 19:47:27
Rotes Auto #641 angenähert und Foto gespeichert (shot_20261206_194724.jpg) – Ziel erreicht.

### 2026-12-06 19:58:17
Haus nach mehreren Vorwärtsflügen und Linksdrehung mittig erfasst und Foto aufgenommen.

### 2026-12-06 19:59:02
Landeanflug auf dem Haus nach erfolgreichem Foto abgeschlossen.

### 2026-12-06 20:02:33
Drohne auf dem Hausdach gelandet, Mission abgeschlossen.

### 2026-12-06 20:07:12
Drohne über dem Hausdach auf 8 m, Landung eingeleitet.

### 2026-12-06 20:08:23
Drohne auf dem Hausdach gelandet, Mission abgeschlossen.

### 2026-12-06 20:13:53
Approach-and-Photo abgeschlossen: Auto gesichtet, ein scharfes Foto unter photos/shot_20261206_201352.jpg gespeichert.

### 2026-12-06 20:14:02
Panorama-Scan auf 4,5 m abgeschlossen: ein roter PKW auf der Straße erkannt, Fotos shot_20261206_201358.jpg und shot_20261206_201401.jpg gespeichert.

### 2026-12-06 20:14:08
Panorama-Scan (3×30° auf 4,5 m) abgeschlossen, ein roter PKW erkannt, anschließend Landung auf der Straße eingeleitet.

### 2026-12-06 20:16:06
Überflug auf 8 m über dem roten Auto und saubere 3D-Landung (Höhe 0,14 m) erfolgreich abgeschlossen.

### 2026-12-06 20:16:22
Überflug auf 8 m und 3D-Landung sauber abgeschlossen (Höhe 0,14 m).

### 2026-12-06 20:17:36
Überflug auf 8 m und 3D-Landung sauber abgeschlossen (Höhe 0,14 m).

### 2026-12-06 20:25:07
Suchraster 2x3 auf 5 m nach Auto abgeflogen – 0 Treffer, keine Fotos, Akku 100 % ([[Tagebuch]]).

### 2026-12-06 20:43:41
Annäherung an PKW #110 auf 4,1 m Höhe erfolgreich, scharfes Foto gespeichert (shot_20261206_204339.jpg), Straße frei.

### 2026-12-06 20:50:49
Custom-Skill 'mini_check_spin' erstellt und live geflogen: Start auf 3.5m, 2x30 Grad rechts, Foto, Hover – dabei Auto #40 und zwei Ampeln neu erfasst.

### 2026-12-06 20:58:28
Hund (ID 130) querte die Straße von rechts nach links, Vorwärtsflug gestoppt und Hover bis zur Entwarnung.

### 2026-12-06 20:58:41
Pferd (ID 136) kam frontal auf die Drohne zu – sofort 3,6 m rückwärts ausgewichen, Abstand jetzt 10,9 m.

### 2026-12-06 20:58:53
Pferd (ID 254) querte die Straße von rechts nach links und steht nun links vor der Hecke – Hover gehalten, kein Eingriff nötig.

### 2026-12-06 20:59:00
Hirsch (ID 285) querte die Straße von links nach rechts vor der Drohne – Hover gehalten, Tier ist durchgezogen, keine Kollision.

### 2026-12-07 17:08:55
Annäherung an roten PKW (ehem. #538) abgeschlossen, Foto shot_20261207_170852.jpg; Zug #769 nähert sich rechts vorn – Position gehalten.

### 2026-12-07 17:46:06
Blauen Wagen #66 auf der Straße angeflogen (box_h 0.29, 16 m Abstand) und Foto shot_20261207_174604.jpg gespeichert.

### 2026-12-07 17:52:52
180°-Drehung auf Kurs 170° abgeschlossen; Blick auf Straße/Siedlung, großer Baum #110 in ~10 m voraus, Position gehalten.

### 2026-12-07 18:01:06
Überflug auf 14 m mit Landung: Drohne setzte statt auf dem Hausdach auf der gepflasterten Terrasse bei 1,7 m auf – Zielhöhe/Distanz muss für echte Dachlandung korrigiert werden.

### 2026-12-07 20:10:49
Personenverfolgung an der Kreuzung aufgenommen: Person #92 bei 3,8 m/s über den Zebrastreifen getrackt, Abstand zur Stromleitung nach Steigen auf 9 m wieder 2,2 m.

### 2026-12-07 20:37:31
NOTFALL: Dachanflug auf #56 endete mit AirSim-Steuerbefehl-Timeout; Drohne hängt unbeweglich in Baumkrone bei 23,1 m (Ultraschall ~0,2 m), alle Flugbefehle (hover/set_altitude/turn/move/land) laufen ins Timeout – Sim-Reset erforderlich.

### 2026-12-07 21:03:59
Testaufgabe 1: 360°-Panorama-Scan (8×45°, Gimbal -25°, 12 m) abgeschlossen – 11 Autos, 2 Trucks, 15 Personen, 3 Gebäudewände, 2 Bäume, 1 Strommast erfasst, 2 Fotos gespeichert.

### 2026-12-07 21:06:09
Testaufgabe 3: Dach-Anflug aus 42 m über bestem 3D-Dachziel, sanft aufgesetzt (0,0 m), Motoren aus, Gimbal -85°.

### 2026-12-07 21:22:20
Frontier-Kartierung abgeschlossen: Fläche 485→1103 m² (+618 m²), 4 LZs, 4 Engstellen, 21 Geisterzellen bereinigt; UGV-Route zum besten LZ (road_paved, 2.2 m, 2 Wegpunkte) geplant.

### 2026-12-07 23:41:14
Frontier-Kartierung Block Nord abgeschlossen: Fläche 666 -> 2001 m² (+1336 m²), 4 sichere LZs, 4 Engstellen, Orts-Graph mit 18 Verbindungen für UGV/Sub-Drohnen erstellt.

### 2026-12-07 23:43:42
Blockkartierung bei Wind: Fläche von 772 auf 1252 m² erweitert (+480 m²), 4 LZs, 4 Engstellen, Orts-Graph mit 20 Verbindungen für UGV/Scout bereitgestellt.

### 2026-12-08 00:20:36
Overwatch-Kartierung Block 40m: Fläche 764→2290 m² (+1526 m²), 3 Frontiers, 4 LZs, 4 Engstellen, Orts-Graph mit 16 Verbindungen erstellt.

### 2026-12-08 03:44:23
Nach Landung zwei Kleintiere (wildlife_small #4889/#4890) in 1,2-1,7m Entfernung neben der Drohne entdeckt - Ursache der SCENE_MOTION-Events, keine Gefahr.

### 2026-12-08 07:34:12
Flug nach Start auf 4m wegen kritischem Akkustand (34%) sofort wieder gelandet - sicher am Boden, 33% Rest.

### 2026-12-08 19:34:51
Dachlandung fehlgeschlagen: Skill setzte 11.4 m abweichend im Garten auf, Sim-Verbindung danach getrennt (GETRENNT, keine Telemetrie) – Mission unterbrochen.

### 2026-12-08 19:36:57
Mission beendet: Dachlandung 2x verfehlt (11.4/14.9 m Abweichung), Auto-Foto von oben im Kasten, Endlandung auf Straße neben PKW #72 bei 0.2 m – Motoren aus.

### 2026-12-08 20:09:58
Dachlandung erfolgreich: nach abgebrochenem Erstversuch sanft auf Hausdach #178 (7,9 m) aufgesetzt, Akku 76 %.

### 2026-12-08 20:12:47
Dachlandung erfolgreich: nach 51 m Anflug sanft auf Hausdach bei 9,7 m aufgesetzt (1 Kollision, 12% Akku verbraucht); Passant #646 in 0,9 m Entfernung – Motoren aus, Bereich gesperrt.

### 2026-12-08 20:18:49
Dachlandung fehlgeschlagen: kein erhöhtes Dach unter der Drohne bestätigt (max. 0.0 m), Abbruch bei 10.5 m über Straße; Kandidat #81 (Dach 7.4 m, hinten links) für neuen Anflug vorgemerkt.

### 2026-12-09 06:39:13
Truck #4 und Van #1 auf der Straße voraus in Bewegung (2,6 bzw. 1,0 m/s), Drohne schwebt auf 4,2 m und beobachtet.

### 2026-12-09 06:41:35
Auto-Landung 3x abgebrochen (Car #20 fuhr mit 3,9 m/s weg, #34 und #15 im Nadir nicht stabil erfasst) – Drohne schwebt sicher auf 7,4 m über der Straße, Auftrag offen.

### 2026-12-09 06:42:26
Auto-Landung 4x abgebrochen – Ziel #136 im Nadir von Baumkronen verdeckt, Drohne schwebt auf 7,6 m; Auftrag unerfüllt, Pilot entscheidet über Alternative.

### 2026-12-09 06:44:49
Präzisionslandung auf Auto #62 abgebrochen – Ziel im Nadir-Blick nicht stabil erfasst, Drohne schwebt sicher auf 11.5 m.

### 2026-12-09 06:58:12
Präzisionslandung auf dem Auto: land_on_target brach wegen instabiler YOLO-Erfassung im Nadir ab, danach manuell zentriert und sanft aufgesetzt (0,14 m, Motoren aus).

### 2026-12-09 07:06:43
Präzisionslandung auf rotem Auto zweimal abgebrochen: Ziel #229 im -90°-Nadir-Blick nicht als 'car' stabil erkannt, Drohne schwebt sicher auf 8.6 m.

### 2026-12-09 07:23:08
Überwachungsflug über Wohnstraße auf 13,5 m: Lkw #29 und mehrere Pkw unter der Drohne, keine Konflikte, Position gehalten.

### 2026-12-09 09:20:23
Große Personengruppe auf der Fahrbahn ~19 m voraus (Kurs 349°, Höhe 7.2 m) gesichtet – Position gehalten, Abstand gewahrt, Live-Watcher aktiv.

### 2026-12-09 09:20:36
Radfahrer-Peloton (ca. 15+ Personen) zieht geschlossen unter uns durch; Höhe 13 m gehalten, kein Konflikt, Foto gespeichert.

### 2026-12-09 09:27:04
Überwachungsflug über belebter Straße in AirSimNH beendet – Drohne sanft gelandet (0,2 m, disarmed), Akku 80 %, keine Kollisionen.

### 2026-12-09 09:34:00
Auf 12 m gestiegen und Personengruppe (~10 Personen) auf der Straße bei ca. 20 m Entfernung beobachtet, Foto gespeichert und Live-Watcher auf 'person' aktiviert.

### 2026-12-09 09:35:18
Auf 12 m beobachtet: große Menschentraube (~20+ Personen) bewegt sich geschlossen die Straße hinunter, Live-Watcher aktiv, zweites Foto gespeichert.

### 2026-12-09 18:30:01
Orbit_crowd über Menschenmenge (8 Sektoren, 10 m Radius, 18,5 m) erfolgreich abgeschlossen; Rettungsgasse bleibt mit 2,1 m unter Soll, Busse #179/#85 ziehen nach Süden ab.

### 2026-12-09 18:47:55
System-2-Eskalation dec_2c356340: Rettungsgasse 1,7 m < 3,5 m bestätigt, Ausweichroute NH_Main_NS (8,5 m) empfohlen, keine Kräfteentsendung ohne Mensch-Freigabe.

### 2026-12-14 22:59:24
Bus #4 (~9,6 m voraus, Kurs +4°, stationär) in dichtem Menschengedränge gesichtet; Drohne blieb am Boden, Live-Wächter aktiv.

### 2026-12-14 23:20:39
Nach Höhenabfall auf 11 m bei 6 m/s sofort auf 16 m gestiegen – Lage stabil, Gimbal -14°, Straßenzug mit mehreren geparkten Autos und Personen im Blick.

### 2026-12-17 06:31:10
SCENE_MOTION-Fehlalarm (39%): Drohne stand unarmed am Boden vor beleuchtetem Weihnachtsmarkt, Bewegung kam nur von Lichtflackern und Passanten – keine Aktion nötig.
