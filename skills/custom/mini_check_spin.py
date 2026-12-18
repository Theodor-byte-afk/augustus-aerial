def run(ctx, params):
    alt_m = float(params.get("alt_m", 3.5))
    if alt_m < 1.5:
        alt_m = 1.5
    if alt_m > 12.0:
        alt_m = 12.0

    ctx.log("mini_check_spin: Start auf %.1fm" % alt_m)
    ctx.ensure_airborne(alt_m)
    ctx.set_altitude(alt_m)

    for i in range(2):
        if ctx.is_stopped():
            return {"ok": False, "summary": "mini_check_spin abgebrochen vor Drehung %d" % (i + 1)}
        ctx.turn(30)
        ctx.log("Drehung %d/2 rechts 30 Grad" % (i + 1))

    ctx.take_photo()
    ctx.hover()

    tele = ctx.get_telemetry() or {}
    alt = tele.get("alt_m", alt_m)
    hdg = tele.get("hdg_deg", None)
    return {
        "ok": True,
        "summary": "Check-Spin fertig: 2x30 Grad rechts, Foto gespart, Hover auf %.1fm (Kurs %s Grad)" % (alt, hdg),
    }
