import math


def run(ctx, params):
    alt_m = float(params.get("alt_m", 18.0))
    radius_m = float(params.get("radius_m", 12.0))
    sectors = int(params.get("sectors", 8))
    gimbal = float(params.get("gimbal_pitch", -42.0))
    photos = bool(params.get("photos", True))

    if sectors < 3:
        sectors = 3

    ctx.ensure_airborne(alt_m)
    ctx.set_altitude(alt_m)
    ctx.set_gimbal(gimbal)

    step_deg = 360.0 / sectors
    side_m = 2.0 * radius_m * math.sin(math.pi / sectors)
    side_m = max(0.2, min(20.0, side_m))

    done = 0
    for _ in range(sectors):
        if ctx.is_stopped():
            break
        ctx.turn(step_deg)
        ctx.move_forward(side_m)
        if photos:
            ctx.take_photo()
        done += 1
        ctx.log("Orbit-Sektor %d/%d" % (done, sectors))

    ctx.set_gimbal(gimbal)
    summary = "Orbit: %d/%d Sektoren, Radius %.1fm, Hoehe %.1fm" % (done, sectors, radius_m, alt_m)
    return {"ok": done == sectors, "summary": summary}