import math


def run(ctx, params):
    meters = float(params.get("meters", 10.0))
    step = 0.8
    done = 0.0
    steps = int(math.ceil(meters / step))
    for i in range(steps):
        if ctx.is_stopped():
            break
        tel = ctx.get_telemetry()
        if tel.get("front_dist_m") is not None and tel.get("front_dist_m") < 4.0:
            ctx.hover()
            return {"ok": False,
                    "summary": "Stopp nach %.1fm: Hindernis nur %.1fm voraus." % (done, tel.get("front_dist_m"))}
        ctx.move_forward(step)
        done += step
        ctx.log("geradeaus %.1f/%.1f m" % (done, meters))
    ctx.hover()
    return {"ok": True, "summary": "%.1f m geradeaus geflogen, jetzt Schwebeflug." % done}
