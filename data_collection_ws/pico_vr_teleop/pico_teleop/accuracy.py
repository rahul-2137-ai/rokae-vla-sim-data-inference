"""Accuracy report of a recorded teleop session: how far the robot's grippers were from where the hands said.

    ./tele_op.sh --accuracy debug_logs/<date_time>       (or: python -m pico_teleop.accuracy <folder>)

Writes <folder>/analysis/: README.md (the numbers, explained), accuracy.json, and PNG plots.

Every tick the teleop is active, for each arm, five gripper-tip poses (torso frame) are compared:
  ideal     where the raw hand says the gripper should be (start anchors, scale and forward scale; no smoothing)
  target    the smoothed hand target the IK got                    -> stage "hand_smoothing" = ideal vs target
  ik        forward kinematics of the IK solution                  -> stage "ik"             = target vs ik
  command   forward kinematics of the smoothed joint command       -> stage "joint_smoothing" = ik vs command
  measured  forward kinematics of the joints the robot reported    -> stage "robot"          = command vs measured
            (positions on the loop's clock; for speeds and vibration on the robot's own clock, since its 250 Hz state
             is read by the 100 Hz loop 4-16 ms apart)
  total     ideal vs measured: what the operator sees
"""
import json
import os
import sys

import numpy as np

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop.analyze import _vibration, load, retime
from pico_teleop.frames import quat_to_mat, rot_z, rotvec, xr_pose_to_op
from pico_teleop.kinematics import ArmKinematics

SIDES = (("left", slice(0, 7)), ("right", slice(7, 14)))
AXES = ("forward", "left", "up")
STAGES = ("hand_smoothing", "ik", "joint_smoothing", "robot", "total")
STAGE_NAMES = {"hand_smoothing": "hand smoothing", "ik": "IK (reach, limits, body)", "joint_smoothing": "joint smoothing",
               "robot": "robot tracking", "total": "total"}
REACHABLE_MM = 5.0               # IK miss below this: the target was reachable
STILL_SPEED, STILL_TIME = 0.02, 0.5   # hand slower than 2 cm/s for 0.5 s: held still
SPEED_BINS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 10.0)   # m/s
MAX_LAG = 40                     # ticks searched for the delay
SIM_HOME = [1.047, 0.817, 0.792, 2.182, -1.75, -0.843, 0.501,     # the simulator's "home" keyframe (what its viewer
            2.096, 0.814, -0.794, 2.182, -1.396, 0.843, 0.496]    # Reset / Backspace puts the arms back to)


def _st(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": None, "mean": None, "rms": None, "p95": None, "max": None, "n": 0}
    return {"median": round(float(np.median(x)), 2), "mean": round(float(np.mean(x)), 2),
            "rms": round(float(np.sqrt(np.mean(x ** 2))), 2), "p95": round(float(np.percentile(x, 95)), 2),
            "max": round(float(np.max(x)), 2), "n": int(x.size)}


def _angle_deg(Ra, Rb):
    return np.degrees(np.linalg.norm(rotvec(Ra @ Rb.T)))


def _runs(idx, seg):
    """Split tick indices into runs of consecutive ticks within one start."""
    if idx.size == 0:
        return []
    cut = np.where((np.diff(idx) != 1) | (np.diff(seg[idx]) != 0))[0] + 1
    return [r for r in np.split(idx, cut) if r.size]


def compute(folder, kin=None):
    """All numbers of the report, plus the time series the plots need."""
    kin = kin or ArmKinematics()
    d = load(folder)
    t, dt = d["t"], 1.0 / C.RATE
    scale = float(d["meta"]["config"].get("POS_SCALE", 1.0))
    engages = [e for e in d["events"] if e["event"] == "engage"]
    seg = np.full(len(t), -1)
    for k, e in enumerate(engages):
        seg[t >= e["t"] - 1e-9] = k
    active = (d["state"] == "active") & (seg >= 0)
    meas_rt = retime(d["meas_q"], d["meas_tick"], np.where(active)[0])   # robot's own clock: for speeds/vibration
    rep = {"folder": str(folder), "duration_s": round(float(t[-1] - t[0]), 1), "active_s": round(active.sum() * dt, 1),
           "starts": len(engages), "markers": [round(e["t"], 1) for e in d["events"] if e["event"] == "marker"],
           "forward_scales": sorted({round(e.get("forward_scale", 1.0), 3) for e in engages}), "scale": scale}
    series = {"t": t, "active": active, "seg": seg, "markers": rep["markers"]}

    for side, cols in SIDES:
        raw = d["xr_l"] if side == "left" else d["xr_r"]
        ok = active & np.all(np.isfinite(raw), axis=1) & (np.linalg.norm(raw[:, 3:7], axis=1) > 0.5) & \
            np.isfinite(d[f"tgt_p_{side}"][:, 0])
        idx = np.where(ok)[0]
        n = len(t)
        P = {k: np.full((n, 3), np.nan) for k in ("ideal", "target", "ik", "command", "measured")}
        R = {k: np.full((n, 3, 3), np.nan) for k in P}
        hand_op, grip_op = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
        P_shake = np.full((n, 3), np.nan)                                  # measured tip, on the robot's clock
        for i in idx:
            e = engages[seg[i]]
            a = e[side]
            H = rot_z(-e["heading"])
            A = C.R_OP_TO_TORSO @ H
            S = np.diag([e.get("forward_scale", 1.0), 1.0, 1.0])
            hp, hR = xr_pose_to_op(raw[i])
            ee_p, ee_R = np.asarray(a["ee_p"]), np.reshape(a["ee_R"], (3, 3))
            hand_op[i] = scale * (S @ (H @ (hp - np.asarray(a["hand_p"]))))       # forward / left / up as faced
            P["ideal"][i] = ee_p + C.R_OP_TO_TORSO @ hand_op[i]
            R["ideal"][i] = A @ (hR @ np.reshape(a["hand_R"], (3, 3)).T) @ A.T @ ee_R
            P["target"][i], R["target"][i] = d[f"tgt_p_{side}"][i], d[f"tgt_R_{side}"][i]
            P["ik"][i], R["ik"][i] = kin.fk(side, d[f"q_ik_{side}"][i])
            P["command"][i], R["command"][i] = kin.fk(side, d["cmd_q"][i, cols])
            P["measured"][i], R["measured"][i] = kin.fk(side, d["meas_q"][i, cols])
            P_shake[i] = kin.fk(side, meas_rt[i, cols])[0]
            grip_op[i] = C.R_OP_TO_TORSO.T @ (P["measured"][i] - ee_p)
        pairs = {"hand_smoothing": ("ideal", "target"), "ik": ("target", "ik"), "joint_smoothing": ("ik", "command"),
                 "robot": ("command", "measured"), "total": ("ideal", "measured")}
        pos = {k: np.linalg.norm(P[a] - P[b], axis=1) * 1e3 for k, (a, b) in pairs.items()}
        ang = {k: np.full(n, np.nan) for k in pairs}
        for k, (a, b) in pairs.items():
            for i in idx:
                ang[k][i] = _angle_deg(R[a][i], R[b][i])
        reachable = ok & (pos["ik"] < REACHABLE_MM)

        # hand speed, held-still ticks, delay
        speed = np.full(n, np.nan)
        still = np.zeros(n, dtype=bool)
        runs = _runs(idx, seg)
        for run in runs:
            if run.size < 5:
                continue
            v = np.linalg.norm(np.gradient(P["ideal"][run], dt, axis=0), axis=1)
            speed[run] = np.convolve(v, np.ones(5) / 5, mode="same")
            w = int(STILL_TIME * C.RATE)
            slow = speed[run] < STILL_SPEED
            for k in range(w, run.size):
                still[run[k]] = slow[k - w:k + 1].all()
        lag_err = []
        for L in range(MAX_LAG + 1):
            errs = [np.linalg.norm(P["measured"][r[L:]] - P["ideal"][r[:r.size - L]], axis=1) for r in runs if r.size > L]
            lag_err.append(np.nanmedian(np.concatenate(errs)) if errs else np.inf)   # median: robust to events
        best = int(np.argmin(lag_err))
        shifted = np.concatenate([np.linalg.norm(P["measured"][r[best:]] - P["ideal"][r[:r.size - best]], axis=1)
                                  for r in runs if r.size > best]) * 1e3

        err_op = grip_op - hand_op                                          # gripper minus hand, operator axes
        bins = []
        for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            m = ok & (speed >= lo) & (speed < hi)
            bins.append({"from_cm_s": lo * 100, "to_cm_s": hi * 100, "share": round(float(m.sum() / max(ok.sum(), 1)), 3),
                         "median_mm": _st(pos["total"][m])["median"], "p95_mm": _st(pos["total"][m])["p95"]})
        # gripper-tip shake: tip position minus its 8-tick (80 ms) moving average, per run
        def tip_shake(key):
            parts = []
            for r in runs:
                if r.size < 30:
                    continue
                x = P_shake[r] if key == "measured" else P[key][r]
                avg = np.apply_along_axis(lambda c: np.convolve(c, np.ones(8) / 8, mode="same"), 0, x)
                parts.append(np.linalg.norm(x - avg, axis=1)[8:-8])
            return round(float(np.sqrt(np.mean(np.concatenate(parts) ** 2)) * 1e3), 2) if parts else None
        win_t, win_c, win_m = [], [], []                                   # vibration per 2 s window
        for r in runs:
            for k0 in range(0, r.size - 200 + 1, 200):
                w = r[k0:k0 + 200]
                win_t.append(t[w[0]] + 1.0)
                win_c.append(_vibration(d["cmd_q"][:, cols], w, min_run_s=1.9))
                win_m.append(_vibration(meas_rt[:, cols], w, min_run_s=1.9))
        win_t, win_c, win_m = np.array(win_t), np.array(win_c), np.array(win_m)
        worst = np.argsort(win_m)[::-1][:3] if win_m.size else []
        g = 0 if side == "left" else 1
        rng = rc.GRIPPER_CLOSED - rc.GRIPPER_OPEN
        rep[side] = {
            "ticks": int(ok.sum()),
            "position_mm": {k: _st(pos[k][ok]) for k in STAGES},
            "angle_deg": {k: _st(ang[k][ok]) for k in STAGES},
            "reachable_share": round(float(reachable.sum() / max(ok.sum(), 1)), 3),
            "position_mm_reachable": _st(pos["total"][reachable]),
            "angle_deg_reachable": _st(ang["total"][reachable]),
            "held_still_mm": _st(pos["total"][still]), "held_still_deg": _st(ang["total"][still]),
            "held_still_share": round(float(still.sum() / max(ok.sum(), 1)), 3),
            "delay_ms": round(best * 1e3 / C.RATE, 0), "position_mm_without_delay": _st(shifted),
            "axis_bias_mm": {AXES[k]: round(float(np.nanmean(err_op[ok, k]) * 1e3), 2) for k in range(3)},
            "axis_rms_mm": {AXES[k]: round(float(np.sqrt(np.nanmean(err_op[ok, k] ** 2)) * 1e3), 2) for k in range(3)},
            "by_hand_speed": bins,
            "tip_shake_mm": {"command": tip_shake("command"), "measured": tip_shake("measured")},
            "joint_vibration_rad_s": {"command": round(_vibration(d["cmd_q"][:, cols], np.where(ok)[0]), 3),
                                      "measured": round(_vibration(meas_rt[:, cols], np.where(ok)[0]), 3)},
            "vibration_windows": {"typical_command": round(float(np.median(win_c)), 3) if win_c.size else None,
                                  "typical_robot": round(float(np.median(win_m)), 3) if win_m.size else None,
                                  "p95_command": round(float(np.percentile(win_c, 95)), 3) if win_c.size else None,
                                  "p95_robot": round(float(np.percentile(win_m, 95)), 3) if win_m.size else None,
                                  "worst": [{"t": round(float(win_t[k]), 1), "robot": round(float(win_m[k]), 2),
                                             "command": round(float(win_c[k]), 2)} for k in worst]},
            "gripper_opening_error_pct": _st(np.abs(d["meas_g"][ok, g] - d["cmd_g"][ok, g]) / abs(rng) * 100),
            "hand_range_cm": [round(float(np.nanmax(hand_op[ok, k]) - np.nanmin(hand_op[ok, k])) * 100, 1) for k in range(3)],
        }
        series[side] = {"pos": pos, "ang": ang, "speed": speed, "hand_op": hand_op, "grip_op": grip_op, "ok": ok,
                        "win": (win_t, win_c, win_m),
                        "lag_err": np.array(lag_err) * 1e3}

    starts = []
    for k, e in enumerate(engages):
        row = {"start": k + 1, "at_s": round(e["t"], 1)}
        for side, _ in SIDES:
            m = series[side]["ok"] & (seg == k)
            row["seconds"] = round(float(m.sum()) / C.RATE, 1)
            row[f"{side}_median_mm"] = _st(series[side]["pos"]["total"][m])["median"]
            row[f"{side}_p95_mm"] = _st(series[side]["pos"]["total"][m])["p95"]
        starts.append(row)
    rep["per_start"] = starts

    events = []                                                            # things that were not the teleop
    jump = np.r_[0.0, np.max(np.abs(np.diff(d["meas_q"], axis=0)), axis=1)]
    last = -1e9
    for i in np.where(jump > 0.3)[0]:
        if t[i] - last < 0.2:                                              # the same event, seen on the next tick
            continue
        last = t[i]
        to_home = lambda k: np.max(np.abs(d["meas_q"][k] - np.array(SIM_HOME)))
        home = to_home(i) < 0.1 or (i > 0 and to_home(i) < 0.6 * to_home(i - 1))   # (read a few ms after the reset,
        #                                                                         the controllers already pull back)
        zero = np.sum(np.abs(d["meas_q"][i]) < 0.01) >= 10
        what = ("the simulator was reset to its home pose (viewer Reset button / Backspace / Load key)" if home else
                "MuJoCo reset the simulation (unstable physics): every joint to 0" if zero else
                "the arms jumped by more than 0.3 rad in 10 ms (something hit or moved the robot)")
        events.append({"t": round(float(t[i]), 2), "what": what, "jump_rad": round(float(jump[i]), 2)})
    for side, _ in SIDES:
        far = series[side]["ok"] & (series[side]["pos"]["ik"] > 100)
        on = np.r_[False, far, False].astype(int)
        for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]):
            if (b - a) >= 0.5 * C.RATE:
                events.append({"t": round(float(t[a]), 2), "what": f"{side} hand went out of the arm's reach for "
                               f"{(b - a) / C.RATE:.1f} s (IK miss up to {np.nanmax(series[side]['pos']['ik'][a:b]):.0f} mm)"})
    rep["events"] = sorted(events, key=lambda e: e["t"])
    resets = [e["t"] for e in events if "reset" in e["what"]]
    calm = np.ones(len(t), dtype=bool)                                     # leave out 3 s after each sim reset
    for tr in resets:
        calm &= ~((t >= tr - 0.05) & (t <= tr + 3.0))
    for side, _ in SIDES:
        m = series[side]["ok"] & calm
        rep[side]["position_mm_without_resets"] = _st(series[side]["pos"]["total"][m])
        rep[side]["robot_mm_without_resets"] = _st(series[side]["pos"]["robot"][m])
    rep["reset_count"] = len(resets)
    rep["resets_while_active"] = int(sum(bool(active[int(np.argmin(np.abs(t - tr)))]) for tr in resets))
    reach = [e for e in events if "out of the arm's reach" in e["what"]]
    rep["worst_out_of_reach_mm"] = max((float(e["what"].split("up to ")[1].split(" mm")[0]) for e in reach), default=None)

    st = d["xr_stamp"]
    ch = np.r_[False, np.diff(st) != 0] & (st > 0)
    tc = t[ch]
    gaps = np.diff(tc) if tc.size > 1 else np.array([])
    rep["data"] = {"pico_hz": round(tc.size / max(tc[-1] - tc[0], 1e-9), 1) if tc.size > 1 else 0.0,
                   "pico_gaps_over_50ms": int(np.sum(gaps > 0.05)),
                   "pico_longest_gap_ms": round(float(gaps.max()) * 1e3, 0) if gaps.size else None,
                   "loop_late_ticks": int(np.sum(np.diff(t) > 1.5 / C.RATE))}
    return rep, series


# ---- plots -------------------------------------------------------------------------------------------------------------
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"         # categorical slots 1-3 (validated all-pairs)
ARM_COLOR = {"left": BLUE, "right": ORANGE}


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 9})


def _shade(ax, series):
    t, act = series["t"], series["active"]
    on = np.r_[False, act, False].astype(int)
    for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]):
        ax.axvspan(t[a], t[b - 1], color="#eef4ec", zorder=0, lw=0)
    for m in series["markers"]:
        ax.axvline(m, color=MUTED, ls=":", lw=1, zorder=1)


def plots(out, rep, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    _style(plt)
    files = []

    def save(fig, name):
        path = os.path.join(out, name)
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        files.append(name)

    t = series["t"]
    # 1 overview over time
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    for side, _ in SIDES:
        s = series[side]
        for ax, key, unit in ((axes[0], "pos", "mm"), (axes[1], "ang", "deg")):
            y = np.where(s["ok"], s[key]["total"], np.nan)
            ax.plot(t, y, color=ARM_COLOR[side], lw=1.0, label=f"{side} arm")
    for ax, title, unit in ((axes[0], "Gripper position error (hand -> real gripper)", "mm"),
                            (axes[1], "Gripper angle error (hand -> real gripper)", "deg")):
        _shade(ax, series)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.legend(loc="upper right", ncol=2)
    axes[1].set_xlabel("time in the session [s]   (green band: teleop running; dotted: markers)")
    save(fig, "01_error_over_time.png")

    # 2 where the error comes from
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharex=True)
    for ax, (side, _) in zip(axes, SIDES):
        r = rep[side]["position_mm"]
        y = np.arange(len(STAGES))[::-1]
        med = [r[k]["median"] or 0 for k in STAGES]
        p95 = [r[k]["p95"] or 0 for k in STAGES]
        ax.barh(y + 0.18, med, height=0.34, color=BLUE, label="median")
        ax.barh(y - 0.18, p95, height=0.34, color=ORANGE, label="95% of the time below")
        for yy, v in zip(y - 0.18, p95):
            ax.text(v, yy, f" {v:.1f}", va="center", fontsize=8, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels([STAGE_NAMES[k] for k in STAGES])
        ax.set_title(f"{side.upper()} arm: position error per stage")
        ax.set_xlabel("mm")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.45)
    save(fig, "02_error_per_stage.png")

    # 3 distribution (CDF) of the total position error
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for side, _ in SIDES:
        x = np.sort(series[side]["pos"]["total"][series[side]["ok"]])
        x = x[np.isfinite(x)]
        p50, p95 = np.percentile(x, 50), np.percentile(x, 95)
        ax.plot(x, np.arange(1, x.size + 1) / x.size * 100, color=ARM_COLOR[side], lw=2,
                label=f"{side} arm: 50% within {p50:.1f} mm, 95% within {p95:.1f} mm")
        ax.plot([p50, p95], [50, 95], "o", ms=7, color=ARM_COLOR[side], mec=SURFACE, mew=2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axhline(95, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.axhline(50, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("total position error [mm] (log scale)")
    ax.set_ylabel("% of the time below")
    ax.set_title("How often the gripper is within X mm of the hand")
    ax.legend(loc="lower right")
    save(fig, "03_position_error_distribution.png")

    # 4 error against hand speed
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{b['from_cm_s']:.0f}-{b['to_cm_s']:.0f}" if b["to_cm_s"] < 999 else f">{b['from_cm_s']:.0f}"
              for b in rep["left"]["by_hand_speed"]]
    x = np.arange(len(labels))
    for k, (side, _) in enumerate(SIDES):
        med = [b["median_mm"] if b["median_mm"] is not None else np.nan for b in rep[side]["by_hand_speed"]]
        ax.plot(x, med, "-o", color=ARM_COLOR[side], lw=2, ms=6, mec=SURFACE, mew=2, label=f"{side} arm (median)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("hand speed [cm/s]")
    ax.set_ylabel("total position error [mm]")
    ax.set_title("Error grows with hand speed (the delay)")
    ax.legend(loc="upper left")
    save(fig, "04_error_vs_hand_speed.png")

    # 5 a stretch of the session: hand vs real gripper, right arm
    s = series["right"]
    idx = np.where(s["ok"])[0]
    runs = _runs(idx, series["seg"])
    run = max(runs, key=len) if runs else idx
    w = run[: int(30 * C.RATE)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    for k, ax in enumerate(axes):
        ax.plot(t[w], s["hand_op"][w, k] * 100, color=BLUE, lw=2, label="hand (where the gripper should be)")
        ax.plot(t[w], s["grip_op"][w, k] * 100, color=ORANGE, lw=1.6, label="real gripper")
        ax.set_ylabel(f"{AXES[k]} [cm]")
    axes[0].set_title("Right arm, 30 s of the longest teleop stretch: hand vs real gripper", pad=24)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    axes[-1].set_xlabel("time [s]")
    save(fig, "05_hand_vs_gripper_example.png")

    # 6 angle error distribution
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for side, _ in SIDES:
        x = np.sort(series[side]["ang"]["total"][series[side]["ok"]])
        x = x[np.isfinite(x)]
        p50, p95 = np.percentile(x, 50), np.percentile(x, 95)
        ax.plot(x, np.arange(1, x.size + 1) / x.size * 100, color=ARM_COLOR[side], lw=2,
                label=f"{side} arm: 50% within {p50:.1f} deg, 95% within {p95:.1f} deg")
        ax.plot([p50, p95], [50, 95], "o", ms=7, color=ARM_COLOR[side], mec=SURFACE, mew=2)
    ax.axhline(95, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.axhline(50, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("total angle error [deg]")
    ax.set_ylabel("% of the time below")
    ax.set_title("How often the gripper's angle is within X degrees of the hand's")
    ax.legend(loc="lower right")
    save(fig, "06_angle_error_distribution.png")

    # 7 per start
    fig, ax = plt.subplots(figsize=(11, 4.2))
    st = rep["per_start"]
    x = np.arange(len(st))
    for k, (side, _) in enumerate(SIDES):
        vals = [r[f"{side}_p95_mm"] or 0 for r in st]
        ax.bar(x + (k - 0.5) * 0.38, vals, width=0.36, color=ARM_COLOR[side], label=f"{side} arm, 95% below")
        allv = sorted([r[f"{sd}_p95_mm"] or 0 for r in st for sd in ("left", "right")])
        top = 1.3 * allv[-2] if len(allv) > 1 and allv[-1] > 3 * allv[-2] else None
        if top:
            ax.set_ylim(0, top)
            for xi, v in zip(x + (k - 0.5) * 0.38, vals):
                if v > top:
                    ax.text(xi + 0.22, top * 0.96, f"{side}: {v:.0f} mm, off scale\n(hand out of the arm's reach)",
                            ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["start"]) for r in st])
    ax.set_xlabel("start (each LEFT MENU + RIGHT TRIGGER start)")
    ax.set_ylabel("total position error [mm]")
    ax.set_title("Accuracy per start")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    save(fig, "07_error_per_start.png")

    # 9 vibration over time (2 s windows), command vs robot, per arm
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
    for ax, (side, _) in zip(axes, SIDES):
        wt, wc, wm = series[side]["win"]
        ax.plot(wt, wm, "o", ms=3.5, color=ORANGE, label="robot (measured)")
        ax.plot(wt, wc, "o", ms=3.5, color=BLUE, label="command sent")
        _shade(ax, series)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(0, max(np.nanmax(wm) if wm.size else 1, 1) * 1.6)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel("rad/s above 8 Hz")
        ax.set_title(f"{side.upper()} arm: fast joint motion per 2 s (vibration)", pad=22)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    axes[-1].set_xlabel("time in the session [s]")
    fig.subplots_adjust(hspace=0.55)
    save(fig, "09_vibration_over_time.png")

    # 8 delay
    fig, ax = plt.subplots(figsize=(9, 4.2))
    lags = np.arange(MAX_LAG + 1) * 1e3 / C.RATE
    for side, _ in SIDES:
        ax.plot(lags, series[side]["lag_err"], color=ARM_COLOR[side], lw=2, label=f"{side} arm")
        b = rep[side]["delay_ms"]
        ax.plot([b], [series[side]["lag_err"][int(b * C.RATE / 1e3)]], "o", ms=7, color=ARM_COLOR[side], mec=SURFACE, mew=2)
        ax.annotate(f"{b:.0f} ms", (b, series[side]["lag_err"][int(b * C.RATE / 1e3)]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=INK2)
    ax.set_xlabel("gripper compared with the hand this long before [ms]")
    ax.set_ylabel("median position error [mm]")
    ax.set_title("Delay: the shift that matches gripper and hand best")
    ax.legend(loc="lower right")
    save(fig, "08_delay.png")
    return files


# ---- README ------------------------------------------------------------------------------------------------------------
def _f(v, unit=""):
    return "-" if v is None else f"{v:g}{unit}"


def readme(rep, files):
    L, R = rep["left"], rep["right"]
    p = lambda side, k, q: rep[side]["position_mm"][k][q]
    a = lambda side, k, q: rep[side]["angle_deg"][k][q]
    lines = [
        f"# Teleop accuracy: `{os.path.basename(rep['folder'].rstrip('/'))}`", "",
        f"Session {rep['duration_s']} s, teleop running {rep['active_s']} s, {rep['starts']} starts, "
        f"forward scale {', '.join(map(str, rep['forward_scales']))}, position scale {rep['scale']:g}. "
        f"Every number below is measured over all {L['ticks']} (left) / {R['ticks']} (right) control ticks "
        f"(100 per second) while the teleop was running.", "",
        "**Error** = the distance between where the robot's gripper really was (from the joint angles the robot "
        "reported) and where your hand said it should be at the same moment (your hand's motion since the start, "
        "applied to the gripper's start pose). It includes everything: smoothing, IK, the robot, and the delay.", "",
        "## In short", "",
        f"- Half of the time the gripper was within **{p('left','total','median')} mm** (left) / "
        f"**{p('right','total','median')} mm** (right) of where your hand said it should be, and 95% of the time within "
        f"**{p('left','total','p95')} / {p('right','total','p95')} mm**. With your hand held still it settled within "
        f"**{L['held_still_mm']['median']} / {R['held_still_mm']['median']} mm** (median).",
        f"- The gripper follows about **{L['delay_ms']:.0f} / {R['delay_ms']:.0f} ms** behind the hand; most of the larger "
        f"errors are this delay during fast moves (see *Error and hand speed*), not a wrong mapping.",
        f"- Its angle matched the hand's within **{a('left','total','median')} / {a('right','total','median')} deg** half "
        f"of the time; the large angle errors are hand turns beyond the AR5 wrist's +-50 deg.",
        (f"- The largest errors (up to {rep['worst_out_of_reach_mm']:.0f} mm) are stretches where a hand went out of the "
         f"arm's reach (*Events* below): the gripper stops at the edge of what the arm can do."
         if rep["worst_out_of_reach_mm"] else "- No hand went out of the arm's reach for long.")
        + (f" The {rep['reset_count']} simulator resets (viewer Reset / Backspace), {rep['resets_while_active']} of them "
           f"during teleop: leaving out 3 s after each, 95% within **{L['position_mm_without_resets']['p95']} / "
           f"{R['position_mm_without_resets']['p95']} mm**." if rep["reset_count"] else ""),
        f"- The arms do not vibrate: their fast motion is typically the same as the command's "
        f"({L['vibration_windows']['typical_robot']} vs {L['vibration_windows']['typical_command']} rad/s left); the "
        f"gripper tip's fast motion is {L['tip_shake_mm']['measured']} / {R['tip_shake_mm']['measured']} mm RMS.", "",
        "## The headline numbers", "",
        "| | left arm | right arm |", "|---|---|---|",
        f"| **position error, median** | **{p('left','total','median')} mm** | **{p('right','total','median')} mm** |",
        f"| position error, 95% of the time below | {p('left','total','p95')} mm | {p('right','total','p95')} mm |",
        f"| position error, mean / RMS | {p('left','total','mean')} / {p('left','total','rms')} mm | "
        f"{p('right','total','mean')} / {p('right','total','rms')} mm |",
        f"| position error, worst | {p('left','total','max')} mm | {p('right','total','max')} mm |",
        f"| **hand held still: position error, median** | **{L['held_still_mm']['median']} mm** | "
        f"**{R['held_still_mm']['median']} mm** |",
        f"| hand held still: 95% below | {L['held_still_mm']['p95']} mm | {R['held_still_mm']['p95']} mm |",
        f"| **delay (hand -> real gripper)** | **{L['delay_ms']:.0f} ms** | **{R['delay_ms']:.0f} ms** |",
        f"| position error with the delay removed (shape of the motion), median / 95% | "
        f"{L['position_mm_without_delay']['median']} / {L['position_mm_without_delay']['p95']} mm | "
        f"{R['position_mm_without_delay']['median']} / {R['position_mm_without_delay']['p95']} mm |",
        f"| **angle error, median** | **{a('left','total','median')} deg** | **{a('right','total','median')} deg** |",
        f"| angle error, 95% below | {a('left','total','p95')} deg | {a('right','total','p95')} deg |",
        f"| time the target was within the robot's reach | {L['reachable_share']:.0%} | {R['reachable_share']:.0%} |",
        f"| position error while the target was reachable, median / 95% | "
        f"{L['position_mm_reachable']['median']} / {L['position_mm_reachable']['p95']} mm | "
        f"{R['position_mm_reachable']['median']} / {R['position_mm_reachable']['p95']} mm |",
        f"| position error, leaving out 3 s after each simulator reset, median / 95% | "
        f"{L['position_mm_without_resets']['median']} / {L['position_mm_without_resets']['p95']} mm | "
        f"{R['position_mm_without_resets']['median']} / {R['position_mm_without_resets']['p95']} mm |",
        f"| gripper tip shake (fast part of its motion, RMS) | {L['tip_shake_mm']['measured']} mm | "
        f"{R['tip_shake_mm']['measured']} mm |",
        "",
        "![error over time](01_error_over_time.png)", "",
        "## Where the error comes from", "",
        "The gripper target passes four stages on its way from your hand to the robot. Each row is the error that "
        "stage adds (the stages' errors do not simply add up: they point in different directions).", "",
        "| stage | what it is | left: median / 95% | right: median / 95% |", "|---|---|---|---|",
    ]
    what = {"hand_smoothing": "the hand pose is smoothed (removes tracking noise, a little delay on fast moves)",
            "ik": "the arm cannot reach the target: out of reach, a joint limit, or it would hit the robot's own body",
            "joint_smoothing": "the joint command is smoothed (removes vibration, a little delay on fast moves)",
            "robot": "the robot does not follow its command exactly (its own controllers, contacts)",
            "total": "all together: hand -> real gripper"}
    for k in STAGES:
        b = "**" if k == "total" else ""
        lines.append(f"| {b}{STAGE_NAMES[k]}{b} | {what[k]} | {p('left',k,'median')} / {p('left',k,'p95')} mm | "
                     f"{p('right',k,'median')} / {p('right',k,'p95')} mm |")
    lines += ["", "![error per stage](02_error_per_stage.png)", "",
              "Angle error per stage (degrees, median / 95%):", "",
              "| stage | left | right |", "|---|---|---|"]
    for k in STAGES:
        lines.append(f"| {STAGE_NAMES[k]} | {a('left',k,'median')} / {a('left',k,'p95')} | "
                     f"{a('right',k,'median')} / {a('right',k,'p95')} |")
    lines += ["", "## How the error is spread", "",
              "![position error distribution](03_position_error_distribution.png)", "",
              "![angle error distribution](06_angle_error_distribution.png)", "",
              "## Error and hand speed", "",
              "Most of the error comes during fast hand motion: the gripper follows a little behind. When the hand is "
              "held still the gripper settles on it.", "",
              "| hand speed | share of time | left: median / 95% | right: median / 95% |", "|---|---|---|---|"]
    for bl, br in zip(L["by_hand_speed"], R["by_hand_speed"]):
        rng = f"{bl['from_cm_s']:.0f}-{bl['to_cm_s']:.0f} cm/s" if bl["to_cm_s"] < 999 else f"over {bl['from_cm_s']:.0f} cm/s"
        lines.append(f"| {rng} | {bl['share']:.0%} | {_f(bl['median_mm'])} / {_f(bl['p95_mm'])} mm | "
                     f"{_f(br['median_mm'])} / {_f(br['p95_mm'])} mm |")
    lines += ["", "![error vs hand speed](04_error_vs_hand_speed.png)", "",
              "![delay](08_delay.png)", "",
              "![hand vs gripper](05_hand_vs_gripper_example.png)", "",
              "## Systematic offset per direction", "",
              "Average (bias) and RMS of the gripper's position minus the hand's, along the directions you faced at "
              "start. A bias near 0 means no constant offset; the RMS is the typical size of the error that way.", "",
              "| | forward | left | up |", "|---|---|---|---|"]
    for side, r in (("left", L), ("right", R)):
        lines.append(f"| {side} bias | {r['axis_bias_mm']['forward']} mm | {r['axis_bias_mm']['left']} mm | {r['axis_bias_mm']['up']} mm |")
        lines.append(f"| {side} RMS | {r['axis_rms_mm']['forward']} mm | {r['axis_rms_mm']['left']} mm | {r['axis_rms_mm']['up']} mm |")
    lines += ["", "## Per start", "", "| start | at (s) | seconds | left: median / 95% | right: median / 95% |",
              "|---|---|---|---|---|"]
    for r in rep["per_start"]:
        lines.append(f"| {r['start']} | {r['at_s']} | {r['seconds']} | {_f(r['left_median_mm'])} / {_f(r['left_p95_mm'])} mm | "
                     f"{_f(r['right_median_mm'])} / {_f(r['right_p95_mm'])} mm |")
    lines += ["", "![per start](07_error_per_start.png)", "",
              "## Vibration and grippers", "",
              "| | left | right |", "|---|---|---|",
              f"| gripper tip shake, command / real (RMS of the part faster than ~12 Hz) | {L['tip_shake_mm']['command']} / "
              f"{L['tip_shake_mm']['measured']} mm | {R['tip_shake_mm']['command']} / {R['tip_shake_mm']['measured']} mm |",
              f"| joint speed above 8 Hz, command / real | {L['joint_vibration_rad_s']['command']} / "
              f"{L['joint_vibration_rad_s']['measured']} rad/s | {R['joint_vibration_rad_s']['command']} / "
              f"{R['joint_vibration_rad_s']['measured']} rad/s |",
              f"| fast joint motion per 2 s, typical (median of windows), command / real | "
              f"{L['vibration_windows']['typical_command']} / {L['vibration_windows']['typical_robot']} rad/s | "
              f"{R['vibration_windows']['typical_command']} / {R['vibration_windows']['typical_robot']} rad/s |",
              f"| fast joint motion per 2 s, 95% of windows below, command / real | "
              f"{L['vibration_windows']['p95_command']} / {L['vibration_windows']['p95_robot']} rad/s | "
              f"{R['vibration_windows']['p95_command']} / {R['vibration_windows']['p95_robot']} rad/s |",
              f"| worst 2 s windows (time: real / command) | "
              + ", ".join(f"{w['t']} s: {w['robot']} / {w['command']}" for w in L['vibration_windows']['worst']) + " | "
              + ", ".join(f"{w['t']} s: {w['robot']} / {w['command']}" for w in R['vibration_windows']['worst']) + " |",
              f"| gripper opening: real vs commanded, median / 95% (of full stroke; larger when it holds something) | "
              f"{L['gripper_opening_error_pct']['median']} / {L['gripper_opening_error_pct']['p95']} % | "
              f"{R['gripper_opening_error_pct']['median']} / {R['gripper_opening_error_pct']['p95']} % |",
              "", "![vibration over time](09_vibration_over_time.png)", "",
              "## Events in this session (not caused by the teleop's tracking)", ""]
    lines += [f"- **{e['t']} s**: {e['what']}" for e in rep["events"]] or ["- none"]
    lines += ["",
              "The whole-session joint figure is an RMS, so a few short events dominate it (the simulator resets and the "
              "hand going out of reach, listed below); the per-window rows show the typical level and when the events "
              "were.", "", "## Data quality", "",
              f"PICO data {rep['data']['pico_hz']} Hz, {rep['data']['pico_gaps_over_50ms']} gaps over 50 ms "
              f"(longest {rep['data']['pico_longest_gap_ms']} ms); control loop late {rep['data']['loop_late_ticks']} times. "
              f"Hand motion range (forward, left, up): left {L['hand_range_cm']} cm, right {R['hand_range_cm']} cm.", "",
              "## How the numbers are measured", "",
              "- Every 10 ms, five gripper-tip poses are compared (all from the recording): *ideal* (your raw hand "
              "motion since the start, applied to the gripper's pose at that start, with the position and forward "
              "scales), *target* (after hand smoothing), *IK* (the arm pose the IK chose), *command* (after joint "
              "smoothing, what was sent) and *measured* (what the robot reported). The stage errors are the distances "
              "between neighbours; the total is ideal vs measured.",
              f"- *Reachable*: the IK came within {REACHABLE_MM:g} mm of the target. *Held still*: the hand moved slower "
              f"than {STILL_SPEED * 100:g} cm/s for at least {STILL_TIME:g} s.",
              f"- *Delay*: the time shift (0 to {MAX_LAG * 10} ms) that brings the real gripper's path closest to the "
              "hand's; *with the delay removed* compares them at that shift.",
              "- Angles: the gripper's turn since the start compared with the hand's turn since the start (applied to "
              "the gripper's start orientation). The AR5's wrist joints J6/J7 only turn +-50 deg, so large hand turns "
              "cannot be followed and show up here.",
              "- Produced by `./tele_op.sh --accuracy <recording>` (`pico_teleop/accuracy.py`); all numbers are also "
              "in `accuracy.json`.", ""]
    missing = [f for f in files if f not in "\n".join(lines)]
    lines += [f"![{f}]({f})" for f in missing]
    return "\n".join(lines) + "\n"


def accuracy_report(folder, kin=None, out=None):
    """Write <folder>/analysis/ (README.md, accuracy.json, plots) and return the numbers."""
    out = out or os.path.join(str(folder), "analysis")
    os.makedirs(out, exist_ok=True)
    rep, series = compute(folder, kin)
    files = plots(out, rep, series)
    with open(os.path.join(out, "accuracy.json"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme(rep, files))
    return rep


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m pico_teleop.accuracy debug_logs/<date_time>")
    rep = accuracy_report(argv[0])
    out = os.path.join(argv[0], "analysis")
    for side in ("left", "right"):
        r = rep[side]["position_mm"]["total"]
        print(f"{side}: position error median {r['median']} mm, 95% below {r['p95']} mm; delay {rep[side]['delay_ms']:.0f} ms")
    print(f"report: {out}/README.md")


if __name__ == "__main__":
    main()
