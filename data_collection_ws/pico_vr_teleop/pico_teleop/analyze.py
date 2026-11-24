"""Analyse a recorded teleop session (record.py): where does the gripper stop following the hand?

    ./tele_op.sh --analyze debug_logs/<date_time>        (or: python -m pico_teleop.analyze <folder>)

Writes summary.txt and report.json (and PNG plots) into the folder and prints the summary. For each arm, while the
teleop is active, the chain hand -> gripper target -> IK -> command -> robot is checked stage by stage:

  mapping_target   3x3: gripper TARGET motion per hand motion (after the forward reach scale), both in operator
                   axes (forward, left, up).
                   Should be scale * identity; anything else is a frame / heading problem.
  mapping_robot    the same for where the robot's gripper really went (FK of the measured joints).
  ik_pos/ik_rot    how far the IK solution is from the target (unreachable target, joint limits)
  lag              target vs commanded gripper pose (IK + joint speed limit)
  track            commanded vs measured gripper pose (the robot not following its commands)
  total            target vs measured: what the operator sees
  near_limit       share of active time each joint spent within 0.05 rad of a limit
  follow           real gripper motion vs raw hand motion (operator axes): everything together, incl. smoothing delay
  vibration        joint speed above 8 Hz (rad/s RMS) of the commands / measured joints: shaking, not hand motion
"""
import json
import os
import sys

import numpy as np

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop.frames import rot_z, rotvec, xr_pose_to_op
from pico_teleop.kinematics import ArmKinematics

SIDES = (("left", slice(0, 7)), ("right", slice(7, 14)))
AXES = ("forward", "left", "up")
NEAR_LIMIT = 0.05


def _rows(folder):
    with open(os.path.join(folder, "ticks.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:          # a cut-off last line after a crash
                    pass


def load(folder):
    """The recording as arrays (one row per tick; NaN where a value does not exist) plus events and meta."""
    folder = str(folder)
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    ticks, events = [], []
    for r in _rows(folder):
        (ticks if r["k"] == "tick" else events).append(r)
    n = len(ticks)
    nan = lambda *shape: np.full((n,) + shape, np.nan)
    d = {"meta": meta, "events": events, "t": np.array([r["t"] for r in ticks]),
         "state": np.array([r["state"] for r in ticks]),
         "step_ms": np.array([np.nan if r["step_ms"] is None else r["step_ms"] for r in ticks]),
         "xr_stamp": np.zeros(n, dtype=np.int64), "xr_h": nan(7), "xr_l": nan(7), "xr_r": nan(7),
         "lt": nan(), "rt": nan(), "cmd_q": nan(14), "cmd_dq": nan(14), "cmd_g": nan(2),
         "meas_q": nan(14), "meas_g": nan(2), "meas_age": nan(), "meas_tick": nan()}
    for side, _ in SIDES:
        d[f"tgt_p_{side}"], d[f"tgt_R_{side}"] = nan(3), nan(3, 3)
        d[f"q_ik_{side}"], d[f"ik_pos_{side}"], d[f"ik_rot_{side}"] = nan(7), nan(), nan()
        d[f"limited_{side}"] = np.zeros((n, 7), dtype=bool)
    for i, r in enumerate(ticks):
        x = r["xr"]
        if x is not None:
            d["xr_stamp"][i] = x["stamp"]
            d["xr_h"][i], d["xr_l"][i], d["xr_r"][i] = x["h"], x["l"], x["r"]
            d["lt"][i], d["rt"][i] = x["lt"], x["rt"]
        d["cmd_q"][i], d["cmd_dq"][i], d["cmd_g"][i] = r["cmd"]["q"], r["cmd"]["dq"], r["cmd"]["g"]
        d["meas_q"][i], d["meas_g"][i], d["meas_age"][i] = r["meas"]["q"], r["meas"]["g"], r["meas"]["age"]
        if r["meas"].get("tick") is not None:
            d["meas_tick"][i] = r["meas"]["tick"]
        for side, _ in SIDES:
            g = (r["dbg"] or {}).get(side)
            if g is not None:
                d[f"tgt_p_{side}"][i] = g["target_p"]
                d[f"tgt_R_{side}"][i] = np.reshape(g["target_R"], (3, 3))
                d[f"q_ik_{side}"][i] = g["q_ik"]
                d[f"ik_pos_{side}"][i], d[f"ik_rot_{side}"][i] = g["ik_pos"], g["ik_rot"]
                d[f"limited_{side}"][i] = g["limited"]
    return d


def _stats(x, scale=1.0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)] * scale
    if x.size == 0:
        return {"mean": None, "p95": None, "max": None}
    return {"mean": round(float(np.mean(x)), 3), "p95": round(float(np.percentile(x, 95)), 3),
            "max": round(float(np.max(x)), 3)}


def retime(meas, tick, idx, rate=C.RATE):
    """Measured joints placed on the robot's own clock (tick, ms) and resampled evenly over it, per run of consecutive
    ticks in idx. The robot publishes state at 250 Hz and the loop reads it at 100 Hz, so readings are 4-16 ms apart,
    not 10: taken as 10 ms apart, any motion looks like vibration. For speeds and vibration only - positions compared
    with the hand stay on the loop's clock (a slow sim's clock drifts from it). Runs without a clock stay as is."""
    out = np.array(meas, dtype=float, copy=True)
    for run in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
        if run.size < 3:
            continue
        tr = np.asarray(tick, dtype=float)[run] / 1000.0
        if not np.all(np.isfinite(tr)):
            continue
        keep = np.r_[True, np.diff(tr) > 0]                         # a reading repeated by the loop: drop it
        if keep.sum() < 2:
            continue
        grid = np.linspace(tr[0], tr[-1], run.size)                 # evenly over the robot's own time (a sim
        #                                                             running slower than real time stays in range)
        for j in range(out.shape[1]):
            out[run, j] = np.interp(grid, tr[keep], np.asarray(meas)[run[keep], j])
    return out


def _vibration(x, idx, rate=C.RATE, above_hz=8.0, min_run_s=2.0):
    """Joint speed above `above_hz` (rad/s RMS of the joint-velocity vector): vibration, not hand motion (a human
    hand hardly moves above ~5 Hz). Per continuous run of ticks, combined by length."""
    total, n_all = 0.0, 0
    for run in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
        if len(run) < min_run_s * rate:
            continue
        v = np.diff(x[run], axis=0) * rate
        v = v - v.mean(axis=0)
        f = np.fft.rfftfreq(len(v), 1 / rate)
        P = np.sum(np.abs(np.fft.rfft(v, axis=0)) ** 2, axis=1)
        total += P[f >= above_hz].sum() * 2 / len(v)
        n_all += len(v)
    return float(np.sqrt(total / n_all)) if n_all else 0.0


def _fit(X, Y, min_std=0.01):
    """3x3 M with Y ~ M X (rows: robot axes, columns: hand axes). Columns of hand axes that hardly moved are None."""
    M = np.full((3, 3), np.nan)
    ok = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
    X, Y = X[ok], Y[ok]
    if len(X) < 10:
        return M
    used = [j for j in range(3) if np.std(X[:, j]) > min_std]
    if used:
        B, *_ = np.linalg.lstsq(X[:, used], Y, rcond=None)
        M[:, used] = B.T
    return M


def _mapping_off(M, scale):
    for j in range(3):
        col = M[:, j]
        if np.all(np.isnan(col)):
            continue
        if abs(col[j] - scale) > 0.3 * scale or any(abs(col[i]) > 0.3 * scale for i in range(3) if i != j):
            return True
    return False


def _describe(M):
    parts = []
    for j, hand in enumerate(AXES):
        col = M[:, j]
        if np.all(np.isnan(col)):
            continue
        moves = ", ".join(f"{col[i]:+.2f} {AXES[i]}" for i in range(3))
        parts.append(f"hand {hand} 1 m -> gripper {moves}")
    return "; ".join(parts) or "not enough hand motion to tell"


def analyze(folder, kin=None):
    d = load(folder)
    kin = kin or ArmKinematics()
    scale = float(d["meta"]["config"].get("POS_SCALE", 1.0))
    t, active = d["t"], d["state"] == "active"
    engages = [e for e in d["events"] if e["event"] == "engage"]
    seg = np.full(len(t), -1)
    for k, e in enumerate(engages):
        seg[t >= e["t"] - 1e-9] = k
    report = {"folder": str(folder), "duration_s": round(float(t[-1] - t[0]), 2) if len(t) else 0.0,
              "active_s": round(float(np.sum(active)) / C.RATE, 2), "starts": len(engages),
              "markers": [(e["n"], round(e["t"], 2)) for e in d["events"] if e["event"] == "marker"],
              "hints": []}

    stamps, xt = d["xr_stamp"], t
    changed = np.r_[False, np.diff(stamps) != 0] & (stamps > 0)
    tc = xt[changed]
    gaps = np.diff(tc) if len(tc) > 1 else np.array([])
    report["pico"] = {"rate_hz": round(len(tc) / max(tc[-1] - tc[0], 1e-9), 1) if len(tc) > 1 else 0.0,
                      "gaps_over_50ms": int(np.sum(gaps > 0.05)),
                      "max_gap_ms": round(float(gaps.max()) * 1e3, 1) if gaps.size else None}
    dts = np.diff(t)
    report["loop"] = {"dt_ms": _stats(dts, 1e3), "late_ticks": int(np.sum(dts > 1.5 / C.RATE)),
                      "step_ms": _stats(d["step_ms"]), "robot_state_age_max_ms": _stats(d["meas_age"], 1e3)["max"]}

    lo, hi = np.array(rc.JOINT_LIMITS).T
    for side, cols in SIDES:
        idx = np.where(active & (seg >= 0) & np.isfinite(d[f"tgt_p_{side}"][:, 0]))[0]
        r = {"ticks": int(idx.size)}
        report[side] = r
        if idx.size == 0:
            continue
        hand, tgt_op, rob_op = np.full((idx.size, 3), np.nan), np.full((idx.size, 3), np.nan), np.full((idx.size, 3), np.nan)
        lag, track, total, rot_total = (np.full(idx.size, np.nan) for _ in range(4))
        raw = d["xr_l"] if side == "left" else d["xr_r"]
        for n, i in enumerate(idx):
            e = engages[seg[i]]
            a = e[side]
            A = C.R_OP_TO_TORSO @ rot_z(-e["heading"])
            H = rot_z(-e["heading"])
            S = np.diag([e.get("forward_scale", 1.0), 1.0, 1.0])            # the forward reach scale
            hp, _ = xr_pose_to_op(raw[i])
            p_cmd, _ = kin.fk(side, d["cmd_q"][i, cols])
            p_meas, R_meas = kin.fk(side, d["meas_q"][i, cols])
            p_t, R_t = d[f"tgt_p_{side}"][i], d[f"tgt_R_{side}"][i]
            hand[n] = H.T @ S @ H @ (hp - np.asarray(a["hand_p"]))        # hand motion after the forward scale
            tgt_op[n] = A.T @ (p_t - np.asarray(a["ee_p"]))
            rob_op[n] = A.T @ (p_meas - np.asarray(a["ee_p"]))
            lag[n], track[n], total[n] = (np.linalg.norm(p_t - p_cmd), np.linalg.norm(p_cmd - p_meas),
                                          np.linalg.norm(p_t - p_meas))
            rot_total[n] = np.linalg.norm(rotvec(R_t @ R_meas.T))
        Mt, Mr = _fit(hand, tgt_op), _fit(hand, rob_op)
        follow = np.linalg.norm(rob_op - scale * hand, axis=1)
        to_list = lambda M: [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in M]
        q = d["cmd_q"][idx][:, cols]
        near = (q - lo[cols] < NEAR_LIMIT) | (hi[cols] - q < NEAR_LIMIT)
        r.update({
            "hand_range_cm": [round(float(np.nanmax(hand[:, k]) - np.nanmin(hand[:, k])) * 100, 1) for k in range(3)],
            "mapping_target": to_list(Mt), "mapping_robot": to_list(Mr),
            "ik_pos_mm": _stats(d[f"ik_pos_{side}"][idx], 1e3), "ik_rot_deg": _stats(np.degrees(d[f"ik_rot_{side}"][idx])),
            "lag_mm": _stats(lag, 1e3), "track_mm": _stats(track, 1e3), "total_mm": _stats(total, 1e3),
            "total_rot_deg": _stats(np.degrees(rot_total)),
            "follow_mm": _stats(follow, 1e3),
            "vibration_cmd": round(_vibration(d["cmd_q"][:, cols], idx), 3),
            "vibration_meas": round(_vibration(retime(d["meas_q"], d["meas_tick"], idx)[:, cols], idx), 3),
            "speed_limited": round(float(np.mean(np.any(d[f"limited_{side}"][idx], axis=1))), 3),
            "near_limit": {f"J{j + 1}": round(float(np.mean(near[:, j])), 3) for j in range(7) if np.mean(near[:, j]) > 0},
        })
        H = report["hints"]
        if _mapping_off(Mt, scale):
            H.append(f"{side}: hand axis -> gripper axis mapping is wrong already in the TARGETS ({_describe(Mt)}). "
                     f"This is a frame or heading problem (PICO axes, the direction you faced when starting).")
        elif _mapping_off(Mr, scale):
            H.append(f"{side}: the targets follow the hand, but the robot's gripper does not get there "
                     f"({_describe(Mr)}): the arm cannot reach them, see IK / joint limits / tracking below.")
        if (r["ik_pos_mm"]["p95"] or 0) > 10 or (r["ik_pos_mm"]["max"] or 0) > 30 or (r["ik_rot_deg"]["p95"] or 0) > 5:
            lim = ", ".join(f"{j} {v:.0%}" for j, v in sorted(r["near_limit"].items(), key=lambda kv: -kv[1])) or "none"
            H.append(f"{side}: many gripper targets are out of the arm's reach (IK miss p95 {r['ik_pos_mm']['p95']} mm, "
                     f"{r['ik_rot_deg']['p95']} deg). Joints near their limits: {lim}.")
        if r["speed_limited"] > 0.2:
            H.append(f"{side}: the joint speed limit ({C.JOINT_SPEED} rad/s) held the arm back {r['speed_limited']:.0%} "
                     f"of the time: the arm lags fast hand motion.")
        if r["vibration_cmd"] > 0.3:
            H.append(f"{side}: the joint COMMANDS vibrate ({r['vibration_cmd']} rad/s of joint speed above 8 Hz): "
                     f"tracking noise passed through, or the arm chattering against a limit.")
        if r["vibration_meas"] > 2 * r["vibration_cmd"] + 0.2:
            H.append(f"{side}: the ROBOT vibrates much more than its commands ({r['vibration_meas']} vs "
                     f"{r['vibration_cmd']} rad/s above 8 Hz): contacts or an unstable simulation, not the teleop "
                     f"(restart the sim).")
        if (r["track_mm"]["p95"] or 0) > 10:
            H.append(f"{side}: the robot does not follow its commands (tracking p95 {r['track_mm']['p95']} mm): "
                     f"most often the arm running into the robot's own body or the table (the IK does not avoid "
                     f"collisions), else gains or torque limits. See which joints lag in {side}_joints.png.")
    if report["pico"]["gaps_over_50ms"] or 0 < report["pico"]["rate_hz"] < 60:
        report["hints"].append(f"PICO data is irregular ({report['pico']['rate_hz']} Hz, "
                               f"{report['pico']['gaps_over_50ms']} gaps over 50 ms): check the Wi-Fi.")
    if report["loop"]["late_ticks"] > 0.05 * max(len(t), 1):
        report["hints"].append(f"the control loop ran late {report['loop']['late_ticks']} times: the PC is too busy.")
    if not report["hints"]:
        report["hints"].append("no problem found in this recording.")
    return report


def summary_text(report):
    L = [f"Recording {report['folder']}: {report['duration_s']} s, teleop active {report['active_s']} s, "
         f"{report['starts']} start(s), markers {report['markers'] or 'none'}",
         f"PICO: {report['pico']['rate_hz']} Hz, {report['pico']['gaps_over_50ms']} gaps > 50 ms "
         f"(longest {report['pico']['max_gap_ms']} ms)",
         f"Loop: dt {report['loop']['dt_ms']} ms, late ticks {report['loop']['late_ticks']}, "
         f"step {report['loop']['step_ms']} ms", ""]
    for side, _ in SIDES:
        r = report[side]
        L.append(f"== {side.upper()} arm ({r['ticks']} active ticks)")
        if not r["ticks"]:
            L.append("   not active")
            continue
        L.append(f"   hand moved (forward, left, up): {r['hand_range_cm']} cm")
        for name in ("mapping_target", "mapping_robot"):
            L.append(f"   {name} (rows: gripper forward/left/up, columns: hand forward/left/up; ideal = identity):")
            L += [f"      {row}" for row in r[name]]
        for k in ("ik_pos_mm", "ik_rot_deg", "lag_mm", "track_mm", "total_mm", "total_rot_deg", "follow_mm"):
            L.append(f"   {k:<14} {r[k]}")
        L.append(f"   vibration (joint speed above 8 Hz): command {r['vibration_cmd']} rad/s, measured {r['vibration_meas']} rad/s")
        L.append(f"   speed limited  {r['speed_limited']:.0%} of the time;  near a joint limit: {r['near_limit'] or 'none'}")
        L.append("")
    L.append("Hints:")
    L += [f" - {h}" for h in report["hints"]]
    return "\n".join(L)


def plot(folder, kin=None):
    """PNG plots next to the recording: per arm positions (hand, target, robot) and errors, joints, grippers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load(folder)
    kin = kin or ArmKinematics()
    t, active = d["t"], d["state"] == "active"
    engages = [e for e in d["events"] if e["event"] == "engage"]
    markers = [e for e in d["events"] if e["event"] == "marker"]
    seg = np.full(len(t), -1)
    for k, e in enumerate(engages):
        seg[t >= e["t"] - 1e-9] = k

    def shade(ax):
        on = np.r_[False, active, False].astype(int)
        for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]):
            ax.axvspan(t[a], t[b - 1], color="#e8f3e8", zorder=0)
        for m in markers:
            ax.axvline(m["t"], color="#999", ls=":", lw=1)
            ax.text(m["t"], ax.get_ylim()[1], str(m["n"]), fontsize=8, va="top")

    written = []
    lo, hi = np.array(rc.JOINT_LIMITS).T
    for side, cols in SIDES:
        raw = d["xr_l"] if side == "left" else d["xr_r"]
        hand, tgt, rob = (np.full((len(t), 3), np.nan) for _ in range(3))
        for i in np.where(active & (seg >= 0))[0]:
            e = engages[seg[i]]
            A = C.R_OP_TO_TORSO @ rot_z(-e["heading"])
            if np.all(np.isfinite(raw[i])):
                hand[i] = (xr_pose_to_op(raw[i])[0] - np.asarray(e[side]["hand_p"])) * 100
            if np.all(np.isfinite(d[f"tgt_p_{side}"][i])):
                tgt[i] = A.T @ (d[f"tgt_p_{side}"][i] - np.asarray(e[side]["ee_p"])) * 100
            rob[i] = A.T @ (kin.fk(side, d["meas_q"][i, cols])[0] - np.asarray(e[side]["ee_p"])) * 100
        fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
        for k, ax in enumerate(axes[:3]):
            ax.plot(t, hand[:, k], label="hand (since start)", color="#4a78c2")
            ax.plot(t, tgt[:, k], label="gripper target", color="#e08a1e", ls="--")
            ax.plot(t, rob[:, k], label="gripper, measured", color="#2d7d2d")
            ax.set_ylabel(f"{AXES[k]} [cm]")
            shade(ax)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title(f"{side.upper()} arm: hand vs gripper (operator axes; green band = teleop active)")
        axes[3].plot(t, d[f"ik_pos_{side}"] * 1e3, label="IK miss [mm]", color="#c0392b")
        axes[3].plot(t, np.where(np.isfinite(tgt[:, 0]), np.linalg.norm(tgt - rob, axis=1) * 10, np.nan),
                     label="target vs measured [mm]", color="#555")
        axes[3].set_ylabel("position error")
        axes[3].legend(loc="upper right", fontsize=8); shade(axes[3])
        axes[4].plot(t, np.degrees(d[f"ik_rot_{side}"]), label="IK miss [deg]", color="#8e44ad")
        axes[4].plot(t, np.any(d[f"limited_{side}"], axis=1) * 5.0, label="speed limited (5 = yes)", color="#999", lw=0.8)
        axes[4].set_ylabel("rotation error")
        axes[4].legend(loc="upper right", fontsize=8); shade(axes[4]); axes[4].set_xlabel("time [s]")
        fig.tight_layout()
        path = os.path.join(str(folder), f"{side}_arm.png"); fig.savefig(path, dpi=90); plt.close(fig); written.append(path)

        fig, axes = plt.subplots(7, 1, figsize=(13, 13), sharex=True)
        for j, ax in enumerate(axes):
            ax.plot(t, d["cmd_q"][:, cols][:, j], label="command", color="#e08a1e")
            ax.plot(t, d["meas_q"][:, cols][:, j], label="measured", color="#2d7d2d", lw=0.9)
            ax.plot(t, d[f"q_ik_{side}"][:, j], label="IK solution", color="#4a78c2", ls=":", lw=0.9)
            ax.axhline(lo[cols][j], color="r", lw=0.8); ax.axhline(hi[cols][j], color="r", lw=0.8)
            ax.set_ylabel(f"J{j + 1} [rad]"); shade(ax)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title(f"{side.upper()} arm joints (red = limits)"); axes[-1].set_xlabel("time [s]")
        fig.tight_layout()
        path = os.path.join(str(folder), f"{side}_joints.png"); fig.savefig(path, dpi=90); plt.close(fig); written.append(path)

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for g, (ax, trig) in enumerate(zip(axes[:2], ("lt", "rt"))):
        ax.plot(t, d[trig], label="trigger (0..1)", color="#4a78c2")
        ax.plot(t, (d["cmd_g"][:, g] - rc.GRIPPER_OPEN) / (rc.GRIPPER_CLOSED - rc.GRIPPER_OPEN), label="command (0 open .. 1 closed)",
                color="#e08a1e")
        ax.plot(t, (d["meas_g"][:, g] - rc.GRIPPER_OPEN) / (rc.GRIPPER_CLOSED - rc.GRIPPER_OPEN), label="measured", color="#2d7d2d")
        ax.set_ylabel(("left", "right")[g] + " gripper"); ax.legend(loc="upper right", fontsize=8); shade(ax)
    axes[2].plot(t[1:], np.diff(t) * 1e3, label="loop dt [ms]", color="#555", lw=0.8)
    axes[2].plot(t, d["step_ms"], label="teleop step [ms]", color="#c0392b", lw=0.8)
    axes[2].set_ylabel("timing"); axes[2].legend(loc="upper right", fontsize=8); shade(axes[2]); axes[2].set_xlabel("time [s]")
    fig.tight_layout()
    path = os.path.join(str(folder), "grippers_timing.png"); fig.savefig(path, dpi=90); plt.close(fig); written.append(path)
    return written


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m pico_teleop.analyze debug_logs/<date_time> [--no-plots]")
    folder = argv[0]
    kin = ArmKinematics()
    report = analyze(folder, kin)
    text = summary_text(report)
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(folder, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(text)
    if "--no-plots" not in argv:
        try:
            for p in plot(folder, kin):
                print("plot:", p)
        except ImportError:
            print("(no plots: matplotlib is not installed - ./tele_op.sh --analyze installs it)")
    print(f"\nsummary: {os.path.join(folder, 'summary.txt')}")


if __name__ == "__main__":
    main()
