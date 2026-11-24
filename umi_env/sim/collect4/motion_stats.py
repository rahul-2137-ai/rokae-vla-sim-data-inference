"""How human-like is the hand motion in a dataset?  python motion_stats.py <dataset_dir> [max_episodes]
Measures, over successful episodes (30 Hz logs): hand tilt from vertical, how much of the motion is purely vertical or purely
straight, whether the wrist turns together with the hand's travel, how often both arms move at once, and smoothness."""
import sys, glob, json, numpy as np
def quat_R(q):
    w, x, y, z = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def stats(ds, nmax=40):
    eps = [f.rsplit("/", 1)[0] for f in sorted(glob.glob(ds + "/ep*/meta.json")) if json.load(open(f)).get("success")][:nmax]; A = {k: [] for k in ("tilt", "vert", "both", "rot_with_move", "rot_only", "still", "jerk", "wspeed", "vspeed", "carry_tilt", "rot_total")}
    for e in eps:
        try: z = np.load(e + "/data.npz", allow_pickle=True)
        except Exception: continue
        dt = 1 / 30.0; mov = {}; ph = z["phase"]
        for s in ("left", "right"):
            p = z[s + "_tcp_pos"]; q = z[s + "_tcp_quat"]; R = np.array([quat_R(x) for x in q]); zax = R[:, :, 2]; tilt = np.degrees(np.arccos(np.clip(-zax[:, 2], -1, 1)))
            v = np.diff(p, axis=0) / dt; sp = np.linalg.norm(v, axis=1); dR = np.einsum("nij,nkj->nik", R[1:], R[:-1]); w = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1))) / dt
            m = sp > 0.02; r = w > 8.0; mov[s] = m | r; A["tilt"] += list(tilt[1:][m | r])
            vert = m & (np.abs(v[:, 2]) > 0.9 * np.maximum(sp, 1e-9)); A["vert"].append(vert.sum() / max(m.sum(), 1))
            A["rot_with_move"].append((m & r).sum() / max(r.sum(), 1)); A["rot_only"].append((r & ~m).sum() / max(r.sum(), 1)); A["wspeed"] += list(w[r]); A["vspeed"] += list(sp[m]); A["rot_total"].append(w.sum() * dt)
            a = np.diff(v, axis=0) / dt; j = np.diff(a, axis=0) / dt; A["jerk"].append(float(np.sqrt((np.linalg.norm(j, axis=1) ** 2).mean())))
            gr = np.array(["grasp" in str(x) for x in ph[1:]])
            if gr.any() and (m | r)[gr].any() or gr.any(): A.setdefault("grasp_tilt", []).extend(list(tilt[1:][gr][:1])) if np.linalg.norm(v[gr]).sum() >= 0 and (np.abs(np.diff(z[s + "_jaw"]))[gr[:len(z[s + "_jaw"]) - 1]] > 1e-4).any() else None
            carry = np.array(["transport" in str(x) or "lift" in str(x) for x in ph[1:]]) & (m | r)
            if carry.any(): A["carry_tilt"] += list(tilt[1:][carry])
        both = mov["left"] & mov["right"]; anym = mov["left"] | mov["right"]; A["both"].append(both.sum() / max(anym.sum(), 1)); A["still"].append(1 - anym.mean())
    P = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")
    return dict(episodes=len(eps), hand_tilt_from_vertical_deg=dict(median=round(P(A["tilt"], 50), 1), p90=round(P(A["tilt"], 90), 1), max=round(P(A["tilt"], 100), 1)), hand_tilt_at_grasp_deg=dict(median=round(P(A.get("grasp_tilt", []), 50), 1), p90=round(P(A.get("grasp_tilt", []), 90), 1)), tilt_while_carrying_deg=dict(median=round(P(A["carry_tilt"], 50), 1), p90=round(P(A["carry_tilt"], 90), 1)),
                share_of_hand_travel_that_is_vertical=round(float(np.mean(A["vert"])), 2), share_of_wrist_turning_done_while_hand_travels=round(float(np.mean(A["rot_with_move"])), 2), share_of_wrist_turning_with_hand_stopped=round(float(np.mean(A["rot_only"])), 2),
                wrist_turn_per_arm_per_episode_deg=round(float(np.mean(A["rot_total"])), 0), wrist_speed_deg_s=dict(median=round(P(A["wspeed"], 50), 0), p90=round(P(A["wspeed"], 90), 0)), hand_speed_m_s=dict(median=round(P(A["vspeed"], 50), 2), p90=round(P(A["vspeed"], 90), 2)),
                share_of_moving_time_with_both_arms_moving=round(float(np.mean(A["both"])), 2), share_of_time_nothing_moves=round(float(np.mean(A["still"])), 2), rms_jerk_m_s3=round(float(np.mean(A["jerk"])), 1))
if __name__ == "__main__":
    print(json.dumps(stats(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40), indent=1))
