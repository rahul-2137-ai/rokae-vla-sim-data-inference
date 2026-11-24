"""Build the viewer page (index.html) for Sudhir's site: full-width real/sim comparison sliders, CSS only
(the site sandbox blocks scripts). Edit ROWS / NOTES below and re-run:  python make_page.py"""
import os, shutil, html, subprocess, datetime
H = os.path.dirname(os.path.abspath(__file__)); ENV = os.path.join(H, "..")
SITE = "/home/deepansh/et-agents/sites/8599d851b476fff9/shoe-factory"
N = 40                                           # slider steps
ROWS = [  # id, title, real image, sim image, caption
    ("start", "Robot head camera vs real (UMI_R, t = 1 s)", "ref/R_t001.jpg", "out/mj_head_R.jpg",
     "MuJoCo render from the head camera mounted on the robot, with fisheye and camera effects. The sim box is deliberately larger than the real one (see Sizes). The robot's grippers appear where the operator's hands are."),
    ("clean", "Same, without camera effects", "ref/R_t001.jpg", "out/mj_head_clean.jpg",
     "Fisheye only: this shows the lighting and colour match of the scene itself, before blur, glow, noise and compression."),
    ("lens", "Blurry-lens look (UMI_L, t = 12 s)", "ref/L_t012.jpg", "out/mj_head_L.jpg",
     "Different objects in this clip (kids' shoe, blue box). Compare only the lens look: edge smear, haze, window glare."),
]
GALLERY = [  # section title, note, [(source file, caption)]
    ("Shoes (iteration 6)", "Second rework after feedback on the insole and small details. Real on the left, sim on the right in the first picture (same crop of the head-camera view). Now matched: short, wide teardrop opening; black padded collar round the opening; plain black insole, with the red-orange printed sticker in one shoe only; larger tongue label behind the laces; silver eyelets; loose lace ends over the sides; four stripes per side; emblem on both sides. Not matched: exact print on the sticker and label (ours are stand-ins), the real brand-style side logo (deliberately not copied), creases in the upper, and the real laces are thicker with a knot.",
     [("out/shoe_cmp_headcam.jpg", "Head camera: real (left) vs sim (right)"), ("out/asset_shoe_ref_top.jpg", "Real pair from above (UMI clip, enlarged)"), ("out/shoe_mj_top.png", "Sim pair from above (MuJoCo)"), ("out/shoe_mj_close.png", "Sim pair in MuJoCo"), ("out/shoe_mj_side.png", "Sim pair in MuJoCo, front"), ("out/asset_shoe_ref2.jpg", "Real shoe, side (UMI clip)"), ("out/asset_shoe_side.png", "Sim shoe, side"), ("out/asset_shoe_ref.jpg", "Real pair (teleop clip)"), ("out/asset_shoe_a.png", "Sim pair"), ("out/asset_shoe_top.png", "Sim, top"), ("out/asset_shoe_back.png", "Sim, back")]),
    ("Cameras on the robot (MuJoCo)", "Head camera: mounted on the robot's chest on a short boom, at the position and angle fitted from the real video, so it moves with the robot. Wrist cameras: one on top of each gripper looking along the fingers, UMI style, with the same fisheye lens. There is no real wrist-camera footage to match these against yet. Live 3D viewer link: sent by Slack.",
     [("out/mj_head_R.jpg", "Head camera, with effects"), ("out/mj_left_wrist_R.jpg", "Left wrist camera"), ("out/mj_right_wrist_R.jpg", "Right wrist camera"), ("sim/build/room_v5/renders/ext34.png", "Robot at the table"), ("sim/build/room_v5/renders/ext_side.png", "Side view"), ("sim/build/room_v5/renders/table_top.png", "Top view of the table"), ("sim/build/room_v5/renders/web_start.png", "Web viewer start view")]),
    ("New boxes, cartons and table", "Corrugated cartons with real flaps and cut edges, printed shipping cartons, two-piece retail shoe boxes with printed lids and size labels in four colours, and the folding table with a black steel frame. The box artwork is our own simple design.",
     [("out/asset_props_a.png", "Props"), ("out/asset_props_b.png", "Props, other side")]),
    ("The room", "A full room around the UMI table: six racks of shoe boxes, carton stacks, a sorting table with pairs waiting, loose pairs and open cartons. 260 objects. Rack, crate and stool are CC0 Poly Haven models already in the project. Blender renders; the robot is not in these pictures.",
     [("out/room_a.png", "From the back corner towards the window"), ("out/room_c.png", "Racks and sorting table"), ("out/room_b.png", "The UMI table"), ("out/room_d.png", "Task objects close up")]),
]
STATUS = [
    ("Iteration", "9 (2026-11-20): standing robot with both arms, variants, human-like motion; 1000-episode set 01 running"),
    ("Sim renders", "Camera views and sliders are MuJoCo renders. Asset and room pictures further down are older Blender renders with the earlier, warmer lighting"),
    ("Camera", "Fisheye, about 122° horizontal, 1.24 m high, 33.5° down; fit error about 5 px"),
    ("Sizes", "The sim box is 30 x 20 cm so a pair fits flat; the frames suggest the real one is about 24 x 17 cm. Real measurements still wanted"),
    ("Live 3D link", "Stopped on 2026-11-19 at your request"), ("Colour match", "Iteration 4: walls back to dark brown, table, floor and window matched by measured patches (most within about 15 percent per channel). Still off: the inside of the brown box is about 1.7x too bright, and the wall under the window is about 20 percent too dark"),
]
os.makedirs(os.path.join(SITE, "umi", "full"), exist_ok=True)
css = """
:root{color-scheme:light dark}
body{margin:0;font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#111;color:#e8e8e8}
main{max-width:1600px;margin:0 auto;padding:12px}
h1{font-size:1.5rem;margin:.4em 0 .2em} h2{font-size:1.15rem;margin:1.6em 0 .4em}
p,li{color:#c8c8c8} a{color:#7db7ff} small{color:#999}
table{border-collapse:collapse;width:100%;font-size:.95rem} td{border-top:1px solid #333;padding:6px 8px;vertical-align:top} td:first-child{white-space:nowrap;color:#999}
.cmp{position:relative;width:100%;aspect-ratio:16/9;overflow:hidden;border-radius:8px;background:#000;user-select:none;-webkit-user-select:none;touch-action:pan-y}
.cmp img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;pointer-events:none}
.cmp input{position:absolute;opacity:0;pointer-events:none}
.cmp label{position:absolute;top:0;bottom:0;width:__W__%;z-index:5;cursor:ew-resize;-webkit-tap-highlight-color:transparent}
.cmp .sim{clip-path:inset(0 0 0 50%);transition:clip-path .12s linear}
.cmp .line{position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;background:#fff;box-shadow:0 0 4px #000;z-index:3;transition:left .12s linear;pointer-events:none}
.cmp .line::after{content:"◀ ▶";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:#fff;color:#111;font-size:12px;padding:6px 8px;border-radius:16px;white-space:nowrap}
.cmp .tag{position:absolute;top:8px;z-index:4;background:rgba(0,0,0,.65);color:#fff;font-size:12px;font-weight:600;padding:3px 8px;border-radius:4px;pointer-events:none}
.cmp .tl{left:8px} .cmp .tr{right:8px}
.hint{font-size:.85rem;color:#999;margin:.3em 0 0}
.links a{margin-right:14px;white-space:nowrap}
.gal{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:10px}
.gal figure{margin:0} .gal img{width:100%;height:auto;display:block;border-radius:8px} .gal figcaption{font-size:.85rem;color:#999;margin:.2em 0 .6em}
""".replace("__W__", "%.4f" % (100.0 / N + 0.05))
rules = []
for k in range(N + 1):
    x = 100.0 * k / N
    rules.append(".cmp input:nth-of-type(%d):checked~.sim{clip-path:inset(0 0 0 %.2f%%)}.cmp input:nth-of-type(%d):checked~.line{left:%.2f%%}" % (k + 1, x, k + 1, x))
hov = []
for k in range(N + 1):
    x = 100.0 * k / N
    hov.append(".cmp label:nth-of-type(%d):hover~.sim{clip-path:inset(0 0 0 %.2f%%)}.cmp label:nth-of-type(%d):hover~.line{left:%.2f%%}" % (k + 1, x, k + 1, x))
DRAG = '\n.scr{display:none;position:absolute;inset:0;z-index:6;overflow-x:scroll;overflow-y:hidden;scrollbar-width:none;scroll-timeline:--cmp x;-webkit-overflow-scrolling:touch}\n.scr::-webkit-scrollbar{display:none}\n.scr b{display:flex;width:200%;height:100%}\n.scr i{flex:0 0 25%} .scr u{flex:0 0 50%;scroll-initial-target:nearest}\n@keyframes cmp-rev{from{clip-path:inset(0 0 0 100%)}to{clip-path:inset(0 0 0 0%)}}\n@keyframes cmp-mv{from{left:100%}to{left:0%}}\n@supports (animation-timeline:scroll()){@media DRAGMEDIA{\n.cmp{timeline-scope:--cmp}\n.cmp .scr{display:block}\n.cmp label{display:none}\n.cmp .sim{transition:none;animation:cmp-rev linear both;animation-timeline:--cmp}\n.cmp .line{transition:none;animation:cmp-mv linear both;animation-timeline:--cmp}\n}}\n'.replace("DRAGMEDIA", os.environ.get("DRAGMEDIA", "(pointer:coarse)"))
css += "\n".join(rules) + "\n@media(hover:hover){" + "".join(hov) + "}\n" + DRAG

def slider(i, rid, real, sim):
    o = ['<div class="cmp">']
    for k in range(N + 1):
        o.append('<input type="radio" name="c%d" id="c%d_%d"%s>' % (i, i, k, " checked" if k == N // 2 else ""))
    for k in range(N + 1):
        o.append('<label for="c%d_%d" style="left:%.4f%%"></label>' % (i, k, 100.0 * k / N - 50.0 / N))
    o.append('<img class="real" src="%s" alt="real" loading="lazy"><img class="sim" src="%s" alt="sim" loading="lazy">' % (real, sim))
    o.append('<div class="scr"><b><i></i><u></u><i></i></b></div><div class="line"></div><span class="tag tl">REAL</span><span class="tag tr">SIM</span></div>')
    return "".join(o)

body = ['<h1>Shoe factory: UMI real ↔ sim</h1>',
        '<small>Updated %s · Shoe factory agent</small>' % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        '<p class="hint">Slider: on a phone, drag sideways on a picture (or tap, on older browsers). On a laptop, move the mouse across the picture. Left of the line is the real frame, right is the sim.</p>',
        '<table>' + "".join("<tr><td>%s</td><td>%s</td></tr>" % (html.escape(a), html.escape(b)) for a, b in STATUS) + '</table>']
import json as _json
_dr = _json.load(open("/home/deepansh/et-agents/sites/8599d851b476fff9/shoe-factory/collect/dr1/sample.json"))
_s1 = _json.load(open("/home/deepansh/sudhir/shoe_factory/umi_env/sim/build/set01/stats.json"))
body.append('<h2>Collection set 01: 1000 episodes (2026-11-20)</h2><p>%d successful episodes, %.1f hours of robot time (mean %.0f s per episode), kept from 4512 attempts (failed or unclean attempts are discarded: no feasible plan, box lifted or pushed, neighbouring shoe moved, shoe not flat in the box). Data per episode: 30 Hz joint states and commands for both arms, gripper, object poses, full simulator state, phase labels, and 640x360 videos from the head and both wrist cameras, each with and without camera effects. Stored on the workstation in umi_env/sim/build/set01.</p>' % (_s1["n"], _s1["hours"], _s1["mean_s"]))
body.append('<table><tr><th>Episodes containing</th><th>Count</th></tr>' + "".join('<tr><td>%s</td><td>%d</td></tr>' % kv for kv in sorted(_s1["events"].items(), key=lambda kv: -kv[1])) + '</table>')
body.append('<table><tr><th>Grasp of the two shoes (arm, style)</th><th>Episodes</th></tr>' + "".join('<tr><td>%s</td><td>%d</td></tr>' % (" + ".join(k_), v_) for k_, v_ in _s1["grasps"]) + '</table>')
body.append('<p class="hint">Set 02 (running next) changes: wrist free to turn mid-move on curved hand paths, episodes discarded if the robot touches the box or table at all, wider ranges for speed, curvature, pauses, masses and friction, more mistakes with recovery.</p>')
_v2 = _json.load(open("/home/deepansh/et-agents/sites/8599d851b476fff9/shoe-factory/collect/v2s/sample.json"))
body.append('<h2>Standing robot, both arms, shoe and box variants: sample (2026-11-20)</h2><p>12 episodes from the reworked pipeline. The robot base does not move; each arm works on its own side of the table. Shoes and box anywhere the arms reach, any orientation; 4 shoe pairs and 4 boxes. Grasp styles: heel pinch and side-collar pinch, hand vertical or rolled up to 24 degrees. Hand paths are random curved splines with a bell-shaped speed profile, pauses and hesitations; some episodes contain a missed grasp, a re-grasp, a re-placing of the shoe on the table or a corrected misplacement. Arm weight is compensated (no sag), every free move is collision-checked, and an episode is discarded if the box is lifted or pushed or a neighbouring shoe is moved.</p>')
body.append('<a href="collect/v2s/sheet.jpg"><img src="collect/v2s/sheet.jpg" style="width:100%;border-radius:8px" alt="12 episodes"></a>')
body.append('<table><tr><th>Episode</th><th>Shoe / box</th><th>Grasp (first, second shoe)</th><th>Events</th><th>Length</th><th>Videos</th></tr>' + "".join(
    '<tr><td>%s</td><td>%s / %s</td><td>%s</td><td>%s</td><td>%.0f s</td><td class="links">%s</td></tr>' % (e_["ep"], e_["shoe"], e_["box"], ", ".join(e_["used"]), ", ".join(e_["events"]) or "-", e_["sim_s"],
        "".join('<a href="collect/v2s/%s/%s.mp4">%s</a>' % (e_["ep"], v_, v_.replace("_", " ")) for v_ in ("head", "head_clean", "left_wrist", "right_wrist"))) for e_ in _v2) + '</table>')
body.append('<h2>Randomised collection pipeline: first sample (2026-11-19)</h2><p>24 successful episodes from the new pipeline (34 attempts, 71 percent success; failed attempts are discarded). Every episode has its own layout, physics, speed, motion path, camera mount, image effects, table / wall / floor look and light level. Shoes and box are still the single original type here; the shoe and box variants are being baked. The picture shows one head-camera frame from each of the 24 episodes.</p>')
body.append('<a href="collect/dr1/sheet_head.jpg"><img src="collect/dr1/sheet_head.jpg" style="width:100%;border-radius:8px" alt="24 episodes"></a>')
body.append('<table><tr><td>Episode</td><td>What happens</td><td>Videos (640x360 training size)</td></tr>' + "".join(
    '<tr><td>%05d</td><td>%s, %.0f s</td><td class="links">%s</td></tr>' % (p_["seed"], (", ".join(p_["events"]) or "clean run"), p_["sim_s"],
        "".join('<a href="collect/dr1/ep%05d/%s">%s</a>' % (p_["seed"], f_, f_.replace(".mp4", "").replace("_", " ")) for f_ in p_["files"])) for p_ in _dr["picked"]) + '</table>')
body.append('<p class="hint">"head" has the camera effects (blur, glow, noise, colour); "head clean" is the same view without them. "grid" and "external" are review views kept for 1 episode in 25. Known flaw in this sample: a thin dark arc at the top or bottom of some head-camera views is the camera seeing its own housing; fixed for the next run.</p>')
_sum = _json.load(open(os.path.join(ENV, "sim/build/episodes_pinch/final/summary.json")))
body.append('<h2>Data collection: first 10 episodes (2026-11-19)</h2><p>Scripted shoe packing in the new room, final-quality bake. The robot drives to the shoes, picks each one by the heel (one finger inside the opening, one behind the heel), drives to the box and sets it down flat, heel-to-toe. Start positions of the box and both shoes vary a little from episode to episode (box up to 12 mm and 5 degrees, shoes up to 10 mm and 7 degrees; episode 00 is the unchanged layout). All 10 succeeded. Each video is about 47 s.</p>')
body.append('<video controls preload="metadata" style="width:100%;border-radius:8px;background:#000" src="collect/pinch/ep00/grid.mp4"></video><p class="hint">Episode 00, 2x2 view: outside camera, head camera, left wrist, right wrist. The right arm is not used in these episodes.</p>')
body.append('<table><tr><td>Episode</td><td>Result</td><td>Videos</td><td>Shoes flat on the box floor</td><td>Box moved</td></tr>' + "".join(
    '<tr><td>%02d</td><td>%s</td><td class="links"><a href="collect/pinch/ep%02d/grid.mp4">2x2</a><a href="collect/pinch/ep%02d/head.mp4">head</a><a href="collect/pinch/ep%02d/left_wrist.mp4">left wrist</a><a href="collect/pinch/ep%02d/right_wrist.mp4">right wrist</a><a href="collect/pinch/ep%02d/external.mp4">outside</a></td><td>tilt %.1f° / %.1f°, toes opposite within %.1f°</td><td>%.1f mm</td></tr>'
    % (r[0], "success" if r[1] else "FAILED", r[0], r[0], r[0], r[0], r[0], r[3], r[4], r[9], r[7]) for r in _sum) + '</table>')
body.append('<p><b>What to check:</b> the grasp style, the speed, the camera views, and whether the box and shoe sizes are acceptable (shoe 25.5 cm, box 30 x 22.5 cm). <b>Known limits:</b> the gripper closes further than the stock jaws allow (sim change); the shoe is rigid and its opening is a simplified hollow; only the left arm works, the right arm stays parked; the printed outer box is not put on; the base motion is a straight slide; every episode follows the same plan, so there is little variety yet.</p>')
body.append('<h2>Real vs sim through the UMI camera</h2>')
for i, (rid, title, real, sim, cap) in enumerate(ROWS):
    r, s = "umi/full/%s_real.jpg" % rid, "umi/full/%s_sim.jpg" % rid
    for src, dst in ((real, r), (sim, s)):
        subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(ENV, src), "-vf", "scale=1920:1080", "-q:v", "3", "-y", os.path.join(SITE, dst)], check=True)
    body.append('<h2>%s</h2>%s<p>%s</p><p class="links"><a href="%s">real, full size</a><a href="%s">sim, full size</a></p>' % (html.escape(title), slider(i, rid, r, s), html.escape(cap), r, s))
for gi, (title, note, items) in enumerate(GALLERY):
    body.append('<h2>%s</h2><p>%s</p><div class="gal">' % (html.escape(title), html.escape(note)))
    for src, cap in items:
        dst = "umi/gal/%s.jpg" % os.path.splitext(os.path.basename(src))[0]
        os.makedirs(os.path.join(SITE, "umi", "gal"), exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(ENV, src), "-vf", "scale='min(1600,iw)':-2", "-q:v", "3", "-y", os.path.join(SITE, dst)], check=True)
        body.append('<figure><a href="%s"><img src="%s" alt="%s" loading="lazy"></a><figcaption>%s</figcaption></figure>' % (dst, dst, html.escape(cap), html.escape(cap)))
    body.append('</div>')
body.append('<h2>More</h2><p class="links"><a href="notes.md?view">Notes: plan, decisions, known gaps, questions</a><a href="real/">Real video frames</a><a href="real/video/">Real videos (720p)</a><a href="sim_current/">Old factory sim baseline</a></p>')
open(os.path.join(SITE, "index.html"), "w").write('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Shoe factory: UMI real vs sim</title><style>%s</style></head><body><main>%s</main></body></html>' % (css, "\n".join(body)))
print("wrote index.html", os.path.getsize(os.path.join(SITE, "index.html")))
