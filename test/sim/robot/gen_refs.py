"""Gemini reference images for the robot design.  python3 gen_refs.py <name> "<view prompt>" [extra input images...]"""
import sys, os, json, base64, urllib.request, mimetypes
H = os.path.dirname(os.path.abspath(__file__))
KEY = open(os.path.join(H, "..", ".secrets", "gemini_api_key")).read().strip()
MODEL = "gemini-3-pro-image"
DESIGN = """Design a photorealistic, manufacturable semi-humanoid bimanual mobile robot for factory work. Combine EXACTLY:
(1) MOBILE BASE + LIFT: the i2rt LinearBot (first input image: real CAD render) — square ~0.45 m swerve-drive base with 4 steerable casters, rounded vertical edges, panel seams, front e-stop and status LEDs, and a single fixed vertical aluminium-extrusion LINEAR RAIL column (~1.3 m tall) with triangular truss gussets at its foot. Restyle the base in matte charcoal/black anodised aluminium (not blue). The lift is a CARRIAGE that slides on the rail (NOT telescopic): visible rail grooves, carriage plates on the rail, a cable drag-chain running beside the column, motor housing on top of the column.
(2) CHEST / SHOULDERS: mounted on the front of the carriage, a compact machined matte-black chest/shoulder block in the style of the second input image (the 'RC' unit: sculpted machined yoke with chamfered faces and round shoulder housings on each side). Human proportions: ~0.40 m between shoulders, chest ~0.25 m deep. No logo text (leave a small blank badge area).
(3) ARMS: two AgileX NERO 7-DOF arms (third input image: their real geometry — white and black shells, black joint actuators, red YUBI two-finger grippers at the wrists), mounted laterally out of the shoulder housings and hanging down/forward like human arms (semi-humanoid), NOT pointing up from a tabletop.
Overall: realistic engineering product, believable fasteners, cable routing, consistent scale (~1.6 m tall with carriage mid-travel). Neutral light-grey studio background, soft studio lighting, no people, no text."""
def part(p):
    return {"inline_data": {"mime_type": mimetypes.guess_type(p)[0] or "image/png", "data": base64.b64encode(open(p, "rb").read()).decode()}}
name, view = sys.argv[1], sys.argv[2]; extra = sys.argv[3:]
imgs = [os.path.join(H, "ref_src", f) for f in ("linearbot_render_0.png", "user_chest_reference.png", "nero_arms_render.png")] + extra
body = {"contents": [{"role": "user", "parts": [part(p) for p in imgs] + [{"text": DESIGN + "\n\nVIEW TO GENERATE: " + view}]}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"], "imageConfig": {"aspectRatio": "4:3", "imageSize": "2K"}}}
req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": KEY})
res = json.load(urllib.request.urlopen(req, timeout=300))
n = 0
for c in res.get("candidates", []):
    for p in c.get("content", {}).get("parts", []):
        if "inlineData" in p or "inline_data" in p:
            d = p.get("inlineData") or p.get("inline_data"); ext = "png" if "png" in d.get("mimeType", d.get("mime_type", "")) else "jpg"
            open(os.path.join(H, "refs", f"{name}.{ext}"), "wb").write(base64.b64decode(d["data"])); n += 1
        elif "text" in p: print("TEXT:", p["text"][:200])
print("saved", n, name, "| finish:", [c.get("finishReason") for c in res.get("candidates", [])])
