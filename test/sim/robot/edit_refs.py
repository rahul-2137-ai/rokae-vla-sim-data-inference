"""Photoreal edit of true-geometry renders.  python3 edit_refs.py <out_name> <base_render> [chest_design_ref]"""
import sys, os, json, base64, urllib.request, mimetypes
H = os.path.dirname(os.path.abspath(__file__)); KEY = open(os.path.join(H, "..", ".secrets", "gemini_api_key")).read().strip()
MODEL = "gemini-3-pro-image"
out, base = sys.argv[1], sys.argv[2]; design = sys.argv[3] if len(sys.argv) > 3 else None
TXT = """The FIRST image is an exact CAD render of a real robot assembly. Turn it into a PHOTOREALISTIC studio product photo while keeping the geometry, pose, proportions and camera framing EXACTLY as in the render:
- KEEP UNCHANGED: the blue i2rt LinearBot mobile base with its 4 swerve casters, the grey aluminium linear-rail column with truss gussets and the motor block on top (real product: give it realistic anodised aluminium, blue powder-coated panels, rubber wheels). Keep its original shape and colours.
- KEEP UNCHANGED: both AgileX NERO 7-DOF arms exactly as rendered (white and black shells, black actuators, 'NERO'/'AgileX' markings, joint positions and pose) and the red YUBI two-finger grippers.
- REPLACE ONLY the plain grey placeholder box between the two arm shoulders: make it a SLEEK, SLIM machined chest/shoulder yoke that carries both Nero arm bases and rides on the lift carriage (carriage plate clamped on the rail behind it). It must be compact: no wider than the gap between the two Nero shoulder housings, slim and tapered, proportioned to the Nero arms (not bulky, not a big torso). Matte black anodised aluminium with chamfered machined facets, flush fasteners, a thin dark-grey accent line, small blank badge, cable entry into a drag chain along the rail.
Neutral light-grey seamless studio background, soft key light + rim light, no people, no text overlays."""
if design:
    TXT += "\nThe SECOND image is a close crop of the approved chest design: reproduce THAT chest (shape, facets, materials) on this robot. The camera angle, framing, zoom and pose MUST follow the FIRST image exactly (do not copy the framing of the second image)."
def part(p): return {"inline_data": {"mime_type": mimetypes.guess_type(p)[0] or "image/png", "data": base64.b64encode(open(p, "rb").read()).decode()}}
imgs = [base] + ([design] if design else [])
body = {"contents": [{"role": "user", "parts": [part(p) for p in imgs] + [{"text": TXT}]}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"], "imageConfig": {"aspectRatio": "4:3", "imageSize": "2K"}}}
req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "x-goog-api-key": KEY})
res = json.load(urllib.request.urlopen(req, timeout=400)); n = 0
for c in res.get("candidates", []):
    for p in c.get("content", {}).get("parts", []):
        d = p.get("inlineData") or p.get("inline_data")
        if d: open(os.path.join(H, "refs_v2", out + ".jpg"), "wb").write(base64.b64decode(d["data"])); n += 1
print("saved", n, out)
