"""Generate reference textures with Gemini image models (key read at runtime from sim/.secrets, never stored).
python3 scripts/gen_textures.py [name ...]   -> assets/gen/<name>.png
"""
import base64, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KEYFILE = os.path.join(ROOT, "sim", ".secrets", "gemini_api_key")
OUT = os.path.join(ROOT, "assets", "gen")
MODEL = "gemini-3-pro-image"
FLAT = (" Flat print-ready artwork only: orthographic, fills the entire frame edge to edge, no box, no mockup, "
        "no perspective, no shadows, no background outside the artwork. Do not use any real brand names or logos.")
JOBS = {
    "box_lid_top": ("16:9", "Children's shoe box lid top artwork. Royal blue background, a bright golden-yellow curved swoosh "
                    "across the lower right, a cute friendly cartoon puppy with big eyes wearing tiny sneakers on the left, "
                    "little white stars and dots, and the made-up playful brand word 'TINY STEPS' in bold rounded white "
                    "letters with a yellow outline." + FLAT),
    "box_side_long": ("21:9", "Long side panel artwork of a children's shoe box. Golden-yellow background, a dark royal-blue "
                      "horizontal band across the top third with small white stars, a small round cartoon puppy face badge "
                      "on the left, the made-up word 'TINY STEPS' in blue rounded letters in the middle, small playful "
                      "footprints along the bottom." + FLAT),
    "box_end": ("16:9", "Short end panel artwork of a children's shoe box. Golden-yellow background with a dark blue band at "
                "the top, a round blue badge with a white cartoon paw print on the left half, the right half plain "
                "yellow." + FLAT),
    "box_lid_side": ("21:9", "Narrow rim strip artwork for a shoe box lid. Royal blue background with a thin golden-yellow "
                     "stripe along the bottom edge and tiny white stars repeating." + FLAT),
    "knit_tile": ("1:1", "A seamless repeating texture swatch of light grey knitted mesh fabric, like a modern running shoe "
                  "upper: small diamond cells and fine knit ribs, viewed straight on, even soft lighting, the fabric "
                  "fills the whole square image."),
    "table_top": ("21:9", "Top-down orthographic photograph of an old, worn laminated plywood workbench top in a small Indian "
                  "shoe factory: light beige-grey laminate with many fine scratches, a few dark coffee and glue stains, "
                  "blue and black marker scribbles and tally marks, two strips of yellowed packing-tape residue, scuffed "
                  "grime near the long edges. Even diffuse lighting, no objects on it, the surface fills the entire frame "
                  "edge to edge, no table edges visible."),
}


def gen(name):
    aspect, prompt = JOBS[name]
    key = open(KEYFILE).read().strip()
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect}}}
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % MODEL,
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    cand = d["candidates"][0]
    if "parts" not in cand.get("content", {}):
        raise RuntimeError("no parts, finishReason=%s" % cand.get("finishReason"))
    for part in cand["content"]["parts"]:
        if "inlineData" in part:
            raw = base64.b64decode(part["inlineData"]["data"])
            ext = ".png" if "png" in part["inlineData"].get("mimeType", "png") else ".jpg"
            p = os.path.join(OUT, name + ext)
            open(p, "wb").write(raw)
            return "%s -> %s (%d KB)" % (name, p, len(raw) // 1024)
    return "%s: no image in response" % name


os.makedirs(OUT, exist_ok=True)
names = sys.argv[1:] or list(JOBS)
with ThreadPoolExecutor(6) as ex:
    def safe(n):
        for attempt in range(3):
            try:
                return gen(n)
            except Exception as e:
                err = repr(e)[:200]
        return "%s failed: %s" % (n, err)
    for r in ex.map(safe, names):
        print(r)
