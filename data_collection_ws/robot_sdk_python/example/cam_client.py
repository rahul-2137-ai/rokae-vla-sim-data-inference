"""Watch the robot's camera stream (head_cam, left_hand_cam, right_hand_cam, 640x480 at 30 fps).

    python cam_client.py                          # window with the three cameras side by side
    python cam_client.py --scale 0.5              # smaller window
    python cam_client.py --cameras head_cam       # only some cameras
    python cam_client.py --no-gui --seconds 5     # no window: print the frame rate of each camera

Start the simulator first (test/sim/sdk_bridge/run_sim.py). Press q or Esc to close the window.
In your own code, use robot_sdk.camera.CameraClient the same way:  img, header = client.get("head_cam")
"""
import argparse
import time

from robot_sdk.camera import CAMERA_NAMES, DEFAULT_HOST, DEFAULT_PORT, HEIGHT, WIDTH, CameraClient


def run_text(client, seconds):
    t_end = time.time() + seconds if seconds else float("inf")
    while time.time() < t_end:
        time.sleep(1.0)
        parts = []
        for name in client.cameras:
            frame = client.get(name, timeout=0)
            if frame is None:
                parts.append(f"{name} waiting")
            else:
                img, hdr = frame
                parts.append(f"{name} {client.fps(name):.1f} fps {img.shape[1]}x{img.shape[0]} tick {hdr['tick']}")
        print(" | ".join(parts), flush=True)


def run_window(client, scale, address):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"robot cameras - {address}")
    root.configure(bg="black")
    w, h = int(WIDTH * scale), int(HEIGHT * scale)
    panels = {}
    for col, name in enumerate(client.cameras):
        title = tk.Label(root, text=f"{name}: waiting...", fg="white", bg="black", font=("DejaVu Sans", 11))
        title.grid(row=0, column=col, sticky="w", padx=4)
        image = tk.Label(root, bg="gray15", width=w, height=h)
        image.grid(row=1, column=col, padx=4, pady=(0, 4))
        panels[name] = {"title": title, "image": image, "photo": None, "frame_id": None}

    def close(_event=None):
        root.destroy()

    def refresh():
        for name, p in panels.items():
            frame = client.get(name, timeout=0)
            if frame is None or frame[1]["frame_id"] == p["frame_id"]:
                continue
            img, hdr = frame
            pil = Image.fromarray(img)
            if scale != 1.0:
                pil = pil.resize((w, h), Image.BILINEAR)
            p["photo"] = ImageTk.PhotoImage(pil)          # keep a reference, or Tk shows nothing
            p["image"].configure(image=p["photo"], width=w, height=h)
            p["title"].configure(text=f"{name}   {client.fps(name):4.1f} fps   tick {hdr['tick']} ms")
            p["frame_id"] = hdr["frame_id"]
        root.after(10, refresh)

    root.bind("<Escape>", close)
    root.bind("q", close)
    root.protocol("WM_DELETE_WINDOW", close)
    refresh()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=DEFAULT_HOST, help="camera server address (default %(default)s)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="default %(default)s")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERA_NAMES), choices=CAMERA_NAMES)
    ap.add_argument("--scale", type=float, default=1.0, help="window scale (default %(default)s)")
    ap.add_argument("--no-gui", action="store_true", help="print frame rates instead of opening a window")
    ap.add_argument("--seconds", type=float, default=0.0, help="with --no-gui: stop after this long")
    args = ap.parse_args()

    client = CameraClient(args.host, args.port, args.cameras)
    try:
        if args.no_gui:
            run_text(client, args.seconds)
        else:
            try:
                run_window(client, args.scale, f"tcp://{args.host}:{args.port}")
            except Exception as e:
                if type(e).__name__ != "TclError":
                    raise
                raise SystemExit(f"cannot open a window ({e}); run with --no-gui on machines without a display")
    except KeyboardInterrupt:
        pass
    finally:
        client.close()


if __name__ == "__main__":
    main()
