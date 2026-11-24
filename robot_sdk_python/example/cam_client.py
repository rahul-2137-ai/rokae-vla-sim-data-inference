"""Watch the robot's camera stream (three cameras, 640x480 at 30 fps).

    python cam_client.py                          # window with the cameras the sim sends, side by side
    python cam_client.py --scale 0.5              # images at half size (default: as large as fits the screen)
    python cam_client.py --cameras umi_head_cam   # only some cameras
    python cam_client.py --robot rokae            # always the AR5's three panels ("waiting" until they stream)
    python cam_client.py --no-gui --seconds 5     # no window: print the frame rate of each camera

Cameras per robot (robot config's CAMERA_NAMES); by default the client shows whichever of them arrive:
    nero  (run_sim.py):    head_cam, left_hand_cam, right_hand_cam
    rokae (rokae_sim.sh):  umi_head_cam, left_hand_cam, right_hand_cam

Start the simulator first (test/sim/sdk_bridge/run_sim.py or ./rokae_sim.sh). Close the window with q, Esc or Ctrl+C.
The images are streamed at 640x480; on a screen too narrow for three of them side by side the window shows them smaller.
In your own code, use robot_sdk.camera.CameraClient the same way:
    client = CameraClient(cameras=rokae_config.CAMERA_NAMES);  img, header = client.get("umi_head_cam")
"""
import argparse
import signal
import time

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk.camera import DEFAULT_HOST, DEFAULT_PORT, HEIGHT, WIDTH, CameraClient


def all_camera_names():
    """Every camera name any robot's sim streams, head cameras first."""
    names = []
    for robot in ROBOTS:
        names += [n for n in load_robot_config(robot).CAMERA_NAMES if n not in names]
    return sorted(names, key=lambda n: (not n.endswith("head_cam"), names.index(n)))


def fit_scale(screen_w, screen_h, n_panels, margin_w=40, margin_h=120):
    """Largest image scale (at most 1) at which `n_panels` camera panels fit side by side on the screen; the margins
    leave room for window borders, the title bar and the desktop's panels."""
    pad, title_h = 8, 28                                    # per panel: 2 x 4 px padding; title row above the images
    return min(1.0, (screen_w - margin_w) / (n_panels * (WIDTH + pad)),
               (screen_h - margin_h) / (HEIGHT + title_h + pad))


def run_text(client, seconds, address, only_streaming):
    t_end = time.time() + seconds if seconds else float("inf")
    while time.time() < t_end:
        time.sleep(1.0)
        names = [n for n in client.cameras if not only_streaming or client.get(n, timeout=0) is not None]
        if not names:
            print(f"waiting for the camera stream at {address}", flush=True)
            continue
        parts = []
        for name in names:
            frame = client.get(name, timeout=0)
            if frame is None:
                parts.append(f"{name} waiting")
            else:
                img, hdr = frame
                parts.append(f"{name} {client.fps(name):.1f} fps {img.shape[1]}x{img.shape[0]} tick {hdr['tick']}")
        print(" | ".join(parts), flush=True)


def run_window(client, scale, address, only_streaming, n_panels):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    if scale is None:                                       # as large as fits: 640 px images x 3 need ~1950 px
        scale = fit_scale(root.winfo_screenwidth(), root.winfo_screenheight(), n_panels)
    w = int(round(WIDTH * scale)); h = int(round(w * HEIGHT / WIDTH))
    root.title(f"robot cameras - {address}" + ("" if (w, h) == (WIDTH, HEIGHT) else f" - shown at {w}x{h}"))
    root.configure(bg="black")
    # a Label without an image takes width/height in characters, not pixels: an empty 640 x 480 panel then filled the
    # screen and pushed the other cameras out of sight. Every panel starts with this blank image instead.
    root.blank = tk.PhotoImage(width=w, height=h)
    status = tk.Label(root, text=f"waiting for the camera stream at {address} ...", fg="white", bg="black",
                      font=("DejaVu Sans", 11))
    panels = {}

    def add_panel(name):
        title = tk.Label(root, text=f"{name}: waiting...", fg="white", bg="black", font=("DejaVu Sans", 11))
        image = tk.Label(root, image=root.blank, bg="gray15", borderwidth=0)
        panels[name] = {"title": title, "image": image, "photo": None, "frame_id": None}
        status.grid_remove()
        for col, n in enumerate(n for n in client.cameras if n in panels):      # keep the cameras in a fixed order
            panels[n]["title"].grid(row=0, column=col, sticky="w", padx=4)
            panels[n]["image"].grid(row=1, column=col, padx=4, pady=(0, 4))

    if only_streaming:
        status.grid(row=0, column=0, padx=20, pady=20)      # panels appear as their cameras start streaming
    else:
        for name in client.cameras:
            add_panel(name)

    def close(_event=None):
        root.destroy()

    # Ctrl+C: Python's own handler raised KeyboardInterrupt inside refresh(), where Tk prints it and carries on.
    # Note the request instead and close from refresh().
    interrupted = []
    signal.signal(signal.SIGINT, lambda *_: interrupted.append(True))

    def refresh():
        if interrupted:
            close()
            return
        for name in client.cameras:
            frame = client.get(name, timeout=0)
            if frame is None:
                continue
            if name not in panels:
                add_panel(name)
            p = panels[name]
            if frame[1]["frame_id"] == p["frame_id"]:
                continue
            img, hdr = frame
            pil = Image.fromarray(img)
            if pil.size != (w, h):
                pil = pil.resize((w, h), Image.BILINEAR)
            p["photo"] = ImageTk.PhotoImage(pil)          # keep a reference, or Tk shows nothing
            p["image"].configure(image=p["photo"])
            p["title"].configure(text=f"{name}   {img.shape[1]}x{img.shape[0]}   {client.fps(name):4.1f} fps   "
                                      f"tick {hdr['tick']} ms")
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
    ap.add_argument("--robot", choices=ROBOTS, default=None,
                    help="show this robot's cameras, also those not streaming yet "
                         "(default: whichever cameras the sim sends)")
    ap.add_argument("--cameras", nargs="+", default=None, help="only these cameras")
    ap.add_argument("--scale", type=float, default=None,
                    help="image scale in the window, 1 = 640x480 (default: as large as fits the screen)")
    ap.add_argument("--no-gui", action="store_true", help="print frame rates instead of opening a window")
    ap.add_argument("--seconds", type=float, default=0.0, help="with --no-gui: stop after this long")
    args = ap.parse_args()
    known = list(load_robot_config(args.robot).CAMERA_NAMES) if args.robot else all_camera_names()
    cameras = args.cameras or known
    unknown = [c for c in cameras if c not in known]
    if unknown:
        ap.error(f"{args.robot or 'the sims'} stream {', '.join(known)}; not {', '.join(unknown)}")
    only_streaming = args.robot is None and args.cameras is None
    address = f"tcp://{args.host}:{args.port}"

    client = CameraClient(args.host, args.port, cameras)
    try:
        if args.no_gui:
            run_text(client, args.seconds, address, only_streaming)
        else:
            try:
                n_panels = len(cameras) if not only_streaming else max(
                    len(load_robot_config(r).CAMERA_NAMES) for r in ROBOTS)       # the sims send 3 cameras each
                run_window(client, args.scale, address, only_streaming, n_panels)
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
