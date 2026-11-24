"""Press a key in the newest top-level window of an X display (XTest via ctypes). Test helper: use it only on a
private display (Xvfb), never on someone's desktop, where the key would go to whatever window has focus."""
import ctypes
import time

_x11 = ctypes.CDLL("libX11.so.6")
_xtst = ctypes.CDLL("libXtst.so.6")
_x11.XOpenDisplay.restype = ctypes.c_void_p
_x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
_x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
_x11.XStringToKeysym.restype = ctypes.c_ulong
_x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
_x11.XKeysymToKeycode.restype = ctypes.c_ubyte
_x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_x11.XDefaultRootWindow.restype = ctypes.c_ulong
_x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
_x11.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                            ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
                            ctypes.POINTER(ctypes.c_uint)]
_x11.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
_x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
_xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
_xtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]


def press_key(display: str, keysym: str = "BackSpace", wait_for_window: float = 30.0):
    dpy = _x11.XOpenDisplay(display.encode())
    if not dpy:
        raise RuntimeError(f"cannot open X display {display}")
    try:
        root = _x11.XDefaultRootWindow(dpy)
        t_end = time.time() + wait_for_window
        while True:
            r, p, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_uint()
            children = ctypes.POINTER(ctypes.c_ulong)()
            _x11.XQueryTree(dpy, root, ctypes.byref(r), ctypes.byref(p), ctypes.byref(children), ctypes.byref(n))
            if n.value:
                break
            if time.time() > t_end:
                raise RuntimeError(f"no window appeared on {display}")
            time.sleep(0.5)
        window = children[n.value - 1]
        _x11.XSetInputFocus(dpy, window, 1, 0)
        _xtst.XTestFakeMotionEvent(dpy, -1, 200, 200, 0)
        _x11.XSync(dpy, 0)
        time.sleep(0.2)
        code = _x11.XKeysymToKeycode(dpy, _x11.XStringToKeysym(keysym.encode()))
        _xtst.XTestFakeKeyEvent(dpy, code, 1, 0); _x11.XSync(dpy, 0)
        time.sleep(0.05)
        _xtst.XTestFakeKeyEvent(dpy, code, 0, 0); _x11.XSync(dpy, 0)
    finally:
        _x11.XCloseDisplay(dpy)
