"""High-curiosity observations of the primary display, processed in memory."""
import ctypes
from ctypes import wintypes
import json
import logging
from pathlib import Path
import threading
import time

KEY = "curiosity-screen-watch"
REGIONS = ("左上","中上","右上","左下","中下","右下")


def foreground_app():
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(user.GetForegroundWindow(), ctypes.byref(pid))
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid.value)
    if not handle:
        return "未知"
    try:
        name = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(name))
        if kernel.QueryFullProcessImageNameW(wintypes.HANDLE(handle),0,name,ctypes.byref(size)):
            return Path(name.value).name
        return "未知"
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


def observe():
    from PIL import Image, ImageGrab, ImageStat, ImageChops
    def frame():
        with ImageGrab.grab(all_screens=False) as image:
            return image.size, image.convert("L").resize((96,64),Image.Resampling.BOX)
    app = foreground_app()
    size, first = frame()
    time.sleep(0.35)
    end_size, second = frame()
    if size != end_size or app != foreground_app():
        raise RuntimeError("采样期间前台应用或分辨率发生变化")
    diff = ImageChops.difference(first,second)
    changes = []
    for i in range(6):
        x,y=(i%3)*32,(i//3)*32
        changes.append(round(ImageStat.Stat(diff.crop((x,y,x+32,y+32))).mean[0],2))
    peak=max(changes)
    return dict(app=app,primary_display=list(size),mean_brightness=round(ImageStat.Stat(second).mean[0],1),
                most_changed=REGIONS[changes.index(peak)] if peak>=1 else None,
                region_changes=changes,source="screen_pixels")


class ScreenWatch:
    def __init__(self, rt):
        self.rt=rt
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.loop,name="christus-screen-watch",daemon=True)
        self.next_try=0
        self.error=None

    def settings(self):
        row=self.rt.store.conn.execute("SELECT value FROM meta WHERE key=?",(KEY,)).fetchone()
        return json.loads(row[0]) if row else {"enabled":False,"threshold":0.65}

    def configure(self, enabled, threshold):
        if type(enabled) is not bool or type(threshold) not in (float,int) or not 0 < threshold <= 1:
            raise ValueError("invalid screen observation settings")
        with self.rt.lock:
            conn=self.rt.store.conn
            with conn:
                conn.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",
                             (KEY,json.dumps(dict(enabled=enabled,threshold=threshold))))

    def latest(self):
        row=self.rt.store.conn.execute("SELECT content FROM learning WHERE kind='curiosity-screen' ORDER BY id DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def tick(self):
        rt=self.rt
        with rt.lock:
            cfg=self.settings()
            if not cfg["enabled"] or rt.paused or time.monotonic()<self.next_try:
                return
            c=float(rt.adapter.subject.affect_values()["curiosity"])
            if c<cfg["threshold"]:
                return
            last=self.latest()
            if last and time.time()-last["at"]<300:
                return
            self.next_try=time.monotonic()+30
            evidence=observe()
            from preprocessing.text_features import encode
            text=json.dumps(evidence,ensure_ascii=False)
            rt.adapter.step_turn({"speaker":"local-tool","text":text,"intent":"inform","emotion":"no emotion"},encode(text,""))
            record=dict(at=time.time(),curiosity=c,threshold=cfg["threshold"],step=rt.adapter.subject.clock.step,observation=evidence)
            rt.store.add_learning(None,"curiosity-screen",record)
            rt.checkpoint()
            self.error=None

    def loop(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                self.error=str(exc)
                logging.getLogger(__name__).exception("screen observation failed")
            self.stop.wait(5)
