# -*- coding: utf-8 -*-
"""
main.py — 主循环
================

    摄像头 → 追踪 → 手势状态机 → 坐标映射 → 执行器 → 界面

三个和「安全」有关的设计，都在这个文件里：

1. 默认影子模式。启动时只画不控，按 F8 才真正接管鼠标。
2. ESC 用全局按键轮询（GetAsyncKeyState），不依赖窗口焦点。
   光标失控的时候你多半正在别的窗口上，cv2.waitKey 收不到键。
3. 任何退出路径都走 finally 里的 release_all()，
   不会给你留下一个「一直按住左键」的状态。
"""

from __future__ import annotations

import time

import cv2

from actuator import (
    VK_ESC,
    VK_F8,
    VK_F9,
    ShadowActuator,
    WinMouse,
    dpi_scale,
    enable_dpi_awareness,
    key_down,
    screen_size,
)
from camera import Camera
from config import CFG
from gesture import MODE_IDLE, MODE_MOVE, MODE_SCROLL, GestureEngine
from mapping import CursorMapper
from track import MEDIAPIPE_ERR, MEDIAPIPE_OK, HandTracker
from view import View


def main() -> int:
    # 必须在任何窗口创建之前，否则拿到的屏幕尺寸是缩放过的小尺寸
    enable_dpi_awareness()
    cfg = CFG

    if not MEDIAPIPE_OK:
        print(f"[错误] MediaPipe 不可用：{MEDIAPIPE_ERR}")
        print("       pip install mediapipe")
        return 1

    sw, sh = screen_size()
    dpi = dpi_scale()
    # 高 DPI 屏上按物理像素画会小一半，按缩放系数重画一遍，字才清晰
    ui = 1.5 if dpi >= 1.4 else 1.0
    print(f"[信息] 屏幕 {sw} x {sh}　系统缩放 {dpi * 100:.0f}%　界面 {ui:.1f} 倍")

    cam = Camera(cfg)
    if not cam.opened:
        print("[错误] 摄像头打不开，检查是否被其他程序占用。")
        return 1

    tracker = HandTracker(cfg)
    if not tracker.available:
        print("[错误] 手部模型加载失败。")
        cam.release()
        return 1

    engine = GestureEngine(cfg)
    mapper = CursorMapper(cfg, sw, sh)
    view = View(cfg, sw, sh, ui)

    real = not cfg.SHADOW_ON_START
    act = WinMouse() if real else ShadowActuator()

    cv2.namedWindow(cfg.WINDOW, cv2.WINDOW_AUTOSIZE)

    print()
    print("手势：   只伸食指 = 移动光标")
    print("         食指 + 小指 = 暂停锁定（手可以随便收回、重新摆位）")
    print("         拇指捏食指 = 左键（捏住不放就是拖拽）")
    print("         拇指捏中指 = 右键")
    print("         食指 + 中指 = 滚轮（光标冻结，手上下移动）")
    print("         握拳       = 抬起鼠标，光标冻住，可重新摆位或放下手")
    print("         张开五指   = 搁手，光标冻结")
    print()
    print(f"当前：{'实控中' if real else '影子模式（只画不控）'}")
    print("按键：F8 切换实控 · F9 绝对/相对 · ESC 退出")
    print()

    last = time.perf_counter()
    fps = 0.0
    last_mode = MODE_IDLE
    blank = 0

    esc_latch = f8_latch = f9_latch = False

    try:
        while True:
            frame_bgr = cam.read()
            if frame_bgr is None:
                blank += 1
                if blank > 120:
                    print("[错误] 摄像头连续读不到画面，退出。")
                    break
                time.sleep(0.005)
                continue
            blank = 0

            frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            now = time.perf_counter()
            dt = min(0.10, max(1e-3, now - last))
            last = now
            fps = 0.9 * fps + 0.1 / dt if fps > 0 else 1.0 / dt

            # ---------------- 识别 ----------------
            hand = tracker.process(frame)
            st = engine.update(hand, now)

            # 模式一变就重新锚定，否则切换那一帧会吃到一大截位移
            if st.mode != last_mode:
                mapper.reset_anchor()
                last_mode = st.mode

            # 捏着的时候锁住光标：捏合动作本身会让手位移，不锁就点不准。
            # pre_lock 是提前量——拇指刚开始往食指靠就冻住，等确认按下已经晚了。
            mapper.set_lock(st.left_down or st.right_down or st.pre_lock)

            # ---------------- 移动 / 滚动 ----------------
            if st.mode == MODE_MOVE:
                x, y = mapper.update(st.point, dt, cfg.FRAME_W, cfg.FRAME_H)
                act.move(x, y)
            elif st.mode == MODE_SCROLL:
                n = mapper.scroll(st.point)
                if n:
                    act.scroll(n)
            else:
                mapper.update(None, dt, cfg.FRAME_W, cfg.FRAME_H)

            # ---------------- 点击 ----------------
            if st.left_event == "down":
                act.click_down("left")
            elif st.left_event == "up":
                act.click_up("left")

            if st.right_event == "down":
                act.click_down("right")
            elif st.right_event == "up":
                act.click_up("right")

            # ---------------- 界面 ----------------
            view.set_points(engine.last_points)
            canvas = view.compose(frame, st, mapper, real, fps)
            cv2.imshow(cfg.WINDOW, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

            # ---------------- 全局热键（不依赖窗口焦点） ----------------
            esc = key_down(VK_ESC)
            if esc and not esc_latch:
                esc_latch = True
                break
            esc_latch = esc

            f8 = key_down(VK_F8)
            if f8 and not f8_latch:
                act.release_all()
                real = not real
                act = WinMouse() if real else ShadowActuator()
                mapper.reset_anchor()
                print(f"[切换] {'实控中' if real else '影子模式（只画不控）'}")
            f8_latch = f8

            f9 = key_down(VK_F9)
            if f9 and not f9_latch:
                mapper.absolute = not mapper.absolute
                mapper.reset_anchor()
                print(f"[切换] {'绝对定位' if mapper.absolute else '相对定位（触控板式）'}")
            f9_latch = f9

            # ---------------- 窗口 ----------------
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if cv2.getWindowProperty(cfg.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        # 任何路径退出都要松键，不然会留下一个按住不放的鼠标
        try:
            act.release_all()
        except Exception:
            pass
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
