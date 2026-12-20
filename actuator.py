# -*- coding: utf-8 -*-
"""
actuator.py — 执行器
====================

把手势算出来的「光标坐标 + 按键事件」变成真实的系统动作。

分成两层：
  接口 BaseActuator  —— 后面接手机时，只要再写一个实现，上面三层一行不用改
  WinMouse          —— 用 user32 直接注入，零第三方依赖（不用 pyautogui）

为什么不用 pyautogui：
  它默认每个动作后 sleep 0.1 秒，30fps 的光标更新会被拖成 10fps；
  而且它内部包了一层屏幕截图做安全校验，每次移动都多一次全屏拷贝。
  这里直接调 SetCursorPos + mouse_event，单次开销是微秒级。

DPI 是个很容易踩的坑：Windows 默认给非 DPI-aware 进程返回「逻辑分辨率」
（比如 150% 缩放下 1920x1080 会报成 1280x720），而 SetCursorPos 吃的是
物理像素。不先声明 DPI 感知，光标就只能在对角线一半的范围内活动。
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional

IS_WIN = os.name == "nt"

if IS_WIN:
    user32 = ctypes.windll.user32
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = ctypes.c_int
    user32.mouse_event.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
    ]
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
else:
    user32 = None

# 虚拟键码
VK_ESC = 0x1B
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120


def enable_dpi_awareness():
    """必须在创建任何窗口之前调用，否则拿到的屏幕尺寸是缩放过的小尺寸。"""
    if not IS_WIN:
        return
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


def screen_size() -> tuple:
    """主显示器物理像素尺寸。"""
    if not IS_WIN:
        return (1920, 1080)
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def dpi_scale() -> float:
    """
    系统缩放比例（1.0 = 100%，2.0 = 200%）。

    高 DPI 屏必须知道这个值，否则界面按物理像素画出来只有实际一半大，
    在 2880x1800 @200% 的屏上会变成一个小方框。
    """
    if not IS_WIN:
        return 1.0
    try:
        hdc = user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)   # LOGPIXELSX
        user32.ReleaseDC(0, hdc)
        return max(1.0, min(3.0, float(dpi) / 96.0))
    except Exception:
        return 1.0


def key_down(vk: int) -> bool:
    """
    全局按键状态，窗口没有焦点也能读到。

    这是急停能生效的前提：cv2.waitKey 只在窗口有焦点时管用，
    而光标失控的时候你多半正在别的窗口上疯狂点，根本没焦点。
    """
    if not IS_WIN:
        return False
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


# --------------------------------------------------------------------------
# 接口
# --------------------------------------------------------------------------
class BaseActuator:
    kind = "base"

    def move(self, x: int, y: int):
        raise NotImplementedError

    def click_down(self, button: str = "left"):
        raise NotImplementedError

    def click_up(self, button: str = "left"):
        raise NotImplementedError

    def scroll(self, notches: int):
        raise NotImplementedError

    def release_all(self):
        raise NotImplementedError

    def close(self):
        self.release_all()


class ShadowActuator(BaseActuator):
    """
    影子模式：只记录，不注入。

    第一次跑务必用它。屏幕上会画出光标落点，你肉眼确认轨迹对了，
    再按 F8 切到真实控制。光标接管电脑这件事，值得多看两眼再放手。
    """

    kind = "shadow"

    def __init__(self):
        self.down = {"left": False, "right": False}
        self.last = (0, 0)
        self.events = 0

    def move(self, x: int, y: int):
        self.last = (int(x), int(y))

    def click_down(self, button: str = "left"):
        if not self.down.get(button, False):
            self.down[button] = True
            self.events += 1

    def click_up(self, button: str = "left"):
        if self.down.get(button, False):
            self.down[button] = False
            self.events += 1

    def scroll(self, notches: int):
        self.events += abs(int(notches))

    def release_all(self):
        self.down = {"left": False, "right": False}


class WinMouse(BaseActuator):
    """真实注入。"""

    kind = "windows"

    def __init__(self):
        self._lx = -1
        self._ly = -1
        self._left = False
        self._right = False

    def move(self, x: int, y: int):
        x, y = int(x), int(y)
        if x == self._lx and y == self._ly:
            return                      # 坐标没变就别发系统调用
        user32.SetCursorPos(x, y)
        self._lx, self._ly = x, y

    def click_down(self, button: str = "left"):
        if button == "left":
            if not self._left:
                user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, None)
                self._left = True
        else:
            if not self._right:
                user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, None)
                self._right = True

    def click_up(self, button: str = "left"):
        if button == "left":
            if self._left:
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, None)
                self._left = False
        else:
            if self._right:
                user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, None)
                self._right = False

    def scroll(self, notches: int):
        if not notches:
            return
        delta = int(notches) * WHEEL_DELTA
        user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta & 0xFFFFFFFF, None)

    def release_all(self):
        """任何异常退出路径都要走到这里，否则会留下一个按住不放的键。"""
        for b in ("left", "right"):
            try:
                self.click_up(b)
            except Exception:
                pass


def make_actuator(real: bool) -> BaseActuator:
    if real and IS_WIN:
        return WinMouse()
    return ShadowActuator()
