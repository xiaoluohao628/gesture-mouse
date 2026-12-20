# -*- coding: utf-8 -*-
"""
camera.py — 摄像头取帧
=====================

只干三件事：打开、取帧、把画面适配到目标尺寸。

适配用「等比缩放 + 中心裁剪」而不是直接 resize：
绝大多数摄像头输出 16:9（1280x720），游戏画面是 4:3（960x720），
直接 resize 会把画面横向压扁，手的横竖动作幅度在视觉上就不一致了。
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np


def fit_frame(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    """等比放大到盖满目标尺寸，再居中裁掉多出来的部分，保证不变形。"""
    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0:
        return np.zeros((h, w, 3), np.uint8)

    scale = max(w / fw, h / fh)
    nw, nh = int(round(fw * scale)), int(round(fh * scale))
    if (nw, nh) != (fw, fh):
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    x0 = max(0, (nw - w) // 2)
    y0 = max(0, (nh - h) // 2)
    return frame[y0 : y0 + h, x0 : x0 + w]


class Camera:
    WARMUP_FRAMES = 16          # 丢掉开头这些帧，等自动曝光稳定

    def __init__(self, cfg, index: Optional[int] = None):
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self.fail_count = 0
        if index is None:
            # 换台机器摄像头编号不一定还是 0：装了虚拟摄像头、外接 USB 摄像头
            # 都会把号占走。依次试几个，谁能出画面就用谁。
            tried = []
            for i in (cfg.CAMERA_INDEX, 0, 1, 2, 3):
                if i in tried:
                    continue
                tried.append(i)
                self._open(i)
                if self.cap is not None:
                    if i != cfg.CAMERA_INDEX:
                        print(f"[信息] 摄像头 {cfg.CAMERA_INDEX} 打不开，改用 {i}")
                    break
        else:
            self._open(index)

    def _open(self, index: int):
        if os.name == "nt":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)

        if not cap.isOpened():
            cap.release()
            return

        # 直接要游戏尺寸，不要 1280x720 再缩放：多出来的带宽白花，
        # 而且 16:9 还得裁边才能变 4:3。
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.FRAME_H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 缓冲区压到最小，降低手势延迟
        self.cap = cap

        # 预热：摄像头打开后自动曝光要爬 10 帧左右才稳，
        # 这期间画面先是全黑、然后严重过曝。不丢掉的话程序一启动
        # 就会拿一片死白去做识别，表现为「刚开就显示找不到手」。
        for _ in range(self.WARMUP_FRAMES):
            cap.read()

    @property
    def opened(self) -> bool:
        return self.cap is not None

    def read(self) -> Optional[np.ndarray]:
        """返回已镜像、已适配尺寸的 BGR 帧；读不到返回 None。"""
        if self.cap is None:
            return None

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.fail_count += 1
            if self.fail_count > 40:
                self.release()
            return None

        self.fail_count = 0
        if self.cfg.MIRROR:
            frame = cv2.flip(frame, 1)      # 镜像，否则手往左蛇往右
        return fit_frame(frame, self.cfg.FRAME_W, self.cfg.FRAME_H)

    def release(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
