"""관절 목표를 로봇 쪽 프로그램(ros/openarm_mimic_node.py)으로 보낸다. ROS 없이 UDP와 JSON만 쓴다.

로봇 쪽이 알려 준 실제 자세에서 가상 로봇을 다시 시작한 뒤에만 로봇이 따라온다.
연결이 끊겼다 이어지거나 로봇이 뒤처지면 로봇 쪽이 epoch 번호를 바꾸고, 여기서는 그 자세로 다시 맞춘다.
"""
import json
import socket

import numpy as np

from .arm import SIDES

PORT = 47800
SAY = {"follow": "로봇이 따라오는 중", "wait": "로봇 자세에 맞추는 중", "robot": "로봇 상태(/joint_states)가 안 들어옴",
       "controller": "로봇의 forward_position_controller가 꺼져 있음", "lag": "로봇이 뒤처져 다시 맞추는 중"}


def split(where):
    host, _, port = where.partition(":")
    return host, int(port or PORT)


class Link:
    def __init__(self, where):
        self.address = split(where)
        self.where = "{}:{}".format(*self.address)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.epoch, self.heard, self.seq, self.live, self.state = None, -1e9, 0, False, "로봇 쪽 프로그램을 기다리는 중"
        self._speed = None

    def _read(self):
        last = None
        while True:
            try:
                last = self.socket.recv(4096)
            except BlockingIOError:
                break
            except OSError:                     # 받는 쪽이 아직 없으면 거절 응답이 온다
                continue
        try:
            m = json.loads(last) if last else None
            if m is None or m["v"] != 1:
                return None
            for s in SIDES:
                q = m["q"][s] = np.array(m["q"][s], float)
                if q.shape != (7,) or not np.isfinite(q).all():
                    return None
            return m
        except (ValueError, KeyError, TypeError):
            return None

    def tick(self, mimic, now):
        if self._speed is None:
            self._speed = mimic.body.speed
        m = self._read()
        if m:
            self.heard = now
            if m["epoch"] != self.epoch:        # 로봇의 실제 자세에서 천천히 다시 시작한다
                self.epoch = m["epoch"]
                mimic.put(m["q"])
            mimic.body.limit(min(self._speed, 0.95 * float(m["speed"])))      # 로봇 쪽 제한보다 빠르면 길이 달라져 충돌 검사가 어긋난다
            self.live, self.state = m["state"] == "follow", SAY.get(m["state"], m["state"])
        elif now - self.heard > 1.0:
            self.epoch, self.live, self.state = None, False, "로봇 쪽 프로그램을 기다리는 중"
        self.seq += 1
        out = dict(v=1, epoch=self.epoch, seq=self.seq, q={s: mimic.body.q[s].round(5).tolist() for s in SIDES},
                   grip={s: round(mimic.body.grip[s], 5) for s in SIDES})
        try:
            self.socket.sendto(json.dumps(out).encode(), self.address)
        except OSError:
            pass
