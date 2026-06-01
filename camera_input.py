import platform
import time
from math import hypot

import cv2
import pygame

from settings import BASE_WIDTH, BASE_HEIGHT, CAMERA_FPS

try:
    import mediapipe as mp
except Exception:
    mp = None


def dist(a, b):
    return hypot(a.x - b.x, a.y - b.y)


class SimplePoint:
    def __init__(self, x=0.0, y=0.0):
        self.x = x
        self.y = y


def avg_point(points):
    return SimplePoint(
        sum(p.x for p in points) / len(points),
        sum(p.y for p in points) / len(points),
    )


class FingerDetector:
    def __init__(self):
        self.cap = None
        self.hands = None
        self.available = False

        self.last_frame_rgb = None
        self.last_landmarks = None
        self.current_raw_input = None
        self.status = "CAMERA OFF"

        self.last_folded = self._empty_folded()

        self.prev_thumb_rel = None
        self.prev_thumb_to_palm = None
        self.prev_thumb_to_index = None

        # 손가락 판정 안정화용 상태값
        # - 엄지(DO)는 오인식이 잦아서 더 보수적으로 처리
        # - LA/SI 조합은 두 손가락이 약간 늦게 접혀도 자연스럽게 인정
        self.last_finger_fold_times = {
            "thumb": 0.0,
            "index": 0.0,
            "middle": 0.0,
            "ring": 0.0,
            "pinky": 0.0,
        }
        self.combo_grace_seconds = 0.10

        self._last_camera_time = 0.0
        self._last_return = (self.status, None, None, self.last_folded)

        self._init_camera()
        self._init_mediapipe()

    def _camera_candidates(self):
        system = platform.system()

        if system == "Darwin":
            return [
                (0, cv2.CAP_AVFOUNDATION),
                (0, cv2.CAP_ANY),
                (1, cv2.CAP_AVFOUNDATION),
                (1, cv2.CAP_ANY),
            ]

        if system == "Windows":
            return [
                (0, cv2.CAP_DSHOW),
                (1, cv2.CAP_DSHOW),
                (2, cv2.CAP_DSHOW),
                (0, cv2.CAP_MSMF),
                (1, cv2.CAP_MSMF),
                (2, cv2.CAP_MSMF),
                (0, cv2.CAP_ANY),
            ]

        return [
            (0, cv2.CAP_ANY),
            (1, cv2.CAP_ANY),
            (2, cv2.CAP_ANY),
        ]

    def _init_camera(self):
        self.available = False
        self.cap = None

        try:
            for index, backend in self._camera_candidates():
                cap = cv2.VideoCapture(index, backend)

                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)

                    ok, frame = cap.read()

                    if ok and frame is not None:
                        self.cap = cap
                        self.available = True
                        self.status = "CAMERA READY"
                        return

                try:
                    if cap:
                        cap.release()
                except Exception:
                    pass

            self.status = "CAMERA OFF"
            self.available = False

        except Exception:
            self.status = "CAMERA OFF"
            self.available = False

    def _init_mediapipe(self):
        if mp is None:
            self.available = False
            self.status = "CAMERA OFF"
            return

        try:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            )
        except Exception:
            self.hands = None
            self.available = False
            self.status = "CAMERA OFF"

    def reconnect(self):
        self.release()

        self.cap = None
        self.hands = None
        self.available = False
        self.status = "CAMERA OFF"
        self.last_frame_rgb = None
        self.last_landmarks = None
        self.current_raw_input = None
        self.last_folded = self._empty_folded()
        self._reset_thumb_history()
        self._reset_finger_times()

        self._init_camera()
        self._init_mediapipe()

        self._last_return = (self.status, None, None, self.last_folded)
        return self.available

    def release(self):
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass

        try:
            if self.hands:
                self.hands.close()
        except Exception:
            pass

    def _empty_folded(self):
        return {
            "thumb": False,
            "thumb_back": False,
            "index": False,
            "middle": False,
            "ring": False,
            "pinky": False,
        }

    def _reset_thumb_history(self):
        self.prev_thumb_rel = None
        self.prev_thumb_to_palm = None
        self.prev_thumb_to_index = None

    def _reset_finger_times(self):
        self.last_finger_fold_times = {
            "thumb": 0.0,
            "index": 0.0,
            "middle": 0.0,
            "ring": 0.0,
            "pinky": 0.0,
        }

    def _finger_fold_state(self, lm):
        wrist = lm[0]

        thumb_tip = lm[4]
        thumb_ip = lm[3]
        thumb_mcp = lm[2]

        index_mcp = lm[5]
        middle_mcp = lm[9]
        ring_mcp = lm[13]
        pinky_mcp = lm[17]

        palm_center = avg_point([wrist, index_mcp, middle_mcp, ring_mcp, pinky_mcp])
        hand_scale = max(0.05, dist(wrist, middle_mcp))

        thumb_to_palm = dist(thumb_tip, palm_center) / hand_scale
        thumb_to_index = dist(thumb_tip, index_mcp) / hand_scale
        thumb_tip_to_mcp = dist(thumb_tip, thumb_mcp)
        thumb_ip_to_mcp = max(0.001, dist(thumb_ip, thumb_mcp))
        thumb_short = thumb_tip_to_mcp / thumb_ip_to_mcp

        # 엄지는 손 각도와 카메라 위치에 따라 접힌 것처럼 오인식되기 쉽다.
        # 최종 버전에서는 DO가 계속 켜지는 현상을 막기 위해
        # 엄지 판정을 매우 보수적으로 처리한다.
        #
        # 핵심 원칙:
        # 1) 엄지가 손바닥 안쪽으로 확실히 들어온 경우만 DO 후보로 본다.
        # 2) 엄지 길이 비율까지 함께 확인해 "살짝 안쪽에 있는 엄지"는 제외한다.
        # 3) 조건이 애매하면 DO가 아니라 입력 없음(None)으로 보내는 것이 낫다.
        thumb_deep_palm = thumb_to_palm < 0.58
        thumb_deep_index = thumb_to_index < 0.56
        thumb_clearly_short = thumb_short < 0.92
        thumb_moderate_palm = thumb_to_palm < 0.63
        thumb_moderate_index = thumb_to_index < 0.61

        thumb_folded = (
            (thumb_deep_palm and thumb_deep_index)
            or (thumb_deep_palm and thumb_clearly_short)
            or (thumb_deep_index and thumb_clearly_short)
            or (thumb_moderate_palm and thumb_moderate_index and thumb_clearly_short)
        )

        thumb_rel = (
            (thumb_tip.x - wrist.x) / hand_scale,
            (thumb_tip.y - wrist.y) / hand_scale,
        )

        thumb_move_event = False

        if self.prev_thumb_rel is not None:
            dx = thumb_rel[0] - self.prev_thumb_rel[0]
            dy = thumb_rel[1] - self.prev_thumb_rel[1]
            move_amount = hypot(dx, dy)

            palm_delta = self.prev_thumb_to_palm - thumb_to_palm
            index_delta = self.prev_thumb_to_index - thumb_to_index

            if move_amount > 0.18 or palm_delta > 0.045 or index_delta > 0.045:
                thumb_move_event = True

        self.prev_thumb_rel = thumb_rel
        self.prev_thumb_to_palm = thumb_to_palm
        self.prev_thumb_to_index = thumb_to_index

        index_folded = lm[8].y > lm[6].y
        middle_folded = lm[12].y > lm[10].y
        ring_folded = lm[16].y > lm[14].y
        pinky_folded = lm[20].y > lm[18].y

        return {
            "thumb": thumb_folded,
            "thumb_back": thumb_move_event,
            "index": index_folded,
            "middle": middle_folded,
            "ring": ring_folded,
            "pinky": pinky_folded,
        }

    def _note_from_folds(self, f, now):
        # 현재 접힌 손가락 시간을 갱신한다.
        for name in self.last_finger_fold_times:
            if f.get(name, False):
                self.last_finger_fold_times[name] = now

        def recent(name):
            return now - self.last_finger_fold_times.get(name, 0.0) <= self.combo_grace_seconds

        # 조합노트는 두 손가락이 완전히 같은 프레임에 접히지 않아도
        # 0.10초 이내에 같이 접히면 인정한다. 손가락 인식 지연 보정용이다.
        la_combo = (
            not f["ring"]
            and not f["pinky"]
            and ((f["index"] and recent("middle")) or (f["middle"] and recent("index")))
        )
        if la_combo:
            return "LA"

        si_combo = (
            not f["index"]
            and not f["middle"]
            and ((f["ring"] and recent("pinky")) or (f["pinky"] and recent("ring")))
        )
        if si_combo:
            return "SI"

        # DO는 엄지 단독 입력일 때만 인정한다.
        # 애매한 엄지 상태나 다른 손가락과 섞인 상태는 입력 없음으로 처리한다.
        if f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "DO"

        if f["index"] and not f["thumb"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "RE"

        if f["middle"] and not f["thumb"] and not f["index"] and not f["ring"] and not f["pinky"]:
            return "MI"

        if f["ring"] and not f["thumb"] and not f["index"] and not f["middle"] and not f["pinky"]:
            return "FA"

        if f["pinky"] and not f["thumb"] and not f["index"] and not f["middle"] and not f["ring"]:
            return "SOL"

        return None

    def _draw_landmarks_on_frame(self, frame, lm):
        pts = [(int(p.x * frame.shape[1]), int(p.y * frame.shape[0])) for p in lm]

        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (30, 255, 255), -1)

        lines = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
        ]

        for a, b in lines:
            cv2.line(frame, pts[a], pts[b], (0, 220, 255), 2)

    def update(self, now):
        if not self.available or self.cap is None or self.hands is None:
            self.status = "CAMERA OFF"
            self.current_raw_input = None
            self.last_landmarks = None
            self.last_frame_rgb = None
            self._reset_thumb_history()
            self._reset_finger_times()
            self.last_folded = self._empty_folded()
            self._last_return = (self.status, None, None, self.last_folded)
            return self._last_return

        if now - self._last_camera_time < 1 / CAMERA_FPS:
            return self._last_return

        self._last_camera_time = now

        ok, frame = self.cap.read()

        if not ok or frame is None:
            self.status = "CAMERA OFF"
            self.current_raw_input = None
            self.last_landmarks = None
            self.last_frame_rgb = None
            self._reset_thumb_history()
            self._reset_finger_times()
            self.last_folded = self._empty_folded()
            self._last_return = (self.status, None, None, self.last_folded)
            return self._last_return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0].landmark

            self.last_landmarks = hand_landmarks
            self.last_folded = self._finger_fold_state(hand_landmarks)
            self.current_raw_input = self._note_from_folds(self.last_folded, now)
            self.status = "TRACKING ON"

            self._draw_landmarks_on_frame(frame, hand_landmarks)

        else:
            self.status = "HAND LOST"
            self.last_landmarks = None
            self.current_raw_input = None
            self._reset_thumb_history()
            self._reset_finger_times()
            self.last_folded = self._empty_folded()

        self.last_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self._last_return = (
            self.status,
            self.current_raw_input,
            self.last_landmarks,
            self.last_folded,
        )

        return self._last_return


class HandCursor:
    def __init__(self, smoothing=0.32):
        self.smoothing = smoothing
        self.position = [BASE_WIDTH * 0.5, BASE_HEIGHT * 0.5]
        self.visible = False
        self.enabled = True
        self.click_pulse_until = 0.0
        self.hover_button_text = "-"

    def update(self, landmarks, status):
        if not self.enabled:
            self.visible = False
            return

        if status == "TRACKING ON" and landmarks:
            tx = landmarks[8].x * BASE_WIDTH
            ty = landmarks[8].y * BASE_HEIGHT

            self.position[0] = self.position[0] * (1 - self.smoothing) + tx * self.smoothing
            self.position[1] = self.position[1] * (1 - self.smoothing) + ty * self.smoothing

            self.position[0] = max(0, min(BASE_WIDTH, self.position[0]))
            self.position[1] = max(0, min(BASE_HEIGHT, self.position[1]))

            self.visible = True
        else:
            self.visible = False

    def mark_click(self):
        self.click_pulse_until = time.time() + 0.16

    def draw(self, screen, theme, font_small):
        if not self.enabled or not self.visible:
            return

        x, y = int(self.position[0]), int(self.position[1])
        clicked = time.time() < self.click_pulse_until

        outer_radius = 21 if clicked else 15
        inner_radius = 8 if clicked else 6

        pygame.draw.circle(screen, (0, 0, 0), (x + 3, y + 3), outer_radius + 3)
        pygame.draw.circle(screen, theme["accent2"], (x, y), outer_radius, 3)
        pygame.draw.circle(screen, theme["white"], (x, y), inner_radius)

        label = font_small.render("CURSOR", True, theme["text"])
        shadow = font_small.render("CURSOR", True, (0, 0, 0))

        screen.blit(shadow, (x + 17, y - 17))
        screen.blit(label, (x + 15, y - 19))


class ThumbBackController:
    def __init__(self):
        self.last_back_time = 0.0
        self.status_text = "NONE"

    def reset(self):
        self.status_text = "NONE"

    def update(self, folded, status, now, release_required=False):
        if status != "TRACKING ON":
            self.status_text = "NONE"
            return None

        thumb_signal = folded.get("thumb_back", False)

        if thumb_signal and now - self.last_back_time > 0.45:
            self.last_back_time = now
            self.status_text = "THUMB BACK"
            return "BACK"

        if thumb_signal:
            self.status_text = "THUMB MOVE"
        else:
            self.status_text = "NONE"

        return None


class InputStabilizer:
    def __init__(self):
        self.current_candidate = None
        self.candidate_frames = 0
        self.confirmed_note = None
        self.last_trigger_note = None
        self.last_trigger_time = 0.0
        self.last_change_time = 0.0
        self.last_seen_time = 0.0
        self.hand_reacquire_until = 0.0
        self.cooldown = 0.10
        self.transition_cooldown = 0.10
        self.hand_reacquire_grace = 0.20

    def reset(self):
        self.current_candidate = None
        self.candidate_frames = 0
        self.confirmed_note = None
        self.last_trigger_note = None
        self.last_trigger_time = 0.0
        self.last_change_time = 0.0
        self.last_seen_time = 0.0
        self.hand_reacquire_until = 0.0

    def required_frames(self, note):
        # 엄지(DO)는 오인식이 가장 많으므로 더 오래 유지되어야 확정한다.
        if note == "DO":
            # DO는 엄지 오인식이 가장 많으므로 다른 입력보다 더 오래 확인한다.
            return 6
        # LA/SI는 조합 입력이므로 너무 오래 요구하면 답답해진다.
        if note in ("LA", "SI"):
            return 2
        return 2

    def update(self, raw_note, now, hand_lost=False):
        if hand_lost:
            self.current_candidate = None
            self.candidate_frames = 0
            self.confirmed_note = None
            self.last_trigger_note = None
            self.hand_reacquire_until = now + self.hand_reacquire_grace
            return None, None

        # 손이 다시 잡힌 직후에는 랜드마크가 튀는 경우가 많아
        # 아주 짧게 입력 확정을 늦춘다.
        if now < self.hand_reacquire_until:
            self.current_candidate = raw_note
            self.candidate_frames = 1 if raw_note else 0
            return None, None

        if raw_note is None:
            self.current_candidate = None
            self.candidate_frames = 0
            self.confirmed_note = None
            self.last_trigger_note = None
            return None, None

        if raw_note == self.current_candidate:
            self.candidate_frames += 1
        else:
            self.current_candidate = raw_note
            self.candidate_frames = 1

        # 입력 전환 쿨다운: 확정 입력이 너무 자주 바뀌면 손가락 인식이 튀는 느낌이 강해진다.
        if (
            self.confirmed_note is not None
            and raw_note != self.confirmed_note
            and now - self.last_change_time < self.transition_cooldown
        ):
            return None, self.confirmed_note

        if self.candidate_frames < self.required_frames(raw_note):
            return None, self.confirmed_note

        active_note = raw_note
        trigger_note = None

        if active_note != self.confirmed_note:
            self.confirmed_note = active_note
            self.last_change_time = now

        if (
            active_note
            and active_note != self.last_trigger_note
            and now - self.last_trigger_time > self.cooldown
        ):
            trigger_note = active_note
            self.last_trigger_note = active_note
            self.last_trigger_time = now

        return trigger_note, active_note


MenuGestureController = ThumbBackController
