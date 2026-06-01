from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("SDL_VIDEO_CENTERED", "1")

import cv2
import numpy as np
import pygame

from settings import *
from storage import SaveManager
from ui import (
    Button,
    clamp,
    lerp,
    make_font,
    text_shadow,
    draw_panel,
    glow_rect,
    draw_gradient_bg,
    draw_aligned_rows,
    darken,
    lighten,
)
from camera_input import FingerDetector, HandCursor, InputStabilizer, MenuGestureController


# -----------------------------------------------------------------------------
# Final music-system fallback constants
# - settings.py에 새 상수가 없어도 game.py 단독으로 안전 실행되도록 최소값 제공
# -----------------------------------------------------------------------------
try:
    MUSIC_SELECT
except NameError:
    MUSIC_SELECT = "MUSIC_SELECT"

try:
    COUNTDOWN
except NameError:
    COUNTDOWN = "COUNTDOWN"

try:
    MUSIC_DIR
except NameError:
    MUSIC_DIR = ASSETS_DIR / "music"

try:
    FIRST_NOTE_DELAY
except NameError:
    FIRST_NOTE_DELAY = 2.5

try:
    COUNTDOWN_SECONDS
except NameError:
    COUNTDOWN_SECONDS = 3.2

# Gameplay feel tuning: forgiving enough for camera input, still stable for keyboard.
INPUT_BUFFER_SECONDS_KEYBOARD = 0.12
INPUT_BUFFER_SECONDS_CAMERA = 0.16
NOTE_JUDGE_COOLDOWN = 0.085
HOLD_GRACE_SECONDS = 0.24
HOLD_MID_ENTRY_MARGIN = 10

try:
    MUSIC_VOLUME_LEVELS
except NameError:
    MUSIC_VOLUME_LEVELS = [
        {"label": "OFF", "value": 0.0},
        {"label": "LOW", "value": 0.35},
        {"label": "MID", "value": 0.65},
        {"label": "HIGH", "value": 0.90},
    ]

try:
    DEFAULT_MUSIC_VOLUME_INDEX
except NameError:
    DEFAULT_MUSIC_VOLUME_INDEX = 2

try:
    MUSIC_TRACKS
except NameError:
    MUSIC_TRACKS = {
        "POP": [
            {"id": "pop_1", "display_title": "NEON METRO ANTHEM", "sub_title": "", "file": "pop_stage_1.ogg", "bpm": 129, "duration": "1:58", "duration_sec": 118, "vocal": True, "genre": "Melodic EDM Pop", "subtitle": "밤 도시를 달리는 메트로 EDM 팝", "tags": ["USA_METRO", "Neon", "Festival"], "play_style": "드롭 중심 / 콤보 흐름형"},
            {"id": "pop_2", "display_title": "METRO FESTIVAL DROP", "sub_title": "", "file": "pop_stage_2.ogg", "bpm": 129, "duration": "2:06", "duration_sec": 126, "vocal": True, "genre": "Festival EDM Pop", "subtitle": "강한 드롭의 아케이드 EDM 열차", "tags": ["Arcade", "Drop", "Energy"], "play_style": "타격감 / 하이라이트형"},
        ],
        "K-POP": [
            {"id": "kpop_1", "display_title": "네오레일 파티", "sub_title": "Neo Rail Party", "file": "kpop_stage_1.ogg", "bpm": 129, "duration": "2:07", "duration_sec": 127, "vocal": True, "genre": "K-POP EDM", "subtitle": "네온 철도를 질주하는 클럽형 K-POP EDM", "tags": ["KOREA_NEO", "Club", "Rap"], "play_style": "후렴 포인트 / 조합노트형"},
            {"id": "kpop_2", "display_title": "삐딱한 네온", "sub_title": "Crooked Neon Run", "file": "kpop_stage_2.ogg", "bpm": 129, "duration": "2:09", "duration_sec": 129, "vocal": True, "genre": "Dance Rock EDM", "subtitle": "삐딱한 청춘 감성과 EDM 드롭", "tags": ["Youth", "PopPunk", "Neon"], "play_style": "록 브릿지 / 후렴 폭발형"},
        ],
        "J-POP": [
            {"id": "jpop_1", "display_title": "シティラインの青春", "sub_title": "City Line Youth", "file": "jpop_stage_1.ogg", "bpm": 172, "duration": "2:07", "duration_sec": 127, "vocal": True, "genre": "J-POP Band Rock", "subtitle": "청춘 애니 오프닝 밴드곡", "tags": ["JAPAN_CITY", "Anime", "Guitar"], "play_style": "빠른 단일노트 / 질주감"},
            {"id": "jpop_2", "display_title": "青いレールへ", "sub_title": "Dear Blue Rail", "file": "jpop_stage_2.ogg", "bpm": 172, "duration": "2:12", "duration_sec": 132, "vocal": True, "genre": "Youth Band Rock", "subtitle": "감정적인 청춘 밴드록", "tags": ["BlueRail", "Emotional", "Band"], "play_style": "롱노트 / 후렴 강조형"},
        ],
    }


TRAIN_SKIN_UPGRADES = {
    "POP": {
        "body": (58, 70, 88),
        "body_dark": (28, 34, 48),
        "front": (18, 24, 36),
        "window": (0, 190, 255),
        "window_glow": (0, 230, 255),
        "stripe1": (255, 38, 74),
        "stripe2": (55, 120, 255),
        "stripe3": (210, 220, 230),
        "outline": (0, 185, 255),
        "metal": (150, 160, 170),
        "light": (255, 38, 74),
        "hold_body": (35, 48, 70),
        "hold_energy": (255, 38, 74),
        "shape": "angular",
    },
    "K-POP": {
        "body": (235, 242, 245),
        "body_dark": (165, 190, 198),
        "front": (18, 38, 48),
        "window": (0, 225, 255),
        "window_glow": (140, 255, 255),
        "stripe1": (0, 210, 255),
        "stripe2": (190, 250, 255),
        "stripe3": (130, 255, 230),
        "outline": (130, 255, 245),
        "metal": (220, 235, 238),
        "light": (50, 235, 255),
        "hold_body": (70, 175, 190),
        "hold_energy": (130, 255, 245),
        "shape": "round",
    },
    "J-POP": {
        "body": (178, 185, 188),
        "body_dark": (92, 104, 108),
        "front": (45, 55, 60),
        "window": (185, 250, 225),
        "window_glow": (170, 255, 220),
        "stripe1": (40, 190, 105),
        "stripe2": (255, 145, 65),
        "stripe3": (170, 200, 255),
        "outline": (255, 224, 95),
        "metal": (225, 230, 225),
        "light": (255, 145, 65),
        "hold_body": (110, 170, 150),
        "hold_energy": (255, 224, 95),
        "shape": "box",
    },
}


@dataclass
class Tile:
    note: str
    y: float
    hit: bool = False
    kind: str = "tap"          # "tap" 또는 "hold"
    length: float = 0.0        # 롱노트의 시각적 길이(px)
    hit_time: float = 0.0      # 음악 시작 후 판정선에 도착해야 하는 시간(sec)
    holding: bool = False
    hold_ok: bool = False
    hold_grace_until: float = 0.0


class BitTrainGame:
    def __init__(self):
        pygame.init()
        self.audio_available = False
        try:
            pygame.mixer.init()
            self.audio_available = True
        except Exception:
            self.audio_available = False
        pygame.display.set_caption("BitTrain - zero:2")

        self.window_size = (BASE_WIDTH, BASE_HEIGHT)
        self.fullscreen = False

        self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        self.canvas = pygame.Surface((BASE_WIDTH, BASE_HEIGHT)).convert()

        self.scale = 1.0
        self.offset = (0, 0)
        self.update_scale()

        self.clock = pygame.time.Clock()
        self.running = True

        self.state = LOBBY

        self.theme_name = "POP"
        self.difficulty_name = "Normal"
        self.language = "KR"

        self.font_title = make_font(64, True)
        self.font_h1 = make_font(42, True)
        # Final UI polish: slightly larger and clearer fonts for presentation screens.
        self.font_h2 = make_font(31, True)
        self.font_btn = make_font(25, True)
        self.font_body = make_font(21)
        self.font_small = make_font(17)
        self.font_tiny = make_font(14)

        self.show_camera_preview = True
        self.hand_cursor_enabled = True
        self.large_ui = False

        self.dwell_required = 0.8
        self.dwell_action = None
        self.dwell_start_time = 0.0
        self.dwell_progress = 0.0
        self.dwell_last_action_time = 0.0

        self.menu_lock_until = 0.0
        self.require_button_exit = False
        self.require_thumb_release = False

        self.selected_menu_index = 0
        self.mouse_game_pos = None

        self.save = SaveManager(SAVE_PATH)

        self.detector = FingerDetector()
        self.cursor = HandCursor()
        self.stabilizer = InputStabilizer()
        self.menu_gesture = MenuGestureController()

        self.background = self.load_background()
        self.particles = self.make_particles()

        self.last_result = {}
        self.best_updated = False

        self.music_enabled = False
        self.music_started_at = 0.0
        self.music_paused_at = 0.0
        self.pause_started_at = 0.0
        self.chart_notes = []
        self.chart_index = 0
        self.first_note_delay = FIRST_NOTE_DELAY
        self.countdown_start_time = 0.0
        self.countdown_seconds = COUNTDOWN_SECONDS
        self.music_finished_wait_until = 0.0

        self.music_volume_index = DEFAULT_MUSIC_VOLUME_INDEX
        self.selected_track_id = self.default_track_id(self.theme_name)

        # Keyboard is the baseline input device.
        # Finger recognition and keyboard input are unified later into active_note,
        # so every gameplay feature including hold notes can be tested without a camera.
        self.pressed_notes = set()
        self.keyboard_note_order = []
        self.input_buffer = []
        self.last_note_judge_time = {}
        self.visual_active_note = None
        self.visual_active_until = 0.0
        self.camera_active_note = None

        self.reset_game_values()

    @property
    def theme(self):
        return THEMES[self.theme_name]

    @property
    def diff(self):
        return DIFFICULTIES[self.difficulty_name]

    @property
    def train_skin(self):
        base = dict(TRAIN_SKINS[self.theme_name])
        base.update(TRAIN_SKIN_UPGRADES.get(self.theme_name, {}))
        return base

    def t(self, key):
        return TEXT.get(self.language, TEXT["EN"]).get(key, key)

    def quit_game(self):
        self.running = False
        self.stop_music()
        try:
            self.detector.release()
        except Exception:
            pass
        pygame.quit()
        sys.exit(0)

    def make_particles(self):
        return [
            {
                "x": random.random(),
                "y": random.random(),
                "speed": random.uniform(0.10, 0.35),
                "r": random.randint(1, 2),
                "a": random.randint(18, 46),
            }
            for _ in range(20)
        ]

    def load_background(self):
        try:
            if BACKGROUND_PATH.exists():
                image = pygame.image.load(str(BACKGROUND_PATH)).convert()
                image = pygame.transform.smoothscale(image, (BASE_WIDTH, BASE_HEIGHT))
                return image
        except Exception:
            pass
        return None

    def reset_game_values(self):
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect_count = 0
        self.good_count = 0
        self.miss_count = 0

        self.tiles = []
        self.hit_flash = {i: 0.0 for i in range(5)}

        self.judgement_text = ""
        self.judgement_timer = 0.0

        self.last_spawn_time = 0.0
        self.game_start_time = time.time()
        self.last_auto_judge_time = 0.0

        self.chart_index = 0
        self.chart_notes = self.build_procedural_chart()
        self.stabilizer.reset()
        self.input_buffer = []
        self.last_note_judge_time = {}
        self.visual_active_note = None
        self.visual_active_until = 0.0

    def reset_dwell(self):
        self.dwell_action = None
        self.dwell_start_time = 0.0
        self.dwell_progress = 0.0

    def update_scale(self):
        window_width, window_height = self.screen.get_size()
        self.scale = min(window_width / BASE_WIDTH, window_height / BASE_HEIGHT)

        scaled_width = int(BASE_WIDTH * self.scale)
        scaled_height = int(BASE_HEIGHT * self.scale)

        self.offset = (
            (window_width - scaled_width) // 2,
            (window_height - scaled_height) // 2,
        )

    def screen_to_game_pos(self, pos):
        x, y = pos
        ox, oy = self.offset

        if self.scale <= 0:
            return None

        gx = (x - ox) / self.scale
        gy = (y - oy) / self.scale

        if gx < 0 or gy < 0 or gx > BASE_WIDTH or gy > BASE_HEIGHT:
            return None

        return int(gx), int(gy)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen

        if self.fullscreen:
            try:
                size = pygame.display.get_desktop_sizes()[0]
            except Exception:
                info = pygame.display.Info()
                size = (info.current_w, info.current_h)

            self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

        self.update_scale()

    def set_windowed_size(self, size):
        self.fullscreen = False
        self.window_size = (max(MIN_WIDTH, size[0]), max(MIN_HEIGHT, size[1]))
        self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        self.update_scale()

    def change_state(self, new_state):
        self.state = new_state
        self.selected_menu_index = 0

        self.menu_gesture.reset()
        self.reset_dwell()

        if new_state == RESULT:
            self.menu_lock_until = time.time() + 1.0
        else:
            self.menu_lock_until = time.time() + 0.45

        self.require_button_exit = True
        self.require_thumb_release = False

    def play_area(self):
        return pygame.Rect(72, 108, 690, 566)

    def judge_y(self):
        return self.play_area().bottom - 92

    def tile_start_y(self):
        return self.play_area().top - 50

    def tile_travel_time(self):
        return (self.judge_y() - self.tile_start_y()) / max(1, self.diff["tile_speed"])

    def perspective_bounds_at_y(self, y):
        area = self.play_area()
        t = clamp((y - area.top) / max(1, area.height), 0, 1)

        top_width = area.width * 0.47
        top_left = area.centerx - top_width / 2
        top_right = area.centerx + top_width / 2

        left = lerp(top_left, area.left, t)
        right = lerp(top_right, area.right, t)

        return [lerp(left, right, i / 5) for i in range(6)]

    def lane_center_x_at_y(self, lane, y):
        bounds = self.perspective_bounds_at_y(y)
        return (bounds[lane] + bounds[lane + 1]) / 2

    def lane_width_at_y(self, lane, y):
        bounds = self.perspective_bounds_at_y(y)
        return bounds[lane + 1] - bounds[lane]

    # -------------------------------------------------------------------------
    # Track selection helpers
    # -------------------------------------------------------------------------
    def tracks_for_theme(self, theme_name=None):
        return list(MUSIC_TRACKS.get(theme_name or self.theme_name, []))

    def default_track_id(self, theme_name=None):
        tracks = self.tracks_for_theme(theme_name)
        return tracks[0]["id"] if tracks else ""

    def selected_track(self):
        tracks = self.tracks_for_theme(self.theme_name)

        for track in tracks:
            if track.get("id") == self.selected_track_id:
                return track

        if tracks:
            self.selected_track_id = tracks[0].get("id", "")
            return tracks[0]

        return {
            "id": "none",
            "display_title": "NO TRACK",
            "sub_title": "",
            "file": "",
            "bpm": 120,
            "duration": "0:00",
            "duration_sec": 120,
            "vocal": False,
            "genre": "",
            "subtitle": "",
            "tags": [],
            "play_style": "",
        }

    def track_path(self, track=None):
        track = track or self.selected_track()
        filename = track.get("file", "")

        if not filename:
            return None

        return MUSIC_DIR / filename

    def track_ready(self, track=None):
        path = self.track_path(track)
        return path is not None and Path(path).exists()

    def current_volume_level(self):
        if not MUSIC_VOLUME_LEVELS:
            return {"label": "MID", "value": 0.65}

        self.music_volume_index = max(0, min(self.music_volume_index, len(MUSIC_VOLUME_LEVELS) - 1))
        return MUSIC_VOLUME_LEVELS[self.music_volume_index]

    def current_volume_label(self):
        level = self.current_volume_level()
        return level.get("label", "MID")

    def current_volume_value(self):
        level = self.current_volume_level()
        try:
            return float(level.get("value", 0.65))
        except Exception:
            return 0.65

    def apply_music_volume(self):
        if not self.audio_available:
            return

        try:
            pygame.mixer.music.set_volume(self.current_volume_value())
        except Exception:
            pass

    def cycle_music_volume(self):
        if not MUSIC_VOLUME_LEVELS:
            return

        self.music_volume_index = (self.music_volume_index + 1) % len(MUSIC_VOLUME_LEVELS)
        self.apply_music_volume()

    # -------------------------------------------------------------------------
    # Music + beat chart system
    # -------------------------------------------------------------------------
    def start_music(self):
        self.music_enabled = False
        self.music_started_at = time.time()
        self.pause_started_at = 0.0
        self.music_finished_wait_until = 0.0

        if not self.audio_available:
            return

        try:
            track = self.selected_track()
            music_path = self.track_path(track)

            if music_path and Path(music_path).exists() and self.current_volume_value() > 0:
                pygame.mixer.music.load(str(music_path))
                self.apply_music_volume()
                pygame.mixer.music.play()
                self.music_enabled = True
        except Exception:
            self.music_enabled = False

    def stop_music(self):
        if self.audio_available:
            try:
                pygame.mixer.music.fadeout(250)
            except Exception:
                try:
                    pygame.mixer.music.stop()
                except Exception:
                    pass
        self.music_enabled = False

    def pause_music(self):
        self.pause_started_at = time.time()
        if self.audio_available:
            try:
                pygame.mixer.music.pause()
            except Exception:
                pass

    def resume_music(self):
        if self.pause_started_at:
            paused_duration = time.time() - self.pause_started_at
            self.music_started_at += paused_duration
            self.pause_started_at = 0.0
        if self.audio_available:
            try:
                pygame.mixer.music.unpause()
            except Exception:
                pass

    def get_music_time(self):
        if self.music_enabled and self.audio_available:
            try:
                pos = pygame.mixer.music.get_pos()
                if pos >= 0:
                    return pos / 1000.0
            except Exception:
                pass
        return time.time() - self.music_started_at

    def music_has_finished(self):
        track = self.selected_track()
        duration = float(track.get("duration_sec", 120))
        elapsed = self.get_music_time()

        if elapsed < duration + 0.6:
            return False

        if self.audio_available and self.music_enabled:
            try:
                if pygame.mixer.music.get_busy():
                    return False
            except Exception:
                pass

        return True

    def build_procedural_chart(self):
        """Build a finger-friendly chart before gameplay starts.

        BitTrain is not a keyboard-only rhythm game. The chart must respect the
        physical limits of camera-based finger folding, especially during hold notes.
        Rules applied here:
        - Easy/Normal never place any note during a hold note.
        - Easy/Normal heavily limit LA/SI combo notes.
        - LA/SI are kept away from hold notes.
        - Hard can be denser, but still avoids same-lane conflicts and unfair hold stacks.
        """
        track = self.selected_track()
        bpm = int(track.get("bpm", 129))
        beat = 60.0 / max(1, bpm)
        duration_sec = float(track.get("duration_sec", 120))

        # Finger-recognition friendly balancing.
        # Normal is the demo/stable difficulty, so it should feel playable by camera.
        if self.difficulty_name == "Easy":
            base_step = beat * 2.25
            hold_chance = 0.025
            skip_chance = 0.22
            combo_chance = 0.00
            sub_chance = 0.00
            max_hold_beats = 1.25
            hold_after_gap = 1.20
            combo_after_gap = 0.70
            block_all_during_hold = True
        elif self.difficulty_name == "Normal":
            base_step = beat * 1.35
            hold_chance = 0.075
            skip_chance = 0.13
            combo_chance = 0.045
            sub_chance = 0.00
            max_hold_beats = 1.75
            hold_after_gap = 1.05
            combo_after_gap = 0.75
            block_all_during_hold = True
        else:
            base_step = beat * 0.72
            hold_chance = 0.115
            skip_chance = 0.18
            combo_chance = 0.10
            sub_chance = 0.07
            max_hold_beats = 2.0
            hold_after_gap = 0.65
            combo_after_gap = 0.42
            block_all_during_hold = False

        theme_patterns = {
            "POP": ["DO", "RE", "MI", "FA", "SOL", "RE", "MI", "FA", "LA", "SOL", "SI", "MI"],
            "K-POP": ["DO", "MI", "SOL", "MI", "RE", "FA", "LA", "SOL", "SI", "MI", "RE", "FA"],
            "J-POP": ["MI", "RE", "DO", "RE", "FA", "SOL", "MI", "RE", "LA", "FA", "SOL", "SI"],
        }
        pattern = theme_patterns.get(self.theme_name, NOTE_ORDER)
        rng = random.Random(f"{track.get('id', self.theme_name)}-{self.difficulty_name}-bittrain-finger-balanced")

        occupied_until = {lane: 0.0 for lane in range(5)}
        global_hold_until = 0.0       # active hold area + safety tail
        hold_block_until = 0.0        # prevents hold immediately after combo/hold
        combo_block_until = 0.0       # prevents LA/SI around holds
        last_combo_time = -999.0

        single_notes = ["DO", "RE", "MI", "FA", "SOL"]
        combo_notes = ["LA", "SI"]

        def lanes_for(note):
            return NOTE_DEFS[note]["lanes"]

        def section_energy(t):
            r = t / max(1.0, duration_sec)
            if r < 0.08:
                return 0.45  # intro
            if 0.35 <= r < 0.62:
                return 1.18  # main chorus/drop
            if 0.62 <= r < 0.76:
                return 0.58  # bridge
            if r >= 0.78:
                return 1.28  # final chorus
            return 0.88       # verse/build-up

        def mark_occupied(note, until_time):
            for lane in lanes_for(note):
                occupied_until[lane] = max(occupied_until[lane], until_time)

        def can_place(note, t, extra_gap=0.24):
            # During Easy/Normal hold notes, avoid all extra notes. This is critical
            # because the player must physically keep one finger folded.
            if block_all_during_hold and t < global_hold_until:
                return False

            # Combo notes are physically demanding, so keep them away from holds.
            if note in combo_notes and t < combo_block_until:
                return False

            # Hard may allow a simple tap during a hold, but never a combo note.
            if not block_all_during_hold and t < global_hold_until and note in combo_notes:
                return False

            return all(occupied_until[lane] <= t - extra_gap for lane in lanes_for(note))

        def choose_safe_note(preferred, t, allow_combo):
            candidates = [preferred]
            candidates += [n for n in pattern if n != preferred]
            candidates += single_notes

            for note in candidates:
                if note in combo_notes and not allow_combo:
                    continue
                if can_place(note, t):
                    return note
            return None

        chart = []
        t = self.first_note_delay
        i = 0
        end_time = max(self.first_note_delay + 8.0, duration_sec - 2.0)

        while t < end_time:
            energy = section_energy(t)

            # Easy/Normal: combo notes are only short accent notes, never frequent.
            allow_combo = self.difficulty_name != "Easy" and energy >= 1.05 and t >= combo_block_until
            step = base_step

            # Intro/bridge breathing room.
            if energy < 0.65:
                step *= 1.55 if self.difficulty_name != "Hard" else 1.25

            # Chorus/drop density, but keep Normal camera-friendly.
            if energy > 1.1:
                if self.difficulty_name == "Normal":
                    step *= 0.95
                elif self.difficulty_name == "Hard":
                    step *= 0.86

            # If a hold is active in Easy/Normal, jump forward instead of trying to
            # force notes into an impossible section.
            if block_all_during_hold and t < global_hold_until:
                t = global_hold_until
                i += 1
                continue

            if rng.random() < skip_chance / max(0.7, energy):
                t += step
                i += 1
                continue

            preferred = pattern[i % len(pattern)]

            # Keep combo notes rare and spaced, especially in Normal.
            min_combo_gap = 4.5 if self.difficulty_name == "Normal" else 2.4
            if allow_combo and rng.random() < combo_chance and (t - last_combo_time) >= min_combo_gap:
                preferred = rng.choice(combo_notes)

            note = choose_safe_note(preferred, t, allow_combo)

            if note is None:
                t += step
                i += 1
                continue

            kind = "tap"
            hold_duration = 0.0
            can_hold = note in single_notes

            # 롱노트는 손가락 인식 친화적으로만 배치한다.
            # - 단일노트만 롱노트 가능
            # - LA/SI 근처에는 롱노트 금지
            # - Easy/Normal은 롱노트 중 다른 노트를 절대 배치하지 않음
            r = t / max(1.0, duration_sec)
            hold_zone = (0.20 <= r <= 0.34) or (0.64 <= r <= 0.75)
            hold_allowed_now = (
                can_hold
                and hold_zone
                and t >= hold_block_until
                and t >= combo_block_until
                and t >= global_hold_until
            )

            if hold_allowed_now and rng.random() < hold_chance:
                kind = "hold"
                choices = [beat * 1.25, beat * 1.5, beat * max_hold_beats]
                hold_duration = rng.choice(choices)
                hold_duration = min(hold_duration, 1.75 if self.difficulty_name != "Hard" else 2.05)

                hold_end = t + hold_duration
                global_hold_until = hold_end + hold_after_gap
                hold_block_until = global_hold_until
                combo_block_until = max(combo_block_until, hold_end + combo_after_gap)
                mark_occupied(note, hold_end + hold_after_gap)
            else:
                mark_occupied(note, t + 0.20)

                if note in combo_notes:
                    last_combo_time = t
                    # No hold immediately around LA/SI. This prevents physically
                    # awkward patterns such as LA then adjacent hold.
                    hold_block_until = max(hold_block_until, t + combo_after_gap)
                    combo_block_until = max(combo_block_until, t + 0.65)

            chart.append({
                "hit_time": round(t, 3),
                "note": note,
                "kind": kind,
                "duration": hold_duration,
            })

            # Hard-only extra tap. Never add it during a hold, never as LA/SI.
            if (
                self.difficulty_name == "Hard"
                and kind == "tap"
                and energy > 0.90
                and rng.random() < sub_chance
            ):
                sub_t = t + beat * 0.5
                if sub_t >= global_hold_until:
                    sub_preferred = pattern[(i + 3) % len(pattern)]
                    sub_note = choose_safe_note(sub_preferred, sub_t, allow_combo=False)

                    if sub_note is not None and sub_note in single_notes:
                        chart.append({
                            "hit_time": round(sub_t, 3),
                            "note": sub_note,
                            "kind": "tap",
                            "duration": 0.0,
                        })
                        mark_occupied(sub_note, sub_t + 0.20)

            t += step
            i += 1

        chart.sort(key=lambda x: x["hit_time"])
        return chart

    def spawn_scheduled_tiles(self):
        elapsed = self.get_music_time()
        travel = self.tile_travel_time()
        spawn_until = elapsed + travel
        start_y = self.tile_start_y()

        while self.chart_index < len(self.chart_notes):
            item = self.chart_notes[self.chart_index]

            if item["hit_time"] > spawn_until:
                break

            spawn_time = item["hit_time"] - travel
            y = start_y + self.diff["tile_speed"] * max(0.0, elapsed - spawn_time)

            if item["kind"] == "hold":
                length = max(90.0, self.diff["tile_speed"] * item["duration"])
                self.tiles.append(
                    Tile(
                        note=item["note"],
                        y=y,
                        kind="hold",
                        length=length,
                        hit_time=item["hit_time"],
                    )
                )
            else:
                self.tiles.append(
                    Tile(
                        note=item["note"],
                        y=y,
                        kind="tap",
                        hit_time=item["hit_time"],
                    )
                )

            self.chart_index += 1

    # -------------------------------------------------------------------------
    # Button and menu structure
    # -------------------------------------------------------------------------
    def current_buttons(self):
        if self.state in [LOBBY, THEME_SELECT, MUSIC_SELECT, DIFFICULTY_SELECT, SETTINGS, HOW_TO_PLAY]:
            return self.get_menu_buttons()
        if self.state == PAUSED:
            return self.get_pause_buttons()
        if self.state == RESULT:
            return self.get_result_buttons()
        return []

    def get_menu_buttons(self):
        buttons = []

        if self.state == LOBBY:
            # 최종 로비 구성:
            # 세부 선택(테마/음악/난이도)은 "게임 시작" 이후 순서대로 진행한다.
            # 로비에서는 중복 선택 버튼을 제거해 메인 메뉴를 깔끔하게 유지한다.
            labels = [
                (self.t("start"), "start", True, "", "center"),
                (self.t("how"), "how", True, "", "center"),
                (self.t("settings"), "settings", True, "", "center"),
                (self.t("quit"), "quit", True, "", "center"),
            ]

            start_y = 284
            gap = 72
            button_width = 380
            button_height = 60
            center_x = BASE_WIDTH // 2 - 135

            for i, (text, action, enabled, value_text, align) in enumerate(labels):
                rect = pygame.Rect(
                    center_x - button_width // 2,
                    start_y + i * gap,
                    button_width,
                    button_height,
                )
                buttons.append(Button(text, rect, action, enabled, value_text, align))

        elif self.state == THEME_SELECT:
            theme_names = list(THEMES.keys())
            names = theme_names + [self.t("back")]
            actions = [f"theme:{name}" for name in theme_names] + ["lobby"]

            start_y = 264
            gap = 72
            button_width = 360
            button_height = 58
            center_x = BASE_WIDTH // 2 - 135

            for i, (name, action) in enumerate(zip(names, actions)):
                rect = pygame.Rect(
                    center_x - button_width // 2,
                    start_y + i * gap,
                    button_width,
                    button_height,
                )
                buttons.append(Button(name, rect, action))

        elif self.state == MUSIC_SELECT:
            tracks = self.tracks_for_theme(self.theme_name)
            card_w = 620
            card_h = 148
            start_x = 72
            start_y = 226
            gap = 22

            for i, track in enumerate(tracks):
                rect = pygame.Rect(start_x, start_y + i * (card_h + gap), card_w, card_h)
                enabled = self.track_ready(track)
                buttons.append(Button(track.get("display_title", track.get("title", "TRACK")), rect, f"track:{track.get('id')}", enabled))

            back_rect = pygame.Rect(start_x, BASE_HEIGHT - 86, 250, 54)
            buttons.append(Button(self.t("back"), back_rect, "theme"))

        elif self.state == DIFFICULTY_SELECT:
            difficulty_names = list(DIFFICULTIES.keys())
            names = difficulty_names + [self.t("back")]
            actions = [f"difficulty:{name}" for name in difficulty_names] + ["music"]

            start_y = 264
            gap = 72
            button_width = 360
            button_height = 58
            center_x = BASE_WIDTH // 2 - 135

            for i, (name, action) in enumerate(zip(names, actions)):
                rect = pygame.Rect(
                    center_x - button_width // 2,
                    start_y + i * gap,
                    button_width,
                    button_height,
                )
                buttons.append(Button(name, rect, action))

        elif self.state == SETTINGS:
            rows = [
                (self.t("window_mode"), "toggle_fullscreen", True, self.t("fullscreen") if self.fullscreen else self.t("windowed")),
                (self.t("window_size"), "toggle_window_size", True, f"{self.window_size[0]}x{self.window_size[1]}"),
                (self.t("camera_preview"), "toggle_camera", True, self.t("on") if self.show_camera_preview else self.t("off")),
                (self.t("hand_cursor"), "toggle_cursor", True, self.t("on") if self.hand_cursor_enabled else self.t("off")),
                ("Dwell Click", "toggle_dwell", True, f"{self.dwell_required:.1f}s"),
                (self.t("language"), "toggle_lang", True, LANG_NAMES[self.language]),
                (self.t("ui_scale"), "toggle_ui", True, self.t("on") if self.large_ui else self.t("off")),
                (self.t("volume"), "toggle_volume", True, self.current_volume_label()),
                (self.t("back"), "lobby", True, ""),
            ]

            start_y = 196
            gap = 58
            button_width = 500
            button_height = 50
            center_x = BASE_WIDTH // 2 - 70

            for i, (text, action, enabled, value_text) in enumerate(rows):
                rect = pygame.Rect(
                    center_x - button_width // 2,
                    start_y + i * gap,
                    button_width,
                    button_height,
                )
                align = "row" if value_text != "" else "center"
                buttons.append(Button(text, rect, action, enabled, value_text, align))

        elif self.state == HOW_TO_PLAY:
            rect = pygame.Rect(BASE_WIDTH // 2 - 150, BASE_HEIGHT - 86, 300, 54)
            buttons.append(Button(self.t("back"), rect, "lobby"))

        if buttons and self.selected_menu_index >= len(buttons):
            self.selected_menu_index = 0

        return buttons

    def get_pause_buttons(self):
        labels = [
            (self.t("resume"), "resume"),
            (self.t("restart"), "retry"),
            (self.t("lobby"), "lobby"),
            (self.t("quit"), "quit"),
        ]

        buttons = []
        start_y = BASE_HEIGHT // 2 - 48
        gap = 68

        for i, (text, action) in enumerate(labels):
            rect = pygame.Rect(BASE_WIDTH // 2 - 140, start_y + i * gap, 280, 58)
            buttons.append(Button(text, rect, action))

        return buttons

    def get_result_buttons(self):
        y = BASE_HEIGHT - 100
        width = 190
        height = 56
        gap = 24

        total_width = width * 3 + gap * 2
        x = BASE_WIDTH // 2 - total_width // 2

        return [
            Button(self.t("retry"), pygame.Rect(x, y, width, height), "retry"),
            Button(self.t("lobby"), pygame.Rect(x + width + gap, y, width, height), "lobby"),
            Button(self.t("quit"), pygame.Rect(x + (width + gap) * 2, y, width, height), "quit"),
        ]

    def activate_action(self, action):
        self.reset_dwell()
        self.dwell_last_action_time = time.time()

        if action == "start":
            self.change_state(THEME_SELECT)
        elif action == "theme":
            self.change_state(THEME_SELECT)
        elif action == "music":
            self.change_state(MUSIC_SELECT)
        elif action == "difficulty":
            self.change_state(DIFFICULTY_SELECT)
        elif action == "how":
            self.change_state(HOW_TO_PLAY)
        elif action == "settings":
            self.change_state(SETTINGS)
        elif action == "quit":
            self.quit_game()
        elif action == "resume":
            self.resume_music()
            self.change_state(PLAYING)
        elif action == "retry":
            self.clear_keyboard_notes()
            self.stop_music()
            self.start_countdown()
        elif action == "lobby":
            self.clear_keyboard_notes()
            self.stop_music()
            self.change_state(LOBBY)
        elif action.startswith("theme:"):
            self.theme_name = action.split(":", 1)[1]
            self.selected_track_id = self.default_track_id(self.theme_name)
            self.change_state(MUSIC_SELECT)
        elif action.startswith("track:"):
            self.selected_track_id = action.split(":", 1)[1]
            self.change_state(DIFFICULTY_SELECT)
        elif action.startswith("difficulty:"):
            self.difficulty_name = action.split(":", 1)[1]
            self.start_countdown()
        elif action == "toggle_fullscreen":
            self.toggle_fullscreen()
        elif action == "toggle_window_size":
            if self.window_size[0] <= BASE_WIDTH:
                self.set_windowed_size((LARGE_WIDTH, LARGE_HEIGHT))
            else:
                self.set_windowed_size((BASE_WIDTH, BASE_HEIGHT))
        elif action == "toggle_camera":
            self.show_camera_preview = not self.show_camera_preview
        elif action == "toggle_cursor":
            self.hand_cursor_enabled = not self.hand_cursor_enabled
            self.cursor.enabled = self.hand_cursor_enabled
        elif action == "toggle_dwell":
            if self.dwell_required == 0.8:
                self.dwell_required = 1.0
            elif self.dwell_required == 1.0:
                self.dwell_required = 1.2
            else:
                self.dwell_required = 0.8
        elif action == "toggle_lang":
            idx = LANG_ORDER.index(self.language)
            self.language = LANG_ORDER[(idx + 1) % len(LANG_ORDER)]
        elif action == "toggle_ui":
            self.large_ui = not self.large_ui
        elif action == "toggle_volume":
            self.cycle_music_volume()
        elif action == "disabled_volume":
            pass

    def move_selection(self, direction):
        buttons = self.current_buttons()
        available = [i for i, button in enumerate(buttons) if button.enabled]

        if not available:
            return

        if self.selected_menu_index not in available:
            self.selected_menu_index = available[0]
            return

        current = available.index(self.selected_menu_index)
        self.selected_menu_index = available[(current + direction) % len(available)]

    def activate_selected(self):
        buttons = self.current_buttons()
        if not buttons:
            return

        index = min(self.selected_menu_index, len(buttons) - 1)
        button = buttons[index]

        if button.enabled:
            self.activate_action(button.action)

    def handle_back(self):
        if self.state == LOBBY:
            return

        if self.state == PAUSED:
            self.resume_music()
            self.change_state(PLAYING)
        elif self.state == DIFFICULTY_SELECT:
            self.change_state(MUSIC_SELECT)
        elif self.state == MUSIC_SELECT:
            self.change_state(THEME_SELECT)
        elif self.state == THEME_SELECT:
            self.change_state(LOBBY)
        elif self.state == COUNTDOWN:
            self.stop_music()
            self.change_state(DIFFICULTY_SELECT)
        else:
            self.stop_music()
            self.change_state(LOBBY)

    def clear_keyboard_notes(self):
        self.pressed_notes.clear()
        self.keyboard_note_order.clear()
        self.input_buffer.clear()
        self.visual_active_note = None
        self.visual_active_until = 0.0

    def add_keyboard_note(self, note):
        if not note:
            return
        self.pressed_notes.add(note)
        if note in self.keyboard_note_order:
            self.keyboard_note_order.remove(note)
        self.keyboard_note_order.append(note)

    def remove_keyboard_note(self, note):
        if not note:
            return
        self.pressed_notes.discard(note)
        if note in self.keyboard_note_order:
            self.keyboard_note_order.remove(note)

    def get_keyboard_active_note(self):
        # Direct combo keys have priority.
        if "LA" in self.pressed_notes:
            return "LA"
        if "SI" in self.pressed_notes:
            return "SI"

        # Natural keyboard combo support: RE+MI = LA, FA+SOL = SI.
        # This mirrors the camera gesture system and makes keyboard the complete fallback.
        if "RE" in self.pressed_notes and "MI" in self.pressed_notes:
            return "LA"
        if "FA" in self.pressed_notes and "SOL" in self.pressed_notes:
            return "SI"

        # Otherwise use the most recently pressed simple note for hold-note sustain.
        for note in reversed(self.keyboard_note_order):
            if note in self.pressed_notes:
                return note

        return None

    def set_visual_active_note(self, note, now=None, duration=0.14):
        if not note:
            return
        now = now or time.time()
        self.visual_active_note = note
        self.visual_active_until = max(self.visual_active_until, now + duration)

    def add_input_buffer(self, note, now, duration):
        if not note:
            return
        self.input_buffer.append({
            "note": note,
            "time": now,
            "expire": now + duration,
        })
        # Keep the buffer short and deterministic.
        if len(self.input_buffer) > 12:
            self.input_buffer = self.input_buffer[-12:]

    def process_input_buffer(self, now):
        if not self.input_buffer:
            return

        keep = []
        for item in self.input_buffer:
            if now > item["expire"]:
                continue
            if self.try_judge(item["note"], from_buffer=True):
                continue
            keep.append(item)

        self.input_buffer = keep

    def handle_keyboard_note_down(self, note):
        now = time.time()
        self.add_keyboard_note(note)
        self.set_visual_active_note(note, now, 0.18)

        # Tap notes are judged immediately, while also being buffered briefly
        # so slightly-early keyboard input still feels natural.
        self.add_input_buffer(note, now, INPUT_BUFFER_SECONDS_KEYBOARD)
        self.try_judge(note)

        # Also allow keyboard chord input to judge combined notes.
        combo_note = self.get_keyboard_active_note()
        if combo_note and combo_note != note:
            self.set_visual_active_note(combo_note, now, 0.18)
            self.add_input_buffer(combo_note, now, INPUT_BUFFER_SECONDS_KEYBOARD)
            self.try_judge(combo_note)

    def handle_keyboard_note_up(self, note):
        self.remove_keyboard_note(note)

    def start_countdown(self):
        self.clear_keyboard_notes()
        self.reset_game_values()
        self.stop_music()
        self.countdown_start_time = time.time()
        self.change_state(COUNTDOWN)

    def start_game(self):
        self.clear_keyboard_notes()
        self.reset_game_values()
        self.start_music()
        self.change_state(PLAYING)

    def finish_game(self):
        self.clear_keyboard_notes()
        self.stop_music()
        total = self.perfect_count + self.good_count + self.miss_count

        if total == 0:
            accuracy = 0
        else:
            accuracy = (self.perfect_count * 100 + self.good_count * 70) / (total * 100) * 100

        if accuracy >= 90:
            rank = "S"
        elif accuracy >= 80:
            rank = "A"
        elif accuracy >= 65:
            rank = "B"
        else:
            rank = "C"

        self.best_updated = self.save.update_best(
            self.theme_name,
            self.difficulty_name,
            self.score,
        )

        self.last_result = {
            "score": self.score,
            "best": self.save.get_best(self.theme_name, self.difficulty_name),
            "max_combo": self.max_combo,
            "perfect": self.perfect_count,
            "good": self.good_count,
            "miss": self.miss_count,
            "accuracy": accuracy,
            "rank": rank,
        }

        self.change_state(RESULT)

    def key_to_note(self, key):
        return {
            pygame.K_1: "DO",
            pygame.K_2: "RE",
            pygame.K_3: "MI",
            pygame.K_4: "FA",
            pygame.K_5: "SOL",
            pygame.K_6: "LA",
            pygame.K_7: "SI",
            pygame.K_z: "DO",
            pygame.K_x: "RE",
            pygame.K_c: "MI",
            pygame.K_v: "FA",
            pygame.K_b: "SOL",
            pygame.K_n: "LA",
            pygame.K_m: "SI",
        }.get(key)

    def run(self):
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            self.handle_events()
            self.update(dt)
            self.draw()

        try:
            self.detector.release()
        except Exception:
            pass
        pygame.quit()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_game()

            if event.type == pygame.VIDEORESIZE and not self.fullscreen:
                w = max(MIN_WIDTH, event.w)
                h = max(MIN_HEIGHT, event.h)

                self.window_size = (w, h)
                self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
                self.update_scale()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    self.toggle_fullscreen()
                    continue

                if event.key == pygame.K_RETURN and (event.mod & pygame.KMOD_ALT):
                    self.toggle_fullscreen()
                    continue

            if self.state == PLAYING:
                self.handle_play_event(event)
            else:
                self.handle_menu_event(event)

    def handle_menu_event(self, event):
        buttons = self.current_buttons()

        if event.type == pygame.MOUSEMOTION:
            self.mouse_game_pos = self.screen_to_game_pos(event.pos)

            if self.mouse_game_pos:
                for i, button in enumerate(buttons):
                    if button.contains(self.mouse_game_pos):
                        self.selected_menu_index = i
                        break

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = self.screen_to_game_pos(event.pos)

            if pos:
                for i, button in enumerate(buttons):
                    if button.contains(pos):
                        self.selected_menu_index = i
                        self.activate_action(button.action)
                        return

        elif event.type == pygame.KEYDOWN:
            number_keys = [
                pygame.K_1,
                pygame.K_2,
                pygame.K_3,
                pygame.K_4,
                pygame.K_5,
                pygame.K_6,
                pygame.K_7,
                pygame.K_8,
                pygame.K_9,
            ]

            if event.key in number_keys:
                index = number_keys.index(event.key)

                if index < len(buttons) and buttons[index].enabled:
                    self.selected_menu_index = index
                    self.activate_action(buttons[index].action)
                    return

            if event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                self.handle_back()
            elif event.key in (pygame.K_UP, pygame.K_w):
                self.move_selection(-1)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.move_selection(1)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                self.activate_selected()
            elif event.key == pygame.K_q:
                self.quit_game() if self.state == LOBBY else self.change_state(LOBBY)

    def handle_play_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_p):
                self.clear_keyboard_notes()
                self.pause_music()
                self.change_state(PAUSED)
            elif event.key == pygame.K_r:
                self.clear_keyboard_notes()
                self.stop_music()
                self.start_countdown()
            else:
                note = self.key_to_note(event.key)
                if note:
                    self.handle_keyboard_note_down(note)

        elif event.type == pygame.KEYUP:
            note = self.key_to_note(event.key)
            if note:
                self.handle_keyboard_note_up(note)

    def update(self, dt):
        now = time.time()

        status, raw_note, landmarks, folded = self.detector.update(now)

        self.cursor.enabled = self.hand_cursor_enabled
        self.cursor.update(landmarks, status)

        if self.state == COUNTDOWN:
            if now - self.countdown_start_time >= self.countdown_seconds:
                self.start_game()
            self.reset_dwell()

        elif self.state != PLAYING:
            self.update_hover_by_hand()

            thumb_back_allowed_states = {
                THEME_SELECT,
                MUSIC_SELECT,
                DIFFICULTY_SELECT,
                HOW_TO_PLAY,
                SETTINGS,
            }

            if now < self.menu_lock_until:
                self.reset_dwell()
            else:
                back_event = None

                if self.state in thumb_back_allowed_states:
                    back_event = self.menu_gesture.update(
                        folded,
                        status,
                        now,
                        release_required=False,
                    )
                else:
                    self.menu_gesture.status_text = "BACK OFF"

                if back_event == "BACK":
                    self.cursor.mark_click()
                    self.menu_lock_until = now + 0.45
                    self.require_button_exit = True
                    self.reset_dwell()
                    self.handle_back()
                else:
                    self.update_dwell(now)

        else:
            trigger, camera_active = self.stabilizer.update(
                raw_note,
                now,
                hand_lost=(status == "HAND LOST"),
            )

            self.camera_active_note = camera_active

            keyboard_active = self.get_keyboard_active_note()
            active = camera_active or keyboard_active

            if active:
                self.set_visual_active_note(active, now, 0.12)

            if trigger:
                self.set_visual_active_note(trigger, now, 0.18)
                self.add_input_buffer(trigger, now, INPUT_BUFFER_SECONDS_CAMERA)
                self.try_judge(trigger)

            if camera_active and now - self.last_auto_judge_time > 0.08:
                self.set_visual_active_note(camera_active, now, 0.12)
                self.add_input_buffer(camera_active, now, INPUT_BUFFER_SECONDS_CAMERA)
                if self.try_judge(camera_active):
                    self.last_auto_judge_time = now

            # Hold notes use the unified active note.
            # Camera folding and keyboard holding now sustain long notes through the same judgement path.
            self.update_hold_notes(active, now)
            self.spawn_scheduled_tiles()

            for tile in self.tiles:
                tile.y += self.diff["tile_speed"] * dt

            # Short input buffer: forgiving for slightly-early keyboard/finger input,
            # while keeping the rhythm judgement tight enough for a game feel.
            self.process_input_buffer(now)

            miss_line = self.judge_y() + self.diff["good_window"] + 26

            keep = []

            for tile in self.tiles:
                if tile.kind == "hold":
                    if tile.y - tile.length > miss_line:
                        continue
                    keep.append(tile)
                    continue

                if not tile.hit and tile.y > miss_line:
                    self.register_judgement("MISS", tile)
                else:
                    keep.append(tile)

            self.tiles = keep

            if self.miss_count >= self.diff["miss_limit"]:
                self.finish_game()
            elif self.chart_index >= len(self.chart_notes) and not self.tiles and self.music_has_finished():
                self.finish_game()

        if self.judgement_timer > 0:
            self.judgement_timer -= dt

        for particle in self.particles:
            particle["y"] += particle["speed"] * dt

            if particle["y"] > 1.05:
                particle["y"] = -0.05
                particle["x"] = random.random()

    def update_hover_by_hand(self):
        if not self.cursor.visible or not self.cursor.position:
            self.cursor.hover_button_text = "-"
            return

        pos = (int(self.cursor.position[0]), int(self.cursor.position[1]))
        self.cursor.hover_button_text = "-"

        for i, button in enumerate(self.current_buttons()):
            if button.contains(pos):
                self.selected_menu_index = i
                self.cursor.hover_button_text = button.text
                return

    def get_hovered_button_by_cursor(self):
        if not self.cursor.visible or not self.cursor.position:
            return None, -1

        pos = (int(self.cursor.position[0]), int(self.cursor.position[1]))

        for i, button in enumerate(self.current_buttons()):
            if button.contains(pos):
                return button, i

        return None, -1

    def get_dwell_progress(self, button):
        if self.state == PLAYING:
            return 0.0

        if self.dwell_action == button.action:
            return self.dwell_progress

        return 0.0

    def update_dwell(self, now):
        if self.state == PLAYING:
            self.reset_dwell()
            return

        if now < self.menu_lock_until:
            self.reset_dwell()
            return

        if not self.hand_cursor_enabled:
            self.reset_dwell()
            return

        hovered_button, hovered_index = self.get_hovered_button_by_cursor()

        if hovered_button is None:
            self.require_button_exit = False
            self.reset_dwell()
            return

        if self.require_button_exit:
            self.reset_dwell()
            return

        if now - self.dwell_last_action_time < 0.35:
            self.reset_dwell()
            return

        if self.dwell_action != hovered_button.action:
            self.dwell_action = hovered_button.action
            self.dwell_start_time = now
            self.dwell_progress = 0.0
            return

        self.dwell_progress = clamp(
            (now - self.dwell_start_time) / max(0.1, self.dwell_required),
            0,
            1,
        )

        if self.dwell_progress >= 1.0:
            self.selected_menu_index = hovered_index
            self.dwell_last_action_time = now
            self.cursor.mark_click()

            action = hovered_button.action

            self.menu_lock_until = now + 0.45
            self.require_button_exit = True
            self.require_thumb_release = True
            self.reset_dwell()

            self.activate_action(action)

    # -------------------------------------------------------------------------
    # Judgement
    # -------------------------------------------------------------------------
    def try_judge(self, note, from_buffer=False):
        now = time.time()

        # Prevent accidental repeated hits from keyboard repeat or camera jitter.
        if now - self.last_note_judge_time.get(note, 0.0) < NOTE_JUDGE_COOLDOWN:
            return False

        candidates = [
            tile
            for tile in self.tiles
            if not tile.hit and tile.note == note and tile.kind == "tap"
        ]

        if not candidates:
            return False

        target = min(candidates, key=lambda t: abs(t.y - self.judge_y()))
        offset = target.y - self.judge_y()
        distance = abs(offset)

        timing_hint = ""
        if distance > self.diff["perfect_window"]:
            timing_hint = "LATE" if offset > 0 else "EARLY"

        if distance <= self.diff["perfect_window"]:
            target.hit = True
            self.register_judgement("PERFECT", target)

        elif distance <= self.diff["good_window"]:
            target.hit = True
            self.register_judgement("GOOD", target, timing_hint)

        else:
            return False

        self.last_note_judge_time[note] = now
        self.set_visual_active_note(note, now, 0.20)
        self.tiles = [tile for tile in self.tiles if not tile.hit]
        return True

    def update_hold_notes(self, active_note, now):
        judge_y = self.judge_y()
        good_window = self.diff["good_window"]
        perfect_window = self.diff["perfect_window"]

        keep = []

        for tile in self.tiles:
            if tile.kind != "hold":
                keep.append(tile)
                continue

            head_y = tile.y
            tail_y = tile.y - tile.length
            head_distance = abs(head_y - judge_y)

            # Mid-entry support:
            # if the long train body is crossing the judgement line, the player can
            # join the hold even after missing the head. This is important for camera
            # input, where recognition can briefly lag or flicker.
            body_crossing = (tail_y - good_window <= judge_y <= head_y + HOLD_MID_ENTRY_MARGIN)

            if not tile.holding and not tile.hold_ok:
                if active_note == tile.note and head_distance <= perfect_window:
                    tile.holding = True
                    tile.hold_ok = True
                    tile.hold_grace_until = now + HOLD_GRACE_SECONDS
                    self.last_note_judge_time[tile.note] = now
                    self.set_visual_active_note(tile.note, now, 0.22)
                    self.register_judgement("PERFECT", tile)
                    keep.append(tile)
                    continue

                elif active_note == tile.note and (head_distance <= good_window or body_crossing):
                    tile.holding = True
                    tile.hold_ok = True
                    tile.hold_grace_until = now + HOLD_GRACE_SECONDS
                    self.last_note_judge_time[tile.note] = now
                    self.set_visual_active_note(tile.note, now, 0.22)
                    hint = "CATCH" if head_distance > good_window else ""
                    self.register_judgement("GOOD", tile, hint)
                    keep.append(tile)
                    continue

                # Only miss once the full body has passed the judgement line.
                # The head may pass without immediately failing, allowing mid-entry.
                elif tail_y > judge_y + good_window:
                    self.register_judgement("MISS", tile)
                    continue

                else:
                    keep.append(tile)
                    continue

            if tile.holding:
                if active_note == tile.note:
                    tile.hold_grace_until = now + HOLD_GRACE_SECONDS
                    self.set_visual_active_note(tile.note, now, 0.12)
                elif now > tile.hold_grace_until:
                    tile.holding = False
                    tile.hit = True
                    self.register_judgement("MISS", tile)
                    continue

                if tail_y >= judge_y:
                    tile.hit = True
                    self.score += 500 + self.combo * 5
                    self.judgement_text = "HOLD"
                    self.judgement_timer = 0.42

                    for lane in NOTE_DEFS[tile.note]["lanes"]:
                        self.hit_flash[lane] = time.time() + 0.34

                    continue

                keep.append(tile)
                continue

            keep.append(tile)

        self.tiles = keep

    def register_judgement(self, judgement, tile, timing_hint=""):
        now = time.time()
        lanes = NOTE_DEFS[tile.note]["lanes"]

        if judgement == "PERFECT":
            self.score += 1000 + self.combo * 12
            self.combo += 1
            self.perfect_count += 1
            duration = 0.24

        elif judgement == "GOOD":
            self.score += 650 + self.combo * 7
            self.combo += 1
            self.good_count += 1
            duration = 0.22

        else:
            self.combo = 0
            self.miss_count += 1
            duration = 0.25

        self.max_combo = max(self.max_combo, self.combo)
        self.judgement_text = f"{judgement} {timing_hint}".strip()
        self.judgement_timer = 0.42

        for lane in lanes:
            self.hit_flash[lane] = now + duration

    def note_lanes(self, note):
        if not note:
            return []
        return NOTE_DEFS.get(note, {}).get("lanes", [])

    def active_input_lanes(self):
        now = time.time()
        notes = set()

        keyboard_active = self.get_keyboard_active_note()
        if keyboard_active:
            notes.add(keyboard_active)

        # Camera visual feedback must use the stabilized confirmed input, not raw landmarks.
        # Raw thumb detection can be noisy and caused DO to stay lit continuously.
        # The lane glow now appears only after the input stabilizer confirms the note.
        if self.camera_active_note:
            notes.add(self.camera_active_note)

        if self.visual_active_note and now <= self.visual_active_until:
            notes.add(self.visual_active_note)

        lanes = set()
        for note in notes:
            lanes.update(self.note_lanes(note))
        return lanes

    def lane_guide_strength(self, lane):
        judge_y = self.judge_y()
        best = 0.0

        for tile in self.tiles:
            if tile.hit or lane not in self.note_lanes(tile.note):
                continue

            if tile.kind == "hold":
                head_y = tile.y
                tail_y = tile.y - tile.length
                if tail_y <= judge_y <= head_y:
                    best = max(best, 1.0)
                else:
                    distance = min(abs(head_y - judge_y), abs(tail_y - judge_y))
                    best = max(best, clamp(1 - distance / 150.0, 0, 1))
            else:
                distance = abs(tile.y - judge_y)
                best = max(best, clamp(1 - distance / 150.0, 0, 1))

        return best

    # -------------------------------------------------------------------------
    # Drawing
    # -------------------------------------------------------------------------
    def draw(self):
        tick = pygame.time.get_ticks() / 1000

        self.draw_background(tick)

        if self.state == LOBBY:
            self.draw_lobby()
        elif self.state == THEME_SELECT:
            self.draw_theme_select()
        elif self.state == MUSIC_SELECT:
            self.draw_music_select()
        elif self.state == DIFFICULTY_SELECT:
            self.draw_difficulty_select()
        elif self.state == SETTINGS:
            self.draw_settings_screen()
        elif self.state == HOW_TO_PLAY:
            self.draw_how_to_play()
        elif self.state == COUNTDOWN:
            self.draw_countdown()
        elif self.state == PLAYING:
            self.draw_playing()
        elif self.state == PAUSED:
            self.draw_playing()
            self.draw_pause_overlay()
        elif self.state == RESULT:
            self.draw_result_screen()

        if DEBUG:
            text_shadow(
                self.canvas,
                self.font_tiny,
                f"FPS {self.clock.get_fps():.1f}",
                self.theme["perfect"],
                (10, 10),
            )

        if self.state != PLAYING and self.hand_cursor_enabled:
            self.cursor.draw(self.canvas, self.theme, self.font_small)

        self.blit_scaled()

    def draw_background(self, tick):
        if self.background:
            self.canvas.blit(self.background, (0, 0))
            overlay = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 82))
            self.canvas.blit(overlay, (0, 0))
        else:
            draw_gradient_bg(self.canvas, self.theme, tick)

        glow = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*self.theme["accent2"], 26), (BASE_WIDTH // 2, 320), 280)
        pygame.draw.circle(glow, (*self.theme["accent"], 14), (BASE_WIDTH // 2, 650), 360)
        self.canvas.blit(glow, (0, 0))

        particle_surface = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
        for p in self.particles:
            pygame.draw.circle(
                particle_surface,
                (*self.theme["accent2"], p["a"]),
                (int(p["x"] * BASE_WIDTH), int(p["y"] * BASE_HEIGHT)),
                p["r"],
            )
        self.canvas.blit(particle_surface, (0, 0))

    def draw_title_block(self, subtitle=""):
        text_shadow(
            self.canvas,
            self.font_title,
            "BitTrain",
            self.theme["accent2"],
            (BASE_WIDTH // 2, 78),
            center=True,
            offset=(4, 4),
        )

        text_shadow(
            self.canvas,
            self.font_h2,
            "zero:2",
            self.theme["text"],
            (BASE_WIDTH // 2, 132),
            center=True,
        )

        if subtitle:
            text_shadow(
                self.canvas,
                self.font_small,
                subtitle,
                self.theme["muted"],
                (BASE_WIDTH // 2, 165),
                center=True,
            )

    def draw_menu_rails(self):
        rail_surface = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)

        center_x = BASE_WIDTH // 2 - 135
        top = 186
        bottom = BASE_HEIGHT - 92

        for i in range(5):
            off = (i - 2) * 72
            pygame.draw.line(
                rail_surface,
                (*self.theme["lane_edge"], 55),
                (int(center_x + off * 0.25), top),
                (int(center_x + off), bottom),
                2,
            )

        tick = pygame.time.get_ticks() / 1000

        for j in range(18):
            t = ((j * 0.075 + tick * 0.18) % 1)
            y = int(lerp(top, bottom, t))
            width = int(lerp(90, 610, t))

            pygame.draw.line(
                rail_surface,
                (*self.theme["sleeper"], int(lerp(25, 80, t))),
                (center_x - width // 2, y),
                (center_x + width // 2, y),
                2,
            )

        self.canvas.blit(rail_surface, (0, 0))

    def draw_buttons(self, buttons):
        hand_pos = None

        if self.cursor.visible and self.cursor.position:
            hand_pos = (int(self.cursor.position[0]), int(self.cursor.position[1]))

        for i, button in enumerate(buttons):
            hand_hover = hand_pos is not None and button.contains(hand_pos)
            mouse_hover = self.mouse_game_pos is not None and button.contains(self.mouse_game_pos)

            button.draw(
                self.canvas,
                self.font_btn,
                self.theme,
                selected=(i == self.selected_menu_index),
                hand_hover=hand_hover,
                mouse_hover=mouse_hover,
                dwell=self.get_dwell_progress(button),
            )

    def draw_lobby(self):
        self.draw_menu_rails()

        lobby_subtitles = {
            "KR": "게임 시작 후 테마, 음악, 난이도를 순서대로 선택합니다",
            "EN": "Select theme, track, and difficulty after Start",
            "JP": "スタート後にテーマ・曲・難易度を選択します",
        }

        self.draw_title_block(lobby_subtitles.get(self.language, lobby_subtitles["EN"]))
        self.draw_buttons(self.get_menu_buttons())

        text_shadow(
            self.canvas,
            self.font_small,
            self.t("hint_menu"),
            self.theme["muted"],
            (BASE_WIDTH // 2, BASE_HEIGHT - 30),
            center=True,
        )

        self.draw_camera_panel(menu_mode=True)

    def draw_theme_select(self):
        self.draw_menu_rails()
        self.draw_title_block(self.t("theme_desc"))

        text_shadow(
            self.canvas,
            self.font_h1,
            self.t("theme"),
            self.theme["text"],
            (BASE_WIDTH // 2 - 135, 208),
            center=True,
        )

        self.draw_buttons(self.get_menu_buttons())
        self.draw_camera_panel(menu_mode=True)

    def draw_music_select(self):
        self.draw_menu_rails()
        self.draw_title_block(self.t("music_desc"))

        text_shadow(
            self.canvas,
            self.font_h1,
            self.t("select_track"),
            self.theme["text"],
            (382, 190),
            center=True,
        )

        buttons = self.get_menu_buttons()
        tracks = self.tracks_for_theme(self.theme_name)
        track_buttons = buttons[:len(tracks)]

        for i, (track, button) in enumerate(zip(tracks, track_buttons)):
            selected = track.get("id") == self.selected_track_id or i == self.selected_menu_index
            mouse_hover = self.mouse_game_pos is not None and button.contains(self.mouse_game_pos)
            hand_hover = False

            if self.cursor.visible and self.cursor.position:
                hand_pos = (int(self.cursor.position[0]), int(self.cursor.position[1]))
                hand_hover = button.contains(hand_pos)

            self.draw_track_card(
                track,
                button.rect,
                selected=selected,
                hand_hover=hand_hover,
                mouse_hover=mouse_hover,
                dwell=self.get_dwell_progress(button),
            )

        # Back button is the final button in this screen.
        if buttons:
            self.draw_buttons(buttons[len(tracks):])

        self.draw_camera_panel(menu_mode=True)

    def draw_track_card(self, track, rect, selected=False, hand_hover=False, mouse_hover=False, dwell=0.0):
        ready = self.track_ready(track)
        active = selected or hand_hover or mouse_hover
        border = self.theme["perfect"] if ready else self.theme["miss"]

        if active:
            glow_rect(self.canvas, rect, border, 48, 22, 12)

        draw_panel(self.canvas, rect, self.theme, 226 if ready else 185, border, 20)

        title_color = self.theme["white"] if ready else self.theme["muted"]
        sub_color = self.theme["accent2"] if ready else self.theme["muted"]
        status = self.t("ready") if ready else self.t("file_missing")

        title = track.get("display_title", track.get("title", "TRACK"))
        sub_title = track.get("sub_title", "")

        text_shadow(self.canvas, self.font_h2, title, title_color, (rect.left + 22, rect.top + 16))

        if sub_title:
            text_shadow(self.canvas, self.font_small, sub_title, sub_color, (rect.left + 24, rect.top + 52))

        info = f"BPM {track.get('bpm', '-')} | {track.get('duration', '-')} | {'Vocal' if track.get('vocal') else 'Instrumental'}"
        text_shadow(self.canvas, self.font_tiny, info, self.theme["muted"], (rect.left + 24, rect.top + 80))

        genre = track.get("genre", "")
        if genre:
            text_shadow(self.canvas, self.font_tiny, genre, self.theme["text"], (rect.left + 24, rect.top + 102))

        tags = track.get("tags", [])[:5]
        tag_text = " ".join(f"#{tag}" for tag in tags)
        if tag_text:
            text_shadow(self.canvas, self.font_tiny, tag_text, self.theme["accent2"], (rect.left + 24, rect.bottom - 30))

        play_style = track.get("play_style", "")
        if play_style:
            style_surf = self.font_tiny.render(play_style, True, self.theme["text"])
            style_rect = style_surf.get_rect(topright=(rect.right - 22, rect.top + 82))
            text_shadow(self.canvas, self.font_tiny, play_style, self.theme["text"], style_rect.topleft)

        status_rect = pygame.Rect(rect.right - 130, rect.top + 18, 104, 28)
        pygame.draw.rect(self.canvas, (*border, 210), status_rect, border_radius=12)
        text_shadow(self.canvas, self.font_tiny, status, self.theme["bg_top"], status_rect.center, center=True)

        if track.get("id") == self.selected_track_id:
            selected_label = f"▶ {self.t('selected')}"
            text_shadow(self.canvas, self.font_tiny, selected_label, self.theme["perfect"], (rect.right - 128, rect.bottom - 32))

        if dwell > 0:
            bar_bg = pygame.Rect(rect.left + 24, rect.bottom - 12, rect.width - 48, 5)
            bar_fg = pygame.Rect(bar_bg.left, bar_bg.top, int(bar_bg.width * clamp(dwell, 0, 1)), bar_bg.height)
            pygame.draw.rect(self.canvas, (0, 0, 0), bar_bg, border_radius=4)
            pygame.draw.rect(self.canvas, self.theme["perfect"], bar_fg, border_radius=4)

    def draw_countdown(self):
        self.draw_playfield()
        self.draw_hud()

        if self.show_camera_preview:
            self.draw_camera_panel(menu_mode=False)

        overlay = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        self.canvas.blit(overlay, (0, 0))

        elapsed = time.time() - self.countdown_start_time
        remain = self.countdown_seconds - elapsed

        if remain > 3.0:
            label = self.t("countdown_ready")
        elif remain > 2.0:
            label = "3"
        elif remain > 1.0:
            label = "2"
        elif remain > 0.2:
            label = "1"
        else:
            label = self.t("countdown_start")

        track = self.selected_track()
        text_shadow(
            self.canvas,
            make_font(96, True),
            label,
            self.theme["perfect"] if label == self.t("countdown_start") else self.theme["accent2"],
            (BASE_WIDTH // 2, BASE_HEIGHT // 2 - 40),
            center=True,
            offset=(5, 5),
        )
        text_shadow(
            self.canvas,
            self.font_h2,
            track.get("display_title", track.get("title", "TRACK")),
            self.theme["white"],
            (BASE_WIDTH // 2, BASE_HEIGHT // 2 + 62),
            center=True,
        )
        text_shadow(
            self.canvas,
            self.font_small,
            f"{self.theme_name} | {self.difficulty_name} | BPM {track.get('bpm', '-')}",
            self.theme["muted"],
            (BASE_WIDTH // 2, BASE_HEIGHT // 2 + 102),
            center=True,
        )

    def draw_difficulty_select(self):
        self.draw_menu_rails()
        self.draw_title_block(self.t("difficulty_desc"))

        text_shadow(
            self.canvas,
            self.font_h1,
            self.t("difficulty"),
            self.theme["text"],
            (BASE_WIDTH // 2 - 135, 208),
            center=True,
        )

        self.draw_buttons(self.get_menu_buttons())
        self.draw_camera_panel(menu_mode=True)

    def draw_settings_screen(self):
        self.draw_menu_rails()
        self.draw_title_block(self.t("settings"))
        self.draw_buttons(self.get_menu_buttons())
        self.draw_camera_panel(menu_mode=True)

    def draw_how_to_play(self):
        # How-to screen is a pure explanation screen.
        # Hide the camera panel here so the guide text is never covered.
        self.draw_menu_rails()
        self.draw_title_block(self.t("how"))

        def wrap_text(text, font, max_width):
            words = str(text).split(" ")
            lines = []
            current = ""

            for word in words:
                test = word if not current else current + " " + word
                if font.size(test)[0] <= max_width:
                    current = test
                else:
                    if current:
                        lines.append(current)
                    current = word

            if current:
                lines.append(current)

            return lines or [str(text)]

        def draw_guide_card(rect, title, lines, border, body_font=None):
            body_font = body_font or self.font_body
            draw_panel(self.canvas, rect, self.theme, 232, border, 20)

            title_bg = pygame.Rect(rect.left + 16, rect.top + 14, rect.width - 32, 40)
            pygame.draw.rect(self.canvas, (*self.theme["panel2"], 230), title_bg, border_radius=14)
            pygame.draw.rect(self.canvas, (*border, 150), title_bg, 1, border_radius=14)

            text_shadow(
                self.canvas,
                self.font_h2,
                title,
                border,
                (title_bg.left + 14, title_bg.top + 5),
                offset=(3, 3),
            )

            y = rect.top + 76
            max_width = rect.width - 48

            for line in lines:
                wrapped = wrap_text(line, body_font, max_width - 22)

                for j, part in enumerate(wrapped):
                    prefix = "• " if j == 0 else "   "
                    text_shadow(
                        self.canvas,
                        body_font,
                        prefix + part,
                        self.theme["text"],
                        (rect.left + 22, y),
                        offset=(3, 3),
                    )
                    y += 30

                y += 8

        menu_lines = [
            self.t("how_menu_1"),
            self.t("how_menu_2"),
            self.t("how_menu_3"),
        ]

        if self.language == "KR":
            game_lines = [
                "도: 엄지 / 레: 검지 / 미: 중지",
                "파: 약지 / 솔: 새끼",
                self.t("how_game_2"),
                self.t("how_game_3"),
            ]
        else:
            game_lines = [
                self.t("how_game_1"),
                self.t("how_game_2"),
                self.t("how_game_3"),
            ]

        tip_lines = [
            self.t("how_tip_1"),
            self.t("how_tip_2"),
            self.t("how_tip_3"),
        ]

        # Wide card layout: no camera panel on this screen, so the guide uses full width.
        menu_rect = pygame.Rect(70, 194, 460, 220)
        game_rect = pygame.Rect(570, 194, 460, 220)
        tip_rect = pygame.Rect(155, 438, 790, 156)

        draw_guide_card(menu_rect, self.t("how_menu_title"), menu_lines, self.theme["accent2"], self.font_body)
        draw_guide_card(game_rect, self.t("how_game_title"), game_lines, self.theme["accent"], self.font_small)
        draw_guide_card(tip_rect, self.t("how_tip_title"), tip_lines, self.theme["perfect"], self.font_small)

        # Back button only. Camera preview intentionally hidden on this page.
        self.draw_buttons(self.get_menu_buttons())

    def draw_playing(self):
        self.draw_playfield()
        self.draw_tiles()
        self.draw_judge_line()
        self.draw_hud()

        if self.show_camera_preview:
            self.draw_camera_panel(menu_mode=False)

    def draw_playfield(self):
        area = self.play_area()

        draw_panel(
            self.canvas,
            area.inflate(20, 20),
            self.theme,
            118,
            self.theme["lane_edge"],
            20,
        )

        surf = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
        tick = pygame.time.get_ticks() / 1000

        top_bounds = self.perspective_bounds_at_y(area.top)
        bottom_bounds = self.perspective_bounds_at_y(area.bottom)
        active_lanes = self.active_input_lanes()

        for lane in range(5):
            polygon = [
                (top_bounds[lane], area.top),
                (top_bounds[lane + 1], area.top),
                (bottom_bounds[lane + 1], area.bottom),
                (bottom_bounds[lane], area.bottom),
            ]

            lane_color = self.theme["lane"] if lane % 2 == 0 else self.theme["lane_alt"]

            pygame.draw.polygon(surf, (*lane_color, 190), polygon)
            pygame.draw.polygon(surf, (*self.theme["lane_edge"], 110), polygon, 2)

            guide_strength = self.lane_guide_strength(lane)
            if guide_strength > 0:
                guide_alpha = int(58 * guide_strength)
                pygame.draw.polygon(surf, (*self.theme["white"], guide_alpha), polygon)

            if lane in active_lanes:
                pygame.draw.polygon(surf, (*self.theme["white"], 72), polygon)
                pygame.draw.polygon(surf, (*self.theme["perfect"], 86), polygon, 3)

            if self.hit_flash[lane] > time.time():
                alpha = int(165 * clamp((self.hit_flash[lane] - time.time()) / 0.30, 0, 1))
                pygame.draw.polygon(surf, (*self.theme["accent2"], alpha), polygon)

            for ratio in [0.34, 0.66]:
                points = []
                for k in range(16):
                    y = lerp(area.top + 12, area.bottom - 18, k / 15)
                    bounds = self.perspective_bounds_at_y(y)
                    x = lerp(bounds[lane], bounds[lane + 1], ratio)
                    points.append((int(x), int(y)))

                pygame.draw.lines(surf, (*self.theme["rail"], 165), False, points, 3)

        for j in range(20):
            t = ((j * 0.064 + tick * 0.38) % 1)
            y = lerp(area.top + 12, area.bottom - 18, t)
            bounds = self.perspective_bounds_at_y(y)
            thick = max(1, int(lerp(1, 4, t)))

            for lane in range(5):
                x1 = lerp(bounds[lane], bounds[lane + 1], 0.22)
                x2 = lerp(bounds[lane], bounds[lane + 1], 0.78)

                pygame.draw.line(
                    surf,
                    (*self.theme["sleeper"], int(lerp(40, 135, t))),
                    (int(x1), int(y)),
                    (int(x2), int(y)),
                    thick,
                )

        pad_y = area.bottom - 42
        note_labels = ["DO", "RE", "MI", "FA", "SOL"]

        for lane in range(5):
            bx = int(bottom_bounds[lane])
            bw = int(bottom_bounds[lane + 1] - bottom_bounds[lane])

            pad = pygame.Rect(bx + 4, pad_y, bw - 8, 38)

            pad_active = lane in active_lanes
            pad_color = self.theme["white"] if pad_active else self.theme["panel2"]
            pad_alpha = 230 if pad_active else 190
            border_color = self.theme["perfect"] if pad_active else self.theme["accent2"]
            pygame.draw.rect(surf, (*pad_color, pad_alpha), pad, border_radius=10)
            pygame.draw.rect(surf, (*border_color, 190), pad, 3 if pad_active else 2, border_radius=10)

            label_color = self.theme["note_label"] if pad_active else self.theme["text"]
            label_surface = self.font_small.render(note_labels[lane], True, label_color)
            surf.blit(label_surface, label_surface.get_rect(center=pad.center))

        self.canvas.blit(surf, (0, 0))

    def draw_judge_line(self):
        y = self.judge_y()
        bounds = self.perspective_bounds_at_y(y)

        color = self.theme["judge"]

        if self.judgement_timer > 0:
            if self.judgement_text.startswith("PERFECT"):
                color = self.theme["perfect"]
            elif self.judgement_text.startswith("GOOD"):
                color = self.theme["good"]
            elif self.judgement_text.startswith("HOLD"):
                color = self.theme["accent2"]
            elif self.judgement_text.startswith("MISS"):
                color = self.theme["miss"]

        x1 = int(bounds[0])
        x2 = int(bounds[-1])

        glow_rect(
            self.canvas,
            pygame.Rect(x1 - 8, y - 16, x2 - x1 + 16, 32),
            color,
            80,
            18,
            18,
        )

        pygame.draw.line(self.canvas, darken(color, 50), (x1, y + 8), (x2, y + 8), 10)
        pygame.draw.line(self.canvas, color, (x1, y), (x2, y), 9)
        pygame.draw.line(self.canvas, lighten(color, 45), (x1, y - 10), (x2, y - 10), 2)

        text_shadow(
            self.canvas,
            self.font_tiny,
            "PLATFORM CHECKPOINT",
            color,
            (x1 + 12, y + 22),
        )

    def draw_tiles(self):
        for tile in sorted(self.tiles, key=lambda t: t.y):
            self.draw_train_tile(tile)

    def draw_train_tile(self, tile):
        if tile.kind == "hold":
            self.draw_hold_train_tile(tile)
            return

        lanes = NOTE_DEFS[tile.note]["lanes"]
        y = tile.y

        area = self.play_area()
        t = clamp((y - area.top) / max(1, area.height), 0, 1)
        near = clamp(1 - abs(y - self.judge_y()) / 180, 0, 1)

        if len(lanes) == 1:
            lane = lanes[0]
            center_x = self.lane_center_x_at_y(lane, y)
            visual_width = self.lane_width_at_y(lane, y)

            width = int(visual_width * lerp(0.54, 0.82, t))
            height = int(lerp(30, 48, t))

            rect = pygame.Rect(0, 0, width, height)
            rect.center = (int(center_x), int(y))

            self.draw_single_train(rect, tile.note, near)

        else:
            bounds = self.perspective_bounds_at_y(y)
            left_lane = lanes[0]
            right_lane = lanes[-1]

            x1 = lerp(bounds[left_lane], bounds[left_lane + 1], 0.10)
            x2 = lerp(bounds[right_lane], bounds[right_lane + 1], 0.90)

            total_rect = pygame.Rect(int(x1), int(y - 24), int(x2 - x1), 48)

            unit_gap = 12
            unit_width = (total_rect.width - unit_gap) // 2

            left_rect = pygame.Rect(total_rect.left, total_rect.top, unit_width, total_rect.height)
            right_rect = pygame.Rect(
                total_rect.left + unit_width + unit_gap,
                total_rect.top,
                unit_width,
                total_rect.height,
            )

            self.draw_single_train(left_rect, tile.note, near)
            self.draw_single_train(right_rect, tile.note, near)

            coupling = pygame.Rect(left_rect.right + 2, total_rect.centery - 5, unit_gap - 4, 10)
            pygame.draw.rect(self.canvas, self.train_skin["outline"], coupling, border_radius=4)
            pygame.draw.rect(self.canvas, self.theme["white"], coupling.inflate(-4, -5), border_radius=3)

    def draw_hold_train_tile(self, tile):
        lanes = NOTE_DEFS[tile.note]["lanes"]
        lane = lanes[0]

        head_y = tile.y
        tail_y = tile.y - tile.length

        area = self.play_area()
        skin = self.train_skin

        if head_y < area.top - 140 or tail_y > area.bottom + 140:
            return

        body_surface = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)

        points_left = []
        points_right = []
        center_points = []

        steps = 24

        for i in range(steps + 1):
            ratio = i / steps
            y = lerp(tail_y, head_y, ratio)

            if y < area.top - 100 or y > area.bottom + 100:
                continue

            bounds = self.perspective_bounds_at_y(y)

            left = lerp(bounds[lane], bounds[lane + 1], 0.19)
            right = lerp(bounds[lane], bounds[lane + 1], 0.81)
            center = self.lane_center_x_at_y(lane, y)

            points_left.append((int(left), int(y)))
            points_right.append((int(right), int(y)))
            center_points.append((int(center), int(y)))

        if len(points_left) >= 2 and len(points_right) >= 2:
            body_points = points_left + list(reversed(points_right))

            if tile.holding:
                body_color = (*skin.get("hold_energy", skin["outline"]), 120)
                edge_color = (*self.theme["perfect"], 210)
                center_color = (*self.theme["white"], 180)
            else:
                body_color = (*skin.get("hold_body", skin["body"]), 145)
                edge_color = (*skin["outline"], 190)
                center_color = (*skin.get("hold_energy", skin["outline"]), 150)

            pygame.draw.polygon(body_surface, body_color, body_points)
            pygame.draw.lines(body_surface, edge_color, False, points_left, 4)
            pygame.draw.lines(body_surface, edge_color, False, points_right, 4)

            if len(center_points) >= 2:
                pygame.draw.lines(body_surface, center_color, False, center_points, 5)

            for j in range(0, len(center_points), 4):
                if j < len(points_left) and j < len(points_right):
                    pygame.draw.line(
                        body_surface,
                        (*skin.get("metal", self.theme["white"]), 125),
                        points_left[j],
                        points_right[j],
                        2,
                    )

        self.canvas.blit(body_surface, (0, 0))

        t = clamp((head_y - area.top) / max(1, area.height), 0, 1)
        near = clamp(1 - abs(head_y - self.judge_y()) / 180, 0, 1)

        center_x = self.lane_center_x_at_y(lane, head_y)
        visual_width = self.lane_width_at_y(lane, head_y)

        width = int(visual_width * lerp(0.58, 0.86, t))
        height = int(lerp(32, 50, t))

        head_rect = pygame.Rect(0, 0, width, height)
        head_rect.center = (int(center_x), int(head_y))

        self.draw_single_train(head_rect, tile.note, near)

        if area.top - 100 <= tail_y <= area.bottom + 100:
            tail_x = self.lane_center_x_at_y(lane, tail_y)
            tail_width = self.lane_width_at_y(lane, tail_y)

            tail_rect = pygame.Rect(0, 0, int(tail_width * 0.58), 14)
            tail_rect.center = (int(tail_x), int(tail_y))

            pygame.draw.rect(
                self.canvas,
                skin["outline"],
                tail_rect,
                border_radius=8,
            )

            pygame.draw.rect(
                self.canvas,
                skin.get("stripe3", self.theme["white"]),
                tail_rect.inflate(-8, -6),
                border_radius=5,
            )

    def draw_single_train(self, rect, label, near):
        skin = self.train_skin

        body = skin["body"]
        body_dark = skin.get("body_dark", darken(body, 35))
        front = skin["front"]
        outline = skin["outline"]
        window = skin["window"]
        window_glow = skin.get("window_glow", window)
        stripe1 = skin["stripe1"]
        stripe2 = skin["stripe2"]
        stripe3 = skin.get("stripe3", stripe2)
        metal = skin.get("metal", self.theme["white"])
        light = skin.get("light", outline)

        if near > 0.15:
            glow_rect(self.canvas, rect.inflate(6, 6), outline, int(80 * near), 16, 12)

        shadow_rect = rect.move(0, 8)
        pygame.draw.rect(self.canvas, (0, 0, 0), shadow_rect, border_radius=14)

        if skin["shape"] == "angular":
            points = [
                (rect.left + 9, rect.top),
                (rect.right - 18, rect.top),
                (rect.right, rect.centery),
                (rect.right - 18, rect.bottom),
                (rect.left + 9, rect.bottom),
                (rect.left, rect.centery),
            ]

            pygame.draw.polygon(self.canvas, body_dark, [(x, y + 4) for x, y in points])
            pygame.draw.polygon(self.canvas, body, points)
            pygame.draw.polygon(self.canvas, outline, points, 2)

            front_rect = pygame.Rect(rect.left + 2, rect.top + 4, max(24, rect.width // 5), rect.height - 8)
            pygame.draw.rect(self.canvas, front, front_rect, border_radius=8)

            for k in range(2):
                px = rect.left + rect.width // 3 + k * rect.width // 5
                pygame.draw.line(
                    self.canvas,
                    darken(metal, 35),
                    (px, rect.top + 6),
                    (px + 8, rect.bottom - 6),
                    1,
                )

            pygame.draw.circle(self.canvas, light, (rect.right - 12, rect.centery - 7), 3)
            pygame.draw.circle(self.canvas, light, (rect.right - 12, rect.centery + 7), 3)

        elif skin["shape"] == "round":
            pygame.draw.rect(self.canvas, body_dark, rect.move(0, 4), border_radius=20)
            pygame.draw.rect(self.canvas, body, rect, border_radius=22)
            pygame.draw.rect(self.canvas, outline, rect, 2, border_radius=22)

            front_rect = pygame.Rect(rect.left + 3, rect.top + 3, max(28, rect.width // 4), rect.height - 6)
            pygame.draw.rect(self.canvas, front, front_rect, border_radius=18)

            pygame.draw.arc(
                self.canvas,
                stripe1,
                pygame.Rect(rect.left + 8, rect.top + 4, rect.width - 16, rect.height - 8),
                0.0,
                3.14,
                2,
            )

            pygame.draw.circle(self.canvas, light, (rect.right - 12, rect.centery), 4)

        else:
            pygame.draw.rect(self.canvas, body_dark, rect.move(0, 4), border_radius=8)
            pygame.draw.rect(self.canvas, body, rect, border_radius=9)
            pygame.draw.rect(self.canvas, outline, rect, 2, border_radius=9)

            front_rect = pygame.Rect(rect.left + 3, rect.top + 4, max(24, rect.width // 4), rect.height - 8)
            pygame.draw.rect(self.canvas, front, front_rect, border_radius=6)

            pygame.draw.line(
                self.canvas,
                stripe1,
                (rect.left + rect.width // 4, rect.centery - 4),
                (rect.right - 8, rect.centery - 4),
                4,
            )
            pygame.draw.line(
                self.canvas,
                stripe2,
                (rect.left + rect.width // 4, rect.centery + 4),
                (rect.right - 8, rect.centery + 4),
                4,
            )

        highlight = pygame.Surface((rect.width, max(8, rect.height // 3)), pygame.SRCALPHA)
        pygame.draw.rect(highlight, (255, 255, 255, 45), highlight.get_rect(), border_radius=12)
        self.canvas.blit(highlight, rect.topleft)

        stripe_y1 = rect.top + rect.height // 2
        stripe_y2 = stripe_y1 + 6

        if skin["shape"] != "box":
            pygame.draw.line(
                self.canvas,
                stripe1,
                (rect.left + rect.width // 4, stripe_y1),
                (rect.right - 8, stripe_y1),
                4,
            )
            pygame.draw.line(
                self.canvas,
                stripe2,
                (rect.left + rect.width // 4, stripe_y2),
                (rect.right - 12, stripe_y2),
                3,
            )

        window_count = 2 if rect.width < 110 else 3
        window_w = max(12, rect.width // 8)
        spacing = 7
        start_x = rect.left + rect.width // 3

        for i in range(window_count):
            wx = start_x + i * (window_w + spacing)
            win_rect = pygame.Rect(wx, rect.top + 7, window_w, max(8, rect.height // 4))

            if win_rect.right < rect.right - 6:
                glow_rect(self.canvas, win_rect, window_glow, 30, 7, 4)
                pygame.draw.rect(self.canvas, darken(window, 45), win_rect.move(0, 2), border_radius=4)
                pygame.draw.rect(self.canvas, window, win_rect, border_radius=4)
                pygame.draw.rect(self.canvas, self.theme["white"], win_rect.inflate(-6, -4), 1, border_radius=3)

        pygame.draw.circle(self.canvas, outline, (rect.left + 10, rect.centery - 5), 3)
        pygame.draw.circle(self.canvas, outline, (rect.left + 10, rect.centery + 5), 3)

        if near > 0.35:
            pygame.draw.circle(self.canvas, light, (rect.left + 10, rect.centery - 5), 5)
            pygame.draw.circle(self.canvas, light, (rect.left + 10, rect.centery + 5), 5)

        label_font = self.font_small if rect.width >= 100 else self.font_tiny

        label_box = pygame.Rect(0, 0, max(34, rect.width // 3), max(18, rect.height // 2))
        label_box.center = rect.center

        pygame.draw.rect(
            self.canvas,
            (*self.theme["white"], 38),
            label_box,
            border_radius=8,
        )

        text_shadow(
            self.canvas,
            label_font,
            label,
            self.theme["note_label"],
            rect.center,
            center=True,
        )

    def draw_hud(self):
        area = self.play_area()

        x = area.right + 28
        width = BASE_WIDTH - x - 34

        score_rect = pygame.Rect(x, 84, width, 88)
        combo_rect = pygame.Rect(x, 184, width, 88)
        status_rect = pygame.Rect(x, 284, width, 148)

        draw_panel(self.canvas, score_rect, self.theme, 208, self.theme["accent2"], 16)
        draw_panel(self.canvas, combo_rect, self.theme, 208, self.theme["accent"], 16)
        draw_panel(self.canvas, status_rect, self.theme, 208, self.theme["perfect"], 16)

        text_shadow(self.canvas, self.font_small, self.t("score").upper(), self.theme["muted"], (score_rect.left + 16, score_rect.top + 12))
        text_shadow(self.canvas, self.font_h2, str(self.score), self.theme["text"], (score_rect.left + 16, score_rect.top + 38))

        text_shadow(self.canvas, self.font_small, self.t("combo").upper(), self.theme["muted"], (combo_rect.left + 16, combo_rect.top + 12))
        text_shadow(self.canvas, self.font_h2, str(self.combo), self.theme["text"], (combo_rect.left + 16, combo_rect.top + 38))

        status_text = {
            "TRACKING ON": self.t("tracking_on"),
            "HAND LOST": self.t("hand_lost"),
            "CAMERA OFF": self.t("camera_off"),
        }.get(self.detector.status, self.t("none"))

        track = self.selected_track()
        track_title = track.get("display_title", track.get("title", "TRACK"))
        if len(track_title) > 18:
            track_title = track_title[:17] + "…"

        rows = [
            (self.t("track"), track_title),
            (self.t("difficulty"), self.difficulty_name),
            (self.t("miss"), f"{self.miss_count} / {self.diff['miss_limit']}"),
            (self.t("current_input"), self.camera_active_note or self.get_keyboard_active_note() or self.t("none")),
            (self.t("status"), status_text),
        ]

        draw_aligned_rows(
            self.canvas,
            self.font_small,
            self.font_small,
            rows,
            status_rect.left + 16,
            status_rect.right - 16,
            status_rect.top + 14,
            24,
            self.theme["muted"],
            self.theme["text"],
        )

        if self.judgement_timer > 0 and self.judgement_text:
            if self.judgement_text.startswith("PERFECT"):
                color = self.theme["perfect"]
            elif self.judgement_text.startswith("GOOD"):
                color = self.theme["good"]
            elif self.judgement_text.startswith("HOLD"):
                color = self.theme["accent2"]
            else:
                color = self.theme["miss"]

            judge_font = make_font(50 + min(self.combo, 40) // 4, True)

            text_shadow(
                self.canvas,
                judge_font,
                self.judgement_text,
                color,
                (area.centerx, area.top + 56),
                center=True,
            )

            if self.combo >= 2:
                combo_font = make_font(32 + min(self.combo, 40) // 5, True)
                text_shadow(
                    self.canvas,
                    combo_font,
                    f"{self.combo} COMBO",
                    self.theme["accent2"],
                    (area.centerx, area.top + 102),
                    center=True,
                )

        text_shadow(
            self.canvas,
            self.font_small,
            self.t("hint_game"),
            self.theme["muted"],
            (area.left, 30),
        )

    def draw_camera_panel(self, menu_mode=True):
        if not self.show_camera_preview:
            return

        if menu_mode:
            rect = pygame.Rect(BASE_WIDTH - 360, 220, 320, 278)
        else:
            rect = pygame.Rect(BASE_WIDTH - 290, BASE_HEIGHT - 212, 258, 190)

        if self.detector.status == "TRACKING ON":
            border = self.theme["perfect"]
        elif self.detector.status == "HAND LOST":
            border = self.theme["accent"]
        else:
            border = self.theme["miss"]

        draw_panel(self.canvas, rect, self.theme, 215, border, 18)

        text_shadow(
            self.canvas,
            self.font_body,
            self.t("camera"),
            self.theme["accent2"],
            (rect.left + 14, rect.top + 12),
        )

        video_rect = pygame.Rect(
            rect.left + 12,
            rect.top + 46,
            rect.width - 24,
            int(rect.height * 0.44),
        )

        pygame.draw.rect(self.canvas, self.theme["bg_top"], video_rect, border_radius=12)

        frame = self.detector.last_frame_rgb

        if frame is None or self.detector.status == "CAMERA OFF":
            if self.language == "KR":
                camera_lines = ["카메라를 연결해 주세요", "키보드/마우스로 플레이 가능"]
            elif self.language == "JP":
                camera_lines = ["カメラを接続してください", "キーボード/マウスで操作できます"]
            else:
                camera_lines = ["Connect a camera", "Keyboard / mouse available"]

            line_y = video_rect.centery - 18
            for i, line in enumerate(camera_lines):
                text_shadow(
                    self.canvas,
                    self.font_small,
                    line,
                    self.theme["miss"] if i == 0 else self.theme["muted"],
                    (video_rect.centerx, line_y + i * 34),
                    center=True,
                    offset=(3, 3),
                )
        else:
            try:
                resized = cv2.resize(frame, (video_rect.width, video_rect.height))
                surface = pygame.surfarray.make_surface(np.rot90(resized))
                self.canvas.blit(surface, video_rect.topleft)
                pygame.draw.rect(self.canvas, border, video_rect, 2, border_radius=12)
            except Exception:
                pass

        status_text = {
            "TRACKING ON": self.t("tracking_on"),
            "HAND LOST": self.t("hand_lost"),
            "CAMERA OFF": self.t("camera_off"),
        }.get(self.detector.status, self.t("none"))

        input_text = {
            "THUMB BACK": "THUMB BACK",
            "THUMB HOLD": "THUMB HOLD",
            "THUMB READY": "THUMB READY",
            "WAIT THUMB RELEASE": "WAIT THUMB RELEASE",
        }.get(self.menu_gesture.status_text, self.camera_active_note or self.get_keyboard_active_note() or self.t("none"))

        lock_left = max(0.0, self.menu_lock_until - time.time())

        rows = [
            (self.t("status"), status_text),
            (self.t("input"), input_text),
            ("Dwell", f"{self.dwell_progress * 100:.0f}%" if menu_mode else "-"),
            ("Lock", f"{lock_left:.1f}s" if lock_left > 0 else "-"),
            (self.t("hover"), self.cursor.hover_button_text if menu_mode else "-"),
        ]

        draw_aligned_rows(
            self.canvas,
            self.font_tiny,
            self.font_tiny,
            rows,
            rect.left + 14,
            rect.right - 14,
            video_rect.bottom + 10,
            17,
            self.theme["muted"],
            self.theme["text"],
        )

    def draw_pause_overlay(self):
        overlay = pygame.Surface((BASE_WIDTH, BASE_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 168))
        self.canvas.blit(overlay, (0, 0))

        box = pygame.Rect(BASE_WIDTH // 2 - 270, BASE_HEIGHT // 2 - 220, 540, 430)

        draw_panel(self.canvas, box, self.theme, 228, self.theme["accent2"], 24)

        text_shadow(
            self.canvas,
            self.font_title,
            self.t("paused"),
            self.theme["accent2"],
            (box.centerx, box.top + 70),
            center=True,
        )

        self.draw_buttons(self.get_pause_buttons())

    def draw_result_screen(self):
        self.draw_menu_rails()
        self.draw_title_block(self.t("result"))

        result = self.last_result
        rank = result.get("rank", "C")

        if rank == "S":
            color = self.theme["perfect"]
        elif rank == "A":
            color = self.theme["accent2"]
        elif rank == "B":
            color = self.theme["good"]
        else:
            color = self.theme["miss"]

        card = pygame.Rect(BASE_WIDTH // 2 - 360, 218, 720, 330)

        draw_panel(self.canvas, card, self.theme, 226, color, 22)

        text_shadow(
            self.canvas,
            make_font(92, True),
            rank,
            color,
            (card.left + 110, card.top + 108),
            center=True,
        )

        left_rows = [
            (self.t("final_score"), result.get("score", 0)),
            (self.t("best_score"), result.get("best", 0)),
            (self.t("max_combo"), result.get("max_combo", 0)),
        ]

        right_rows = [
            ("PERFECT", result.get("perfect", 0)),
            ("GOOD", result.get("good", 0)),
            (self.t("miss"), result.get("miss", 0)),
            (self.t("accuracy"), f"{result.get('accuracy', 0):.1f}%"),
        ]

        draw_aligned_rows(
            self.canvas,
            self.font_body,
            self.font_body,
            left_rows,
            card.left + 210,
            card.left + 430,
            card.top + 68,
            52,
            self.theme["muted"],
            self.theme["text"],
        )

        draw_aligned_rows(
            self.canvas,
            self.font_body,
            self.font_body,
            right_rows,
            card.left + 455,
            card.right - 34,
            card.top + 56,
            42,
            self.theme["muted"],
            self.theme["text"],
        )

        if self.best_updated:
            text_shadow(
                self.canvas,
                self.font_small,
                self.t("new_record"),
                self.theme["perfect"],
                (card.left + 212, card.bottom - 60),
            )

        self.draw_buttons(self.get_result_buttons())
        self.draw_camera_panel(menu_mode=True)

    def blit_scaled(self):
        self.screen.fill((0, 0, 0))

        scaled_width = int(BASE_WIDTH * self.scale)
        scaled_height = int(BASE_HEIGHT * self.scale)

        scaled = pygame.transform.smoothscale(self.canvas, (scaled_width, scaled_height))
        self.screen.blit(scaled, self.offset)
        pygame.display.flip()
