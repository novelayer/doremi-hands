import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame


# =====================================================
# DoReMi Hands
# 5 Lane + LA/SI Combo + Embedded Camera Preview
#
# 기본 5칸: 도 레 미 파 솔
# 라: 레+미 동시 타일 / 검지+중지
# 시: 파+솔 동시 타일 / 약지+새끼
#
# 업그레이드 내용:
# - BGM은 타일 성공/실패와 상관없이 계속 재생
# - 손가락 입력 효과음 제거
# - 손가락 인식이 따라올 수 있도록 속도 완화
# - 판정 범위 확대
# - 손가락을 누르고 있어도 타이밍에 맞으면 인정
# =====================================================


# =====================================================
# 화면 및 게임 기본 설정
# =====================================================
WIDTH = 1100
HEIGHT = 760
FPS = 60

LANE_COUNT = 5
LANE_WIDTH = WIDTH // LANE_COUNT

PAD_HEIGHT = 110
PAD_TOP = HEIGHT - PAD_HEIGHT

JUDGE_LINE_Y = PAD_TOP - 45

NOTE_WIDTH = 122
NOTE_HEIGHT = 44

CAMERA_INDEX = 0

CAMERA_PREVIEW_WIDTH = 260
CAMERA_PREVIEW_HEIGHT = 195

GAME_TIME = 120
MAX_MISSES = 30

# 속도 완화
PIXELS_PER_SECOND = 185

# 판정 범위 완화
PERFECT_TIME_RANGE = 0.22
GOOD_TIME_RANGE = 0.48

# 타일이 판정선까지 내려오는 데 필요한 시간
TRAVEL_TIME = (JUDGE_LINE_Y + NOTE_HEIGHT) / PIXELS_PER_SECOND

# 성공/실패 시각 피드백 시간
HIT_FLASH_DURATION = 0.28
MISS_FLASH_DURATION = 0.18

# 같은 음이 너무 빨리 중복 처리되지 않도록 하는 시간
INPUT_COOLDOWN = 0.24

# 0=도, 1=레, 2=미, 3=파, 4=솔, 5=라, 6=시
NOTE_KOREAN = ["도", "레", "미", "파", "솔", "라", "시"]
NOTE_ENGLISH = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]
NOTE_FREQS = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88]

BASE_PAD_LABELS = ["도", "레", "미", "파", "솔"]
BASE_INPUT_LABELS = ["엄지", "검지", "중지", "약지", "새끼"]

# 각 음이 사용하는 레인
NOTE_LANES = {
    0: [0],      # 도
    1: [1],      # 레
    2: [2],      # 미
    3: [3],      # 파
    4: [4],      # 솔
    5: [1, 2],   # 라 = 레 + 미
    6: [3, 4],   # 시 = 파 + 솔
}

KEY_TO_NOTE = {
    pygame.K_1: 0,
    pygame.K_2: 1,
    pygame.K_3: 2,
    pygame.K_4: 3,
    pygame.K_5: 4,
    pygame.K_6: 5,
    pygame.K_7: 6,
}


# =====================================================
# 멜로디 패턴
# 떴다 떴다 비행기 계열
#
# 도 도 솔 솔 라 라 솔
# 파 파 미 미 레 레 도
# 솔 솔 파 파 미 미 레
# 솔 솔 파 파 미 미 레
# 도 도 솔 솔 라 라 솔
# 파 파 미 미 레 레 도
# =====================================================
MELODY_PATTERN = [
    0, 0, 4, 4, 5, 5, 4,
    3, 3, 2, 2, 1, 1, 0,

    4, 4, 3, 3, 2, 2, 1,
    4, 4, 3, 3, 2, 2, 1,

    0, 0, 4, 4, 5, 5, 4,
    3, 3, 2, 2, 1, 1, 0,
]

# 전체 박자 완화
BEAT_INTERVAL = 0.78
LEAD_IN_TIME = 2.0


# =====================================================
# 사운드 생성 함수
# =====================================================
def create_tone(frequency, duration=0.68, volume=0.38, sample_rate=44100):
    """
    BGM 음 생성 함수.
    duration을 길게 잡아 BGM이 끊기지 않고 이어지는 느낌을 준다.
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)

    # 기본음 + 약한 배음
    wave = np.sin(2 * np.pi * frequency * t)
    wave += 0.15 * np.sin(2 * np.pi * frequency * 2 * t)

    wave = wave / np.max(np.abs(wave))

    fade_in_samples = min(900, len(wave) // 8)
    fade_out_samples = min(4500, len(wave) // 3)

    if fade_in_samples > 0:
        wave[:fade_in_samples] *= np.linspace(0, 1, fade_in_samples)

    if fade_out_samples > 0:
        wave[-fade_out_samples:] *= np.linspace(1, 0, fade_out_samples)

    audio = (wave * volume * 32767).astype(np.int16)
    return pygame.sndarray.make_sound(audio)


# =====================================================
# 타일 클래스
# =====================================================
class NoteTile:
    def __init__(self, note_index, target_time):
        self.note_index = note_index
        self.target_time = target_time
        self.lanes = NOTE_LANES[note_index]
        self.y = -NOTE_HEIGHT
        self.rects = []

    def update_position(self, now):
        self.y = (
            JUDGE_LINE_Y
            - NOTE_HEIGHT / 2
            - (self.target_time - now) * PIXELS_PER_SECOND
        )

        self.rects = []

        for lane in self.lanes:
            x = lane * LANE_WIDTH + (LANE_WIDTH - NOTE_WIDTH) // 2
            rect = pygame.Rect(x, int(self.y), NOTE_WIDTH, NOTE_HEIGHT)
            self.rects.append(rect)

    def draw(self, screen, font):
        for rect in self.rects:
            pygame.draw.rect(screen, (24, 24, 24), rect, border_radius=10)

            label = font.render(NOTE_KOREAN[self.note_index], True, (255, 255, 255))
            screen.blit(
                label,
                (
                    rect.centerx - label.get_width() // 2,
                    rect.centery - label.get_height() // 2,
                ),
            )

    def time_diff(self, now):
        return abs(now - self.target_time)

    def is_in_hit_time(self, now):
        return self.time_diff(now) <= GOOD_TIME_RANGE

    def is_perfect_time(self, now):
        return self.time_diff(now) <= PERFECT_TIME_RANGE

    def is_missed(self, now):
        return now > self.target_time + GOOD_TIME_RANGE


# =====================================================
# 손가락 인식 클래스
# =====================================================
class FingerDetector:
    def __init__(self, camera_index=0):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )

        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

        if not self.cap.isOpened():
            print("카메라를 열 수 없습니다.")
            print("카메라 권한 또는 카메라 번호를 확인하세요.")
            sys.exit()

        self.prev_note_pressed = [False] * 7

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()

    def make_empty_camera_surface(self):
        empty_surface = pygame.Surface((CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT))
        empty_surface.fill((20, 20, 20))
        return empty_surface

    def get_events(self):
        ret, frame = self.cap.read()

        if not ret:
            return [False] * 7, [False] * 7, [False] * 5, self.make_empty_camera_surface()

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        finger_pressed = [False] * 5
        note_pressed = [False] * 7

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]

            self.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
            )

            lm = hand_landmarks.landmark

            # 검지, 중지, 약지, 새끼
            finger_pressed[1] = lm[8].y > lm[6].y
            finger_pressed[2] = lm[12].y > lm[10].y
            finger_pressed[3] = lm[16].y > lm[14].y
            finger_pressed[4] = lm[20].y > lm[18].y

            # 엄지
            thumb_tip_x = lm[4].x
            thumb_ip_x = lm[3].x
            thumb_mcp_x = lm[2].x
            finger_pressed[0] = (
                abs(thumb_tip_x - thumb_mcp_x)
                < abs(thumb_ip_x - thumb_mcp_x) * 1.2
            )

            # 조합음
            la_combo = finger_pressed[1] and finger_pressed[2]
            si_combo = finger_pressed[3] and finger_pressed[4]

            note_pressed[5] = la_combo
            note_pressed[6] = si_combo

            # 단일음은 조합음이 아닐 때만
            note_pressed[0] = finger_pressed[0]
            note_pressed[1] = finger_pressed[1] and not la_combo
            note_pressed[2] = finger_pressed[2] and not la_combo
            note_pressed[3] = finger_pressed[3] and not si_combo
            note_pressed[4] = finger_pressed[4] and not si_combo

            line1 = []

            for i in range(5):
                state = "ON" if note_pressed[i] else "OFF"
                line1.append(f"{NOTE_ENGLISH[i]}:{state}")

            la_state = "ON" if note_pressed[5] else "OFF"
            si_state = "ON" if note_pressed[6] else "OFF"

            cv2.putText(
                frame,
                " ".join(line1),
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"LA:{la_state}  SI:{si_state}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                "LA=Index+Middle / SI=Ring+Pinky",
                (20, frame.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        else:
            cv2.putText(
                frame,
                "Show one hand",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(
            frame_rgb,
            (CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT),
        )

        camera_surface = pygame.surfarray.make_surface(np.rot90(frame_rgb))

        # 새로 접힌 순간
        new_events = []

        for i in range(7):
            new_events.append(note_pressed[i] and not self.prev_note_pressed[i])

        self.prev_note_pressed = note_pressed

        return new_events, note_pressed, finger_pressed, camera_surface


# =====================================================
# 게임 상태 초기화
# =====================================================
def reset_game():
    start = time.time()

    return {
        "tiles": [],
        "score": 0,
        "combo": 0,
        "misses": 0,
        "start_time": start,
        "song_start_time": start + LEAD_IN_TIME,

        # 타일 생성과 BGM 재생을 분리
        "next_tile_index": 0,
        "next_bgm_index": 0,

        "message": "BGM에 맞춰 손가락으로 연주하세요",
        "message_time": time.time(),
        "game_over": False,
        "song_finished": False,

        # 시각 피드백
        "hit_flash_until": 0,
        "miss_flash_until": 0,
        "flash_note_index": None,
        "judge_result": "",

        # 입력 쿨다운
        "input_cooldown_until": [0] * 7,
    }


# =====================================================
# 현재 가까운 라/시 조합 타일 확인
# =====================================================
def get_active_combo_note(game, now):
    closest_combo = None
    closest_diff = 999

    for tile in game["tiles"]:
        if tile.note_index in [5, 6]:
            diff = abs(now - tile.target_time)

            if diff < 1.0 and diff < closest_diff:
                closest_combo = tile.note_index
                closest_diff = diff

    return closest_combo


# =====================================================
# BGM 음 재생
# =====================================================
def play_bgm_note(bgm_sounds, note_index):
    channel = pygame.mixer.find_channel()

    if channel is not None:
        channel.play(bgm_sounds[note_index])
    else:
        bgm_sounds[note_index].play()


# =====================================================
# 가장 가까운 판정 가능 타일 찾기
# =====================================================
def find_hitable_tile(note_index, game, now):
    hit_tile = None
    best_diff = 999

    for tile in game["tiles"]:
        if tile.note_index == note_index and tile.is_in_hit_time(now):
            diff = tile.time_diff(now)

            if diff < best_diff:
                best_diff = diff
                hit_tile = tile

    return hit_tile


# =====================================================
# 입력 판정 함수
# =====================================================
def handle_note_input(note_index, game, now):
    """
    입력 효과음은 내지 않는다.
    성공/실패 피드백은 화면 색상으로 처리한다.
    """
    if now < game["input_cooldown_until"][note_index]:
        return

    hit_tile = find_hitable_tile(note_index, game, now)

    # 유연하게 플레이하기 위해 빈 곳을 눌러도 바로 MISS 처리하지 않음
    if hit_tile is None:
        return

    perfect = hit_tile.is_perfect_time(now)
    game["tiles"].remove(hit_tile)

    if perfect:
        gained = 150 + game["combo"] * 8
        game["message"] = f"{NOTE_KOREAN[note_index]} PERFECT! Combo {game['combo'] + 1}"
        game["judge_result"] = "PERFECT"
    else:
        gained = 100 + game["combo"] * 5
        game["message"] = f"{NOTE_KOREAN[note_index]} GOOD! Combo {game['combo'] + 1}"
        game["judge_result"] = "GOOD"

    game["score"] += gained
    game["combo"] += 1
    game["message_time"] = time.time()

    game["hit_flash_until"] = now + HIT_FLASH_DURATION
    game["miss_flash_until"] = 0
    game["flash_note_index"] = note_index

    game["input_cooldown_until"][note_index] = now + INPUT_COOLDOWN


# =====================================================
# 게임창 안 카메라 미리보기 그리기
# =====================================================
def draw_camera_preview(screen, camera_surface, small_font):
    preview_x = WIDTH - CAMERA_PREVIEW_WIDTH - 25
    preview_y = PAD_TOP - CAMERA_PREVIEW_HEIGHT - 30

    shadow_rect = pygame.Rect(
        preview_x + 6,
        preview_y + 6,
        CAMERA_PREVIEW_WIDTH,
        CAMERA_PREVIEW_HEIGHT,
    )
    pygame.draw.rect(screen, (85, 85, 85), shadow_rect, border_radius=12)

    preview_rect = pygame.Rect(
        preview_x,
        preview_y,
        CAMERA_PREVIEW_WIDTH,
        CAMERA_PREVIEW_HEIGHT,
    )

    pygame.draw.rect(screen, (20, 20, 20), preview_rect, border_radius=12)
    screen.blit(camera_surface, (preview_x, preview_y))
    pygame.draw.rect(screen, (255, 255, 255), preview_rect, 3, border_radius=12)

    label_surface = pygame.Surface((CAMERA_PREVIEW_WIDTH, 28))
    label_surface.set_alpha(145)
    label_surface.fill((0, 0, 0))
    screen.blit(label_surface, (preview_x, preview_y))

    camera_label = small_font.render("Hand Camera", True, (255, 255, 255))
    screen.blit(camera_label, (preview_x + 10, preview_y + 6))


# =====================================================
# 메인 게임
# =====================================================
def main():
    pygame.mixer.pre_init(44100, -16, 1, 512)
    pygame.init()
    pygame.mixer.init()
    pygame.mixer.set_num_channels(32)

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("DoReMi Hands - BGM Piano Tiles")

    clock = pygame.time.Clock()

    font = pygame.font.SysFont("AppleGothic", 30)
    small_font = pygame.font.SysFont("AppleGothic", 18)
    mid_font = pygame.font.SysFont("AppleGothic", 22)
    big_font = pygame.font.SysFont("AppleGothic", 64)

    bgm_sounds = [
        create_tone(freq, duration=0.68, volume=0.38)
        for freq in NOTE_FREQS
    ]

    detector = FingerDetector(CAMERA_INDEX)
    game = reset_game()

    camera_surface = pygame.Surface((CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT))
    camera_surface.fill((20, 20, 20))

    running = True

    while running:
        clock.tick(FPS)

        now = time.time()

        key_events = [False] * 7
        mouse_events = [False] * 7

        # ---------------------------------------------
        # Pygame 이벤트
        # ---------------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                if game["game_over"] and event.key in [
                    pygame.K_r,
                    pygame.K_SPACE,
                    pygame.K_RETURN,
                ]:
                    pygame.mixer.stop()
                    game = reset_game()
                    detector.prev_note_pressed = [False] * 7

                if event.key in KEY_TO_NOTE:
                    note_index = KEY_TO_NOTE[event.key]
                    key_events[note_index] = True

            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()

                if game["game_over"]:
                    pygame.mixer.stop()
                    game = reset_game()
                    detector.prev_note_pressed = [False] * 7
                else:
                    if my >= PAD_TOP:
                        lane = mx // LANE_WIDTH
                        active_combo = get_active_combo_note(game, now)

                        if active_combo == 5 and lane in [1, 2]:
                            mouse_events[5] = True
                        elif active_combo == 6 and lane in [3, 4]:
                            mouse_events[6] = True
                        else:
                            if 0 <= lane < 5:
                                mouse_events[lane] = True

        # ---------------------------------------------
        # 손가락 이벤트
        # ---------------------------------------------
        (
            finger_events,
            current_note_state,
            current_finger_state,
            camera_surface,
        ) = detector.get_events()

        # 핵심:
        # 손가락은 '새로 접힌 순간'뿐 아니라 '접고 있는 상태'도 인정한다.
        # 그래야 손가락 인식이 조금 느려도 게임이 가능해진다.
        input_events = [
            key_events[i] or mouse_events[i] or finger_events[i] or current_note_state[i]
            for i in range(7)
        ]

        elapsed = now - game["start_time"]
        remaining_time = max(0, int(GAME_TIME - elapsed))

        # ---------------------------------------------
        # 게임 진행
        # ---------------------------------------------
        if not game["game_over"]:
            # 1. 타일 생성
            while game["next_tile_index"] < len(MELODY_PATTERN):
                note_index = MELODY_PATTERN[game["next_tile_index"]]
                target_time = (
                    game["song_start_time"]
                    + game["next_tile_index"] * BEAT_INTERVAL
                )
                spawn_time = target_time - TRAVEL_TIME

                if now >= spawn_time:
                    game["tiles"].append(NoteTile(note_index, target_time))
                    game["next_tile_index"] += 1
                else:
                    break

            # 2. BGM 재생
            # 타일 성공/실패와 관계없이 별도 스케줄로 무조건 재생
            while game["next_bgm_index"] < len(MELODY_PATTERN):
                note_index = MELODY_PATTERN[game["next_bgm_index"]]
                bgm_time = (
                    game["song_start_time"]
                    + game["next_bgm_index"] * BEAT_INTERVAL
                )

                if now >= bgm_time:
                    play_bgm_note(bgm_sounds, note_index)
                    game["next_bgm_index"] += 1
                else:
                    break

            # 3. 타일 위치 갱신
            for tile in game["tiles"]:
                tile.update_position(now)

            # 4. 입력 처리
            for note_index, pressed in enumerate(input_events):
                if pressed:
                    handle_note_input(note_index, game, now)

            # 5. 놓친 타일 처리
            for tile in game["tiles"][:]:
                if tile.is_missed(now):
                    game["tiles"].remove(tile)
                    game["misses"] += 1
                    game["combo"] = 0
                    game["message"] = f"{NOTE_KOREAN[tile.note_index]} 타일을 놓쳤어요!"
                    game["message_time"] = time.time()
                    game["judge_result"] = "MISS"
                    game["miss_flash_until"] = now + MISS_FLASH_DURATION
                    game["hit_flash_until"] = 0
                    game["flash_note_index"] = tile.note_index

            # 6. 곡 완료 처리
            if (
                game["next_bgm_index"] >= len(MELODY_PATTERN)
                and game["next_tile_index"] >= len(MELODY_PATTERN)
                and len(game["tiles"]) == 0
            ):
                game["song_finished"] = True
                game["game_over"] = True
                game["message"] = "곡 완료!"
                game["message_time"] = time.time()

            if game["misses"] >= MAX_MISSES or remaining_time <= 0:
                game["game_over"] = True

        # ---------------------------------------------
        # 화면 그리기
        # ---------------------------------------------
        screen.fill((245, 242, 235))

        active_combo = get_active_combo_note(game, now)

        hit_flash_active = now < game["hit_flash_until"]
        miss_flash_active = now < game["miss_flash_until"]
        flash_note_index = game["flash_note_index"]

        # 레인 배경
        for i in range(LANE_COUNT):
            x = i * LANE_WIDTH

            lane_color = (238, 234, 224) if i % 2 == 0 else (230, 226, 216)

            if flash_note_index is not None:
                if i in NOTE_LANES.get(flash_note_index, []):
                    if hit_flash_active:
                        lane_color = (200, 232, 205)
                    elif miss_flash_active:
                        lane_color = (235, 205, 205)

            pygame.draw.rect(screen, lane_color, (x, 0, LANE_WIDTH, PAD_TOP))
            pygame.draw.line(screen, (190, 185, 175), (x, 0), (x, HEIGHT), 2)

            note_label = font.render(BASE_PAD_LABELS[i], True, (35, 35, 35))
            input_label = small_font.render(BASE_INPUT_LABELS[i], True, (80, 80, 80))
            key_label = small_font.render(f"Key {i + 1}", True, (110, 110, 110))

            if active_combo == 5 and i in [1, 2]:
                note_label = font.render("라", True, (35, 90, 40))
                input_label = small_font.render("검지+중지", True, (35, 90, 40))
                key_label = small_font.render("Key 6", True, (35, 90, 40))

            if active_combo == 6 and i in [3, 4]:
                note_label = font.render("시", True, (35, 90, 40))
                input_label = small_font.render("약지+새끼", True, (35, 90, 40))
                key_label = small_font.render("Key 7", True, (35, 90, 40))

            screen.blit(
                note_label,
                (x + LANE_WIDTH // 2 - note_label.get_width() // 2, 18),
            )
            screen.blit(
                input_label,
                (x + LANE_WIDTH // 2 - input_label.get_width() // 2, 52),
            )
            screen.blit(
                key_label,
                (x + LANE_WIDTH // 2 - key_label.get_width() // 2, 78),
            )

            pressed = False

            if i < 5 and current_note_state[i]:
                pressed = True

            if active_combo == 5 and i in [1, 2] and current_note_state[5]:
                pressed = True

            if active_combo == 6 and i in [3, 4] and current_note_state[6]:
                pressed = True

            if pressed:
                pygame.draw.circle(screen, (80, 170, 100), (x + LANE_WIDTH // 2, 112), 13)
            else:
                pygame.draw.circle(screen, (175, 175, 175), (x + LANE_WIDTH // 2, 112), 8)

        pygame.draw.line(screen, (190, 185, 175), (WIDTH - 1, 0), (WIDTH - 1, HEIGHT), 2)

        # 타일
        for tile in game["tiles"]:
            tile.draw(screen, font)

        # 판정선 색상
        judge_color = (230, 70, 70)

        if hit_flash_active:
            judge_color = (60, 190, 95)
        elif miss_flash_active:
            judge_color = (230, 70, 70)

        pygame.draw.line(screen, judge_color, (0, JUDGE_LINE_Y), (WIDTH, JUDGE_LINE_Y), 7)

        judge_text = small_font.render("판정선", True, judge_color)
        screen.blit(judge_text, (15, JUDGE_LINE_Y + 8))

        if hit_flash_active and game["judge_result"] in ["PERFECT", "GOOD"]:
            result_text = big_font.render(game["judge_result"], True, (60, 190, 95))
            screen.blit(
                result_text,
                (
                    WIDTH // 2 - result_text.get_width() // 2,
                    JUDGE_LINE_Y - 120,
                ),
            )

        # 아래 클릭 패드
        mouse_x, mouse_y = pygame.mouse.get_pos()

        for i in range(LANE_COUNT):
            x = i * LANE_WIDTH
            pad_rect = pygame.Rect(x, PAD_TOP, LANE_WIDTH, PAD_HEIGHT)

            is_hover = pad_rect.collidepoint(mouse_x, mouse_y)

            pad_note_text = BASE_PAD_LABELS[i]
            pad_info_text = BASE_INPUT_LABELS[i]
            pad_key_text = f"{i + 1}"

            combo_pad = False

            if active_combo == 5 and i in [1, 2]:
                pad_note_text = "라"
                pad_info_text = "검지+중지"
                pad_key_text = "6"
                combo_pad = True

            if active_combo == 6 and i in [3, 4]:
                pad_note_text = "시"
                pad_info_text = "약지+새끼"
                pad_key_text = "7"
                combo_pad = True

            is_pressed = False

            if i < 5 and current_note_state[i]:
                is_pressed = True

            if active_combo == 5 and i in [1, 2] and current_note_state[5]:
                is_pressed = True

            if active_combo == 6 and i in [3, 4] and current_note_state[6]:
                is_pressed = True

            pad_color = (224, 218, 204)

            if flash_note_index is not None and i in NOTE_LANES.get(flash_note_index, []):
                if hit_flash_active:
                    pad_color = (110, 205, 130)
                elif miss_flash_active:
                    pad_color = (230, 160, 160)
                elif combo_pad:
                    pad_color = (205, 228, 200)
            else:
                if is_pressed:
                    pad_color = (110, 190, 125)
                elif combo_pad:
                    pad_color = (205, 228, 200)
                elif is_hover:
                    pad_color = (210, 205, 190)

            pygame.draw.rect(screen, pad_color, pad_rect)
            pygame.draw.rect(screen, (120, 115, 105), pad_rect, 2)

            pad_note = font.render(pad_note_text, True, (30, 30, 30))
            pad_info = small_font.render(pad_info_text, True, (70, 70, 70))
            pad_key = small_font.render(f"Key {pad_key_text}", True, (95, 95, 95))

            screen.blit(
                pad_note,
                (x + LANE_WIDTH // 2 - pad_note.get_width() // 2, PAD_TOP + 14),
            )
            screen.blit(
                pad_info,
                (x + LANE_WIDTH // 2 - pad_info.get_width() // 2, PAD_TOP + 48),
            )
            screen.blit(
                pad_key,
                (x + LANE_WIDTH // 2 - pad_key.get_width() // 2, PAD_TOP + 73),
            )

        # 정보 표시
        info_text = mid_font.render(
            f"Score: {game['score']}   Combo: {game['combo']}   Miss: {game['misses']}/{MAX_MISSES}   Time: {remaining_time}",
            True,
            (30, 30, 30),
        )
        screen.blit(info_text, (20, HEIGHT - 150))

        guide_text = small_font.render(
            "BGM은 계속 재생됩니다 | 도~솔: 한 손가락 | 라: 검지+중지 | 시: 약지+새끼 | Key 1~7 | ESC 종료",
            True,
            (60, 60, 60),
        )
        screen.blit(guide_text, (20, HEIGHT - 126))

        # 시작 전 카운트다운
        time_until_song = game["song_start_time"] - now

        if time_until_song > 0 and not game["game_over"]:
            count_text = big_font.render(f"{time_until_song:.1f}", True, (30, 30, 30))
            start_text = mid_font.render("잠시 후 BGM 시작", True, (70, 70, 70))

            screen.blit(
                count_text,
                (WIDTH // 2 - count_text.get_width() // 2, 230),
            )
            screen.blit(
                start_text,
                (WIDTH // 2 - start_text.get_width() // 2, 300),
            )

        # 메시지
        if time.time() - game["message_time"] < 1.5:
            msg = font.render(game["message"], True, (20, 80, 150))
            screen.blit(
                msg,
                (WIDTH // 2 - msg.get_width() // 2, JUDGE_LINE_Y + 25),
            )

        draw_camera_preview(screen, camera_surface, small_font)

        # 게임오버 / 곡 완료 화면
        if game["game_over"]:
            overlay = pygame.Surface((WIDTH, HEIGHT))
            overlay.set_alpha(178)
            overlay.fill((0, 0, 0))
            screen.blit(overlay, (0, 0))

            if game["song_finished"]:
                over_text = big_font.render("SONG CLEAR", True, (255, 255, 255))
            else:
                over_text = big_font.render("GAME OVER", True, (255, 255, 255))

            score_text = font.render(f"최종 점수: {game['score']}", True, (255, 255, 255))
            restart_text = small_font.render(
                "R / Space / Enter / Click: 다시 시작   |   ESC: 종료",
                True,
                (255, 255, 255),
            )

            screen.blit(
                over_text,
                (WIDTH // 2 - over_text.get_width() // 2, HEIGHT // 2 - 105),
            )
            screen.blit(
                score_text,
                (WIDTH // 2 - score_text.get_width() // 2, HEIGHT // 2 - 25),
            )
            screen.blit(
                restart_text,
                (WIDTH // 2 - restart_text.get_width() // 2, HEIGHT // 2 + 30),
            )

        pygame.display.flip()

    detector.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()