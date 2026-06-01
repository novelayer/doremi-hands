# BitTrain

Team: zero:2

BitTrain is a camera-based finger recognition rhythm game built with Python, Pygame, OpenCV, MediaPipe, and NumPy.

## Project Description

BitTrain is an interactive rhythm game where players match falling train-note tiles on a judgement line.

The game supports three input styles:

- Finger gesture input using a webcam
- Keyboard input
- Mouse input for menu selection

A webcam improves the original hand-recognition experience, but it is not required to play. If a camera is unavailable, BitTrain shows a camera-off message and can still be played with keyboard and mouse.

## Final Gameplay Flow

```text
Lobby
→ Theme Select
→ Music Select
→ Difficulty Select
→ Countdown
→ Gameplay
→ Result
```

## Main Features

- Camera-based finger recognition with MediaPipe
- Keyboard fallback input for full gameplay
- Mouse click support for menu selection
- Hand cursor dwell selection
- Thumb gesture back control in submenus
- 5-lane rhythm game screen
- Train rail style lane design
- Falling tap notes and long notes
- Train-themed tile graphics by theme
- PERFECT / GOOD / MISS / HOLD judgement
- Score, combo, max combo, miss count
- Result screen with accuracy and rank calculation
- Local best score saving
- Lobby screen
- Theme selection: POP, K-POP, J-POP
- Music selection screen with track cards
- Difficulty selection: Easy, Normal, Hard
- Music volume setting: OFF / LOW / MID / HIGH
- Pause and resume
- Countdown before gameplay
- Camera error handling
- Audio error handling
- Korean, English, and Japanese UI text

## Themes and Music

BitTrain includes three visual/music themes.

```text
POP   → USA METRO
K-POP → KOREA NEO RAIL
J-POP → JAPAN CITY LINE
```

Each theme supports two music tracks.

```text
assets/
└── music/
    ├── pop_stage_1.ogg
    ├── pop_stage_2.ogg
    ├── kpop_stage_1.ogg
    ├── kpop_stage_2.ogg
    ├── jpop_stage_1.ogg
    └── jpop_stage_2.ogg
```

If a music file is missing, the game displays `FILE MISSING` instead of crashing.

## Finger Controls

- DO: Thumb fold
- RE: Index finger fold
- MI: Middle finger fold
- FA: Ring finger fold
- SOL: Pinky finger fold
- LA: Index + Middle fold together
- SI: Ring + Pinky fold together

## Keyboard Controls

### Note Input

- 1 or Z: DO
- 2 or X: RE
- 3 or C: MI
- 4 or V: FA
- 5 or B: SOL
- 6 or N: LA
- 7 or M: SI

### Combination Input

- RE + MI held together can also work as LA
- FA + SOL held together can also work as SI

### Long Notes

For long notes, press the correct key at the judgement line and keep holding it until the long note ends.

Example:

```text
DO long note
→ press and hold 1 or Z
→ release after the long note ends
```

## Menu Controls

- Arrow keys / W, S: Move menu selection
- Enter / Space: Select
- Number keys 1~9: Select menu item directly
- Mouse click: Select button
- Hand cursor dwell: Select button
- Thumb gesture: Back in submenus
- ESC / Backspace: Back
- Q: Return to lobby, or quit from lobby

## Gameplay Controls

- Finger gestures: Judge notes
- 1~7 or Z~M keys: Judge notes
- Hold keys for long notes
- P / ESC: Pause
- R: Restart

## Installation

Python 3.10~3.12 is recommended for the best compatibility with MediaPipe.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, use:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## How to Run

Windows:

```bash
python main.py
```

macOS:

```bash
python3 main.py
```

## Required Project Structure

```text
BitTrain/
├── main.py
├── game.py
├── camera_input.py
├── settings.py
├── storage.py
├── ui.py
├── requirements.txt
├── README.md
├── save_data.json
└── assets/
    ├── images/
    │   └── bittrain_bg.png
    └── music/
        ├── pop_stage_1.ogg
        ├── pop_stage_2.ogg
        ├── kpop_stage_1.ogg
        ├── kpop_stage_2.ogg
        ├── jpop_stage_1.ogg
        └── jpop_stage_2.ogg
```

`save_data.json` is created or updated automatically and stores local best scores.

## File Roles

### main.py

Starts the game by creating and running the `BitTrainGame` object.

### game.py

Controls the main game flow, including the lobby, theme selection, music selection, difficulty selection, countdown, gameplay, pause screen, result screen, music playback, score system, tile spawning, and judgement logic.

### camera_input.py

Handles webcam input, MediaPipe hand tracking, finger gesture detection, hand cursor movement, input stabilization, and thumb-based back gesture control.

### settings.py

Stores game constants such as screen size, FPS, themes, difficulty values, music data, note definitions, UI text, and save path settings.

### storage.py

Manages local best score saving and loading.

### ui.py

Contains reusable UI functions and classes such as buttons, panels, text shadows, gradients, color utilities, and layout helpers.

## Required Libraries

- Python
- Pygame
- OpenCV
- MediaPipe
- NumPy

## Compatibility Notes

- The game can run without a camera.
- If no camera is available, keyboard and mouse controls still work.
- On macOS, camera permission may need to be enabled in System Settings.
- On Windows, an external webcam may be required for finger recognition.
- If audio initialization fails, the game should continue without music.
- Music files should be placed in `assets/music/`.
- Use OGG audio files for stable Pygame playback.

## Team

zero:2
