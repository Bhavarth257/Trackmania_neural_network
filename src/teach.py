"""You show the AI how to drive a hard part.

    .venv\\Scripts\\python.exe src\\teach.py                  from 3000 m to 3800 m
    .venv\\Scripts\\python.exe src\\teach.py --start 2300     another part of the track
    .venv\\Scripts\\python.exe src\\teach.py --camera 2       another camera (1, 2 or 3)
    .venv\\Scripts\\python.exe src\\teach.py --speed 0.5      slow motion

Stop train.py first. The AI drives to the start of the hard part, then the game freezes
until you press the up arrow. Drive with the arrow keys. Backspace = try again,
Ctrl+C = stop. Only runs that reach the end of the part are saved. Afterwards, start
train.py again: it learns from your lessons.
"""

import argparse
import ctypes
import msvcrt
import pickle
import struct
import time

from env import SET_TIMEOUT, TrackmaniaEnv
from train import BEST_FILE, BRAIN_FILE, LESSON_FILE, SECTION_M, Agent, load_lessons

LEFT, UP, RIGHT, DOWN, BACKSPACE = 0x25, 0x26, 0x27, 0x28, 0x08  # Windows key codes


def pressed(key):
    return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)


def your_action():
    """Turn the keys you hold into one of the AI's 7 actions (see ACTIONS in env.py)."""
    steer = pressed(RIGHT) * 2 + pressed(LEFT)  # 0 none, 1 left, 2 right, 3 both
    steer = 0 if steer == 3 else steer
    if pressed(UP):
        return 0 + steer
    if pressed(DOWN):
        return 4 + steer
    return 3


def drive_to(env, metres):
    """Let the AI drive to the hard part. Returns that moment."""
    agent = Agent(env.observation_space.shape[0], int(env.action_space.n))
    for attempt in range(30):
        # The best brain first. If it does not get there, the newest one, a bit randomly.
        agent.load(BEST_FILE if attempt % 2 == 0 else BRAIN_FILE)
        saw, _ = env.reset()
        done = False
        while not done:
            lucky = attempt >= 2 and env.np_random.random() < 0.02
            action = env.random_action() if lucky else agent.best_action(saw)
            saw, _, ended, out_of_time, info = env.step(action)
            done = ended or out_of_time
            if not done and info["distance_m"] >= metres:
                return env.moment()
        print(f"The AI only got to {info['distance_m']:.0f} m, trying again...")
    raise SystemExit(f"The AI could not reach {metres:.0f} m. Try a smaller --start.")


def your_turn(env, start, until, camera):
    """You drive once. Returns the lesson, or None if you did not reach the end."""
    saw, info = env.reset(options={"moment": start})
    env._console(f"cam {camera}")
    print("\nFrozen. Press and hold UP to drive.")
    while pressed(UP):
        time.sleep(0.01)
    while not pressed(UP):
        time.sleep(0.01)

    steps, moments, reached = [], [], info["distance_m"]
    while True:
        action = your_action()
        then_saw, points, ended, out_of_time, info = env.step(action)
        success = env.finished or info["distance_m"] >= until
        steps.append((saw, action, points, then_saw, ended))
        saw = then_saw

        if info["distance_m"] // SECTION_M > reached // SECTION_M and not ended:
            reached = info["distance_m"]
            moments.append((reached, env.moment()))
        if success:
            return {"steps": steps, "moments": moments}
        if ended or out_of_time or pressed(BACKSPACE):
            print(f"Got to {info['distance_m']:.0f} m ({info['reason'] or 'try again'}). Not saved.")
            return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=float, default=3000, help="where you take over, in metres")
    parser.add_argument("--until", type=float, help="where your part ends (default: 800 m later)")
    parser.add_argument("--speed", type=float, default=1.0, help="game speed while you drive")
    parser.add_argument("--camera", type=int, choices=(1, 2, 3), default=1)
    options = parser.parse_args()
    until = options.until or options.start + 800

    env = TrackmaniaEnv(game_speed=5.0)
    lessons = load_lessons()
    try:
        env.sock.sendall(struct.pack("iI", SET_TIMEOUT, 3_600_000))  # wait for you, up to 1 h
        print(f"The AI drives to {options.start:.0f} m...")
        start = drive_to(env, options.start)
        env.game_speed = options.speed
        print(f"Your turn: drive from {options.start:.0f} m to {until:.0f} m.")
        while True:
            lesson = your_turn(env, start, until, options.camera)
            if lesson:
                lessons.append(lesson)
                LESSON_FILE.write_bytes(pickle.dumps(lessons))
                seconds = len(lesson["steps"]) / 10
                print(f"SAVED! Lesson {len(lessons)}: {seconds:.1f} s of driving.")
    except KeyboardInterrupt:
        print(f"\nStopped. You have {len(lessons)} lessons.")
    finally:
        env.close()
        while msvcrt.kbhit():  # throw away the arrow keys typed into the terminal
            msvcrt.getch()


if __name__ == "__main__":
    main()
