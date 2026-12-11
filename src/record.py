"""Learns the track from your driving: records your run and saves it when you finish.

Start the game with src\\launch_game.ps1, then run:
    .venv\\Scripts\\python.exe src\\record.py
and drive the track to the finish. Crashing, restarting and respawning are fine.
Only your fastest finish is kept. Stop with Ctrl+C.
"""

import socket
from pathlib import Path

import numpy as np

from speed import (
    CHECKPOINT_CHANGED,
    HOST,
    LAP_CHANGED,
    ON_CONNECT,
    PORT,
    RUN_STEP,
    SHUTDOWN,
    get_state,
    read_int,
    send_int,
)

TRACK = "D04"  # change this when recording another track
TRACK_FILE = Path(__file__).parent / f"track_{TRACK}.npz"
SAMPLE_EVERY_MS = 50
LINE_SPACING_M = 2.0   # distance between two points of the saved line
TELEPORT_M = 20.0      # no car moves this far in 50 ms, so it must be a respawn


def make_line(positions):
    """Turn the recorded positions into points that are LINE_SPACING_M apart."""
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(steps)])  # metres driven at each sample
    wanted = np.arange(0.0, distance[-1], LINE_SPACING_M)
    return np.stack([np.interp(wanted, distance, positions[:, i]) for i in range(3)], axis=1)


def save_run(samples, finish_ms):
    """Save the run if it is the fastest so far."""
    if TRACK_FILE.exists():
        best_ms = int(np.load(TRACK_FILE)["finish_ms"])
        if finish_ms >= best_ms:
            print(f"Finished in {finish_ms / 1000:.2f} s. Keeping your best: {best_ms / 1000:.2f} s")
            return

    positions = np.array([s["position"] for s in samples])
    line = make_line(positions)
    np.savez(
        TRACK_FILE,
        line=line,
        finish_ms=finish_ms,
        position=positions,
        velocity=np.array([s["velocity"] for s in samples]),
        rotation=np.array([s["rotation"] for s in samples]),
    )
    length = len(line) * LINE_SPACING_M
    print(f"SAVED! Finish: {finish_ms / 1000:.2f} s, track length: about {length:.0f} m")


def main():
    sock = socket.socket()
    sock.connect((HOST, PORT))
    sock.settimeout(0.5)  # wake up regularly so Ctrl+C works
    print("Connected. Restart the race, then drive to the finish. (Ctrl+C to stop)")

    samples = []           # what the car did in this run
    last_checkpoint = 0    # how many samples we had at the last checkpoint
    recording = False      # only record runs that we see from the very start
    race_time = 0

    try:
        while True:
            message = read_int(sock)

            if message == RUN_STEP:
                race_time = read_int(sock)

                if race_time <= 0:  # countdown: a new run begins
                    samples = []
                    last_checkpoint = 0
                    recording = True

                if recording and race_time >= 0 and race_time % SAMPLE_EVERY_MS == 0:
                    state = get_state(sock)
                    position = np.array(state.position)

                    if samples and np.linalg.norm(position - samples[-1]["position"]) > TELEPORT_M:
                        # Respawned: forget the failed part since the last checkpoint.
                        samples = samples[:last_checkpoint]
                        print("Respawn, continuing from the last checkpoint")

                    samples.append({
                        "position": position,
                        "velocity": np.array(state.velocity),
                        "rotation": np.array(state.rotation_matrix, dtype=float),
                    })

            elif message == CHECKPOINT_CHANGED:
                current = read_int(sock)
                target = read_int(sock)
                if recording and current > 0:
                    last_checkpoint = len(samples)
                    print(f"Checkpoint {current}/{target} at {race_time / 1000:.2f} s")
                    if current == target:
                        save_run(samples, race_time)
                        recording = False

            elif message == LAP_CHANGED:
                read_int(sock)  # current
                read_int(sock)  # target

            elif message != ON_CONNECT:
                raise ValueError(f"Unknown message from the plugin: {message}")

            # The game is paused until we answer with the same number.
            send_int(sock, message)

    except KeyboardInterrupt:
        print("Stopped.")
        send_int(sock, SHUTDOWN)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
