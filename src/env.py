"""The practice loop: turns the game into an "environment" an AI can learn in.

    observation = env.reset()                        start a new attempt
    observation, reward, ... = env.step(action)      hold some keys for 0.1 s

Run this file directly to watch an AI that only presses random keys:
    .venv\\Scripts\\python.exe src\\env.py
"""

import socket
import struct

import gymnasium as gym
import numpy as np

from control import RESTART, send_keys
from record import LINE_SPACING_M, TRACK_FILE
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

# Messages we send to the plugin
SET_GAME_SPEED = 6
JUMP_TO_MOMENT = 7
KEEP_RACE_RUNNING = 12  # do not open the "finished" menu
CONSOLE_COMMAND = 14    # same as typing in the TMInterface console
SET_TIMEOUT = 15
SET_STEP_PERIOD = 19

# What the AI can do: it picks one of these, 10 times per second.
ACTIONS = [
    {"gas": True},
    {"gas": True, "left": True},
    {"gas": True, "right": True},
    {},
    {"brake": True},
    {"brake": True, "left": True},
    {"brake": True, "right": True},
]

# How often a random key press picks each action. Mostly gas: at a standstill the
# brake is the reverse gear, so fair dice would leave the car stuck at the start.
RANDOM_CHANCES = [0.40, 0.22, 0.22, 0.04, 0.04, 0.04, 0.04]

STEP_MS = 100                                          # time between two decisions
LOOK_AHEAD_M = [5, 10, 20, 35, 50, 75, 100, 150, 200]  # road points the AI sees

# When an attempt ends
STUCK_MS = 3000         # no progress for this long
OFF_TRACK_M = 30        # this far away from the recorded line
MAX_RACE_MS = 180_000

# Points
METRES_PER_POINT = 10   # 1 point for every 10 m along the track
FINISH_BONUS = 10


class TrackmaniaEnv(gym.Env):
    def __init__(self, game_speed=1.0):
        self.game_speed = game_speed
        self.line = np.load(TRACK_FILE)["line"]
        # 3 velocity + 3 spin + 3 tilt + the road ahead + the previous action
        size = 9 + 3 * len(LOOK_AHEAD_M) + len(ACTIONS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

        self.sock = socket.socket()
        self.sock.connect((HOST, PORT))
        self.sock.settimeout(0.5)
        self.finished = False
        self.paused = False  # True while the game waits for our answer
        self.start_line = None  # the moment the race starts, to jump back to
        self.failed_jumps = 0

        # Wait for the first message, so the plugin is ready to take settings.
        print("Connected. Start the race if you are still in the menu.")
        self.race_time = self._next_step()
        self.sock.sendall(struct.pack("iI", SET_TIMEOUT, 10_000))
        self.sock.sendall(struct.pack("ii", SET_STEP_PERIOD, STEP_MS))
        self._set_game_speed(game_speed)
        self._console("set unfocused_fps_limit false")  # stay fast in the background

    # ---------- talking to the game ----------

    def _console(self, command):
        text = command.encode()
        self.sock.sendall(struct.pack("ii", CONSOLE_COMMAND, len(text)) + text)

    def _set_game_speed(self, speed):
        self.sock.sendall(struct.pack("if", SET_GAME_SPEED, speed))
        self._console(f"set countdown_speed {speed}")  # the 3, 2, 1 has its own speed

    def _next_step(self):
        """Let the game run until its next step. Afterwards it is paused again."""
        if self.paused:
            send_int(self.sock, RUN_STEP)
            self.paused = False

        while True:
            message = read_int(self.sock)
            if message == RUN_STEP:
                self.paused = True
                return read_int(self.sock)

            if message in (CHECKPOINT_CHANGED, LAP_CHANGED):
                current = read_int(self.sock)
                target = read_int(self.sock)
                if message == CHECKPOINT_CHANGED and current == target:
                    self.finished = True
                    send_int(self.sock, KEEP_RACE_RUNNING)
            elif message != ON_CONNECT:
                raise ValueError(f"Unknown message from the plugin: {message}")
            send_int(self.sock, message)

    # ---------- what the AI sees ----------

    def _look(self):
        """Read the car, update how far it got, and build the observation."""
        state = get_state(self.sock)
        self.state_data = bytes(state.data)
        car = state.dyna.current_state
        position = np.array(car.position, dtype=float)
        rotation = car.rotation.to_numpy().astype(float)

        # The closest point of the recorded line, searching only near the last one.
        first = max(self.index - 10, 0)
        nearby = self.line[first:self.index + 30]
        distances = np.linalg.norm(nearby - position, axis=1)
        self.index = first + int(distances.argmin())
        self.off_line = float(distances.min())

        # Everything as seen from the driver's seat: x = sideways, y = up, z = forward.
        # (a @ rotation) turns a world direction into a car direction.
        velocity = np.array(car.linear_speed, dtype=float) @ rotation
        spin = np.array(car.angular_speed, dtype=float) @ rotation
        tilt = np.array([0.0, 1.0, 0.0]) @ rotation
        ahead = self.index + (np.array(LOOK_AHEAD_M) / LINE_SPACING_M).astype(int)
        road = (self.line[np.minimum(ahead, len(self.line) - 1)] - position) @ rotation

        previous = np.zeros(len(ACTIONS))
        previous[self.action] = 1

        # Networks learn best when all inputs have a similar, small size.
        return np.concatenate(
            [velocity / 50, spin / 3, tilt, road.flatten() / 100, previous]
        ).astype(np.float32)

    # ---------- the two functions every environment has ----------

    def reset(self, seed=None, options=None):
        """Start a new attempt: at the start line, or at options["moment"] to practise there."""
        super().reset(seed=seed)
        moment = (options or {}).get("moment") or self.start_line

        # Jumping skips the countdown. After a finish, a real restart is safer.
        if moment and not self.finished and self.failed_jumps < 5:
            observation = self._start_from(moment, jump=True)
            if self.race_time == moment["race_time"] + STEP_MS and self.off_line < OFF_TRACK_M:
                self.failed_jumps = 0
                return observation, self._info("")
            self.failed_jumps += 1
            print("Could not jump to the saved moment, restarting the race instead.")

        self._restart_race()
        self.index, self.action, self.race_time = 0, 0, 0
        self._look()
        self.start_line = self.moment()
        return self._start_from(self.start_line, jump=False), self._info("")

    def moment(self):
        """Everything needed to come back to exactly this moment later."""
        return {
            "state": self.state_data,
            "race_time": self.race_time,
            "index": self.index,
            "action": self.action,
        }

    def _start_from(self, moment, jump):
        """Begin an attempt at this moment, holding its keys for the first 0.1 s."""
        if jump:
            data = moment["state"]
            self.sock.sendall(struct.pack("ii", JUMP_TO_MOMENT, len(data)) + data)
        self._set_game_speed(self.game_speed)  # a restart or jump may have reset it
        self.finished = False
        self.index = moment["index"]           # which point of the line we have reached
        self.action = moment["action"]
        send_keys(self.sock, **ACTIONS[self.action])
        self.race_time = self._next_step()
        observation = self._look()
        self.best_index = self.index
        self.best_time = self.race_time        # when we reached best_index
        return observation

    def _restart_race(self):
        """Restart the race and wait for the start signal."""
        send_keys(self.sock)
        send_int(self.sock, RESTART)
        while self._next_step() >= 0:  # the old attempt is still ending
            pass
        while self._next_step() < 0:   # 3, 2, 1...
            pass

    def step(self, action):
        """Hold the chosen keys for 0.1 s and report what happened."""
        self.action = int(action)
        old_index = self.index
        send_keys(self.sock, **ACTIONS[self.action])
        self.race_time = self._next_step()
        observation = self._look()

        # Points for moving forward along the track, minus points for going back.
        reward = (self.index - old_index) * LINE_SPACING_M / METRES_PER_POINT
        if self.index > self.best_index:
            self.best_index = self.index
            self.best_time = self.race_time

        reason = ""
        if self.finished:
            reason = "FINISHED"
            reward += FINISH_BONUS
        elif self.off_line > OFF_TRACK_M:
            reason = "off track"
        elif self.race_time - self.best_time > STUCK_MS:
            reason = "stuck"
        out_of_time = not reason and self.race_time >= MAX_RACE_MS

        return observation, reward, bool(reason), out_of_time, self._info(reason)

    def _info(self, reason):
        return {
            "distance_m": self.best_index * LINE_SPACING_M,
            "race_time": self.race_time / 1000,
            "reason": reason,
        }

    def random_action(self):
        """Press something random, but mostly forwards."""
        return int(self.np_random.choice(len(ACTIONS), p=RANDOM_CHANCES))

    def close(self):
        """Give the car back to the human."""
        try:
            self._set_game_speed(1.0)
            send_keys(self.sock)
            send_int(self.sock, SHUTDOWN)
        except OSError:
            pass  # the game is already gone
        self.sock.close()


def main():
    env = TrackmaniaEnv()
    length = len(env.line) * LINE_SPACING_M
    attempt = 0
    try:
        while True:
            attempt += 1
            env.reset()
            points, done = 0.0, False
            while not done:
                _, reward, ended, out_of_time, info = env.step(env.random_action())
                points += reward
                done = ended or out_of_time
            print(
                f"Attempt {attempt}: {info['distance_m']:.0f} of {length:.0f} m "
                f"in {info['race_time']:.1f} s, {points:.1f} points ({info['reason'] or 'time up'})"
            )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
