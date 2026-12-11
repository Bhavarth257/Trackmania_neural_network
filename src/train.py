"""The AI learns to drive from its own mistakes (a DQN).

    .venv\\Scripts\\python.exe src\\train.py            train, 5x faster than real time
    .venv\\Scripts\\python.exe src\\train.py --speed 1  train at normal speed
    .venv\\Scripts\\python.exe src\\train.py --watch    watch the best brain so far drive

Start the game with src\\launch_game.ps1 first. Stop with Ctrl+C: everything learned is
saved, and the next run continues from there.
"""

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import TrackmaniaEnv
from record import LINE_SPACING_M, TRACK

FOLDER = Path(__file__).parent.parent  # the project folder, next to src
BRAIN_FILE = FOLDER / f"brain_{TRACK}.pt"            # newest brain, to continue training
BEST_FILE = FOLDER / f"brain_{TRACK}_best.pt"        # best brain, to watch
LOG_FILE = FOLDER / f"training_{TRACK}.csv"

BATCH_SIZE = 256           # memories studied per learning step
LEARNING_RATE = 3e-4       # how far each weight is nudged
FUTURE = 0.99              # how much points in the future count, per 0.1 s
LOOK_STEPS = 3             # real rewards used before trusting the network's guess
TARGET_SPEED = 0.005       # how fast the slow copy follows the main network
MEMORY_SIZE = 300_000
WARMUP_STEPS = 1_000       # collect this many memories before learning starts

RANDOM_START = 1.0         # at first every key press is random...
RANDOM_END = 0.03          # ...and later only 3 %
RANDOM_STEPS = 40_000      # steps to get from one to the other
TEST_EVERY = 10            # every 10th attempt is driven without random keys


def make_network(inputs, actions):
    """43 numbers in, one score per key combination out."""
    return nn.Sequential(
        nn.Linear(inputs, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, actions),
    )


class Memory:
    """Remembers what happened: saw this, pressed that, got these points, then saw this."""

    def __init__(self, size, inputs):
        self.saw = np.zeros((size, inputs), np.float32)
        self.action = np.zeros(size, np.int64)
        self.points = np.zeros(size, np.float32)
        self.then_saw = np.zeros((size, inputs), np.float32)
        self.future = np.zeros(size, np.float32)  # 0 if the attempt ended there
        self.size = size
        self.count = 0

    def add(self, saw, action, points, then_saw, future):
        i = self.count % self.size  # when full, overwrite the oldest memory
        self.saw[i], self.action[i], self.points[i] = saw, action, points
        self.then_saw[i], self.future[i] = then_saw, future
        self.count += 1

    def sample(self, amount):
        i = np.random.randint(0, min(self.count, self.size), amount)
        columns = (self.saw, self.action, self.points, self.then_saw, self.future)
        return [torch.from_numpy(column[i]) for column in columns]


class Agent:
    def __init__(self, inputs, actions):
        self.network = make_network(inputs, actions)
        self.target = make_network(inputs, actions)  # a slow copy, keeps learning stable
        self.target.load_state_dict(self.network.state_dict())
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        self.memory = Memory(MEMORY_SIZE, inputs)
        self.recent = deque()  # the last few steps, not yet in memory
        self.steps = 0
        self.attempts = 0
        self.best = (0.0, 0.0)  # (metres, -seconds) of the best test attempt

    def randomness(self):
        part = min(self.steps / RANDOM_STEPS, 1.0)
        return RANDOM_START + part * (RANDOM_END - RANDOM_START)

    @torch.no_grad()
    def best_action(self, saw):
        """Ask the network to score every key combination, and take the highest."""
        return int(self.network(torch.from_numpy(saw)).argmax())

    def remember(self, saw, action, points, then_saw, ended, stopped):
        """Store each step together with the points of the steps right after it."""
        self.recent.append((saw, action, points))
        while self.recent and (len(self.recent) == LOOK_STEPS or stopped):
            total = sum(step[2] * FUTURE**i for i, step in enumerate(self.recent))
            future = 0.0 if ended else FUTURE ** len(self.recent)
            first = self.recent.popleft()
            self.memory.add(first[0], first[1], total, then_saw, future)

    def learn(self):
        """One learning step: forward, loss, backpropagation, nudge the weights."""
        saw, action, points, then_saw, future = self.memory.sample(BATCH_SIZE)

        # Prediction: how many points did we expect from the keys we pressed?
        prediction = self.network(saw).gather(1, action[:, None]).squeeze(1)

        # Target: the points we really got, plus what we expect from there on.
        with torch.no_grad():
            next_action = self.network(then_saw).argmax(1, keepdim=True)
            next_score = self.target(then_saw).gather(1, next_action).squeeze(1)
            target = points + future * next_score

        loss = nn.functional.smooth_l1_loss(prediction, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()

        # The slow copy follows the main network a tiny bit.
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.network.parameters()):
                slow.lerp_(fast, TARGET_SPEED)

    def save(self, file):
        torch.save({
            "network": self.network.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "attempts": self.attempts,
            "best": self.best,
        }, file)

    def load(self, file):
        data = torch.load(file)
        self.network.load_state_dict(data["network"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.steps = data["steps"]
        self.attempts = data["attempts"]
        self.best = tuple(data["best"])


def drive(env, agent, learning):
    """One attempt, from the start line until it ends."""
    saw, _ = env.reset()
    agent.recent.clear()
    total, done = 0.0, False
    started = time.perf_counter()

    while not done:
        if learning and np.random.random() < agent.randomness():
            action = env.random_action()
        else:
            action = agent.best_action(saw)

        then_saw, points, ended, out_of_time, info = env.step(action)
        done = ended or out_of_time
        total += points

        if learning:
            agent.remember(saw, action, points, then_saw, ended, done)
            agent.steps += 1
            if agent.memory.count >= WARMUP_STEPS:
                agent.learn()
        saw = then_saw

    info["real_speed"] = info["race_time"] / (time.perf_counter() - started)
    return total, info


def train(env, agent):
    if not LOG_FILE.exists():
        LOG_FILE.write_text("attempt,steps,test,metres,seconds,points,reason\n")

    while True:
        agent.attempts += 1
        is_test = agent.attempts % TEST_EVERY == 0
        randomness = agent.randomness()
        total, info = drive(env, agent, learning=not is_test)
        metres, seconds = info["distance_m"], info["race_time"]
        reason = info["reason"] or "time up"

        kind = "TEST, no random keys" if is_test else f"{randomness:.0%} random"
        print(f"Attempt {agent.attempts}: {metres:.0f} m in {seconds:.1f} s ({reason}) "
              f"[{kind}] {info['real_speed']:.1f}x speed")
        with LOG_FILE.open("a") as log:
            log.write(f"{agent.attempts},{agent.steps},{int(is_test)},{metres:.0f},"
                      f"{seconds:.1f},{total:.1f},{reason}\n")

        if is_test:
            # Further is better. At the same distance, faster is better.
            if (metres, -seconds) > agent.best:
                agent.best = (metres, -seconds)
                agent.save(BEST_FILE)
                print(f"   *** New best: {metres:.0f} m in {seconds:.1f} s ***")
            agent.save(BRAIN_FILE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=5.0, help="game speed while training")
    parser.add_argument("--watch", action="store_true", help="watch the best brain, no learning")
    options = parser.parse_args()
    if options.watch and not BEST_FILE.exists():
        raise SystemExit("Nothing to watch yet: train first, until the first 'New best'.")

    torch.set_num_threads(4)  # plenty for a small network, the game needs the rest
    env = TrackmaniaEnv(game_speed=1.0 if options.watch else options.speed)
    agent = Agent(env.observation_space.shape[0], int(env.action_space.n))

    try:
        if options.watch:
            agent.load(BEST_FILE)
            while True:
                _, info = drive(env, agent, learning=False)
                print(f"{info['distance_m']:.0f} of {len(env.line) * LINE_SPACING_M:.0f} m "
                      f"in {info['race_time']:.1f} s ({info['reason'] or 'time up'})")
        if BRAIN_FILE.exists():
            agent.load(BRAIN_FILE)
            print(f"Continuing after attempt {agent.attempts}. Best so far: {agent.best[0]:.0f} m")
        train(env, agent)
    except KeyboardInterrupt:
        if not options.watch:
            agent.save(BRAIN_FILE)
            print("Saved.")
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
