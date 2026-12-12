"""The AI learns to drive from its own mistakes (a DQN).

    .venv\\Scripts\\python.exe src\\train.py            train, 5x faster than real time
    .venv\\Scripts\\python.exe src\\train.py --speed 1  train at normal speed
    .venv\\Scripts\\python.exe src\\train.py --watch    watch the best brain so far drive

Start the game with src\\launch_game.ps1 first. Stop with Ctrl+C: everything learned is
saved, and the next run continues from there.
"""

import argparse
import pickle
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
MEMORY_FILE = FOLDER / f"memory_{TRACK}.npz"         # its own driving, saved on Ctrl+C
SPLIT_FILE = FOLDER / f"training_{TRACK}_splits.csv" # how fast it was in each part of the track
LESSON_FILE = FOLDER / f"lessons_{TRACK}.pkl"        # your driving, from teach.py

BATCH_SIZE = 256           # memories studied per learning step
LEARNING_RATE = 3e-4       # how far each weight is nudged
FUTURE = 0.99              # how much points in the future count, per 0.1 s
LOOK_STEPS = 3             # real rewards used before trusting the network's guess
TARGET_SPEED = 0.005       # how fast the slow copy follows the main network
MEMORY_SIZE = 300_000
WARMUP_STEPS = 1_000       # collect this many memories before learning starts

RANDOM_START = 1.0         # at first every key press is random...
RANDOM_END = 0.03          # ...and later only 3 %...
RANDOM_LATER = [0.03, 0.01, 0.003]  # ...or less: then each attempt picks one of these
RANDOM_STEPS = 40_000      # steps to get from one to the other
TEST_EVERY = 10            # every 10th attempt is driven without random keys

PRACTICE_SHARE = 0.5       # this part of the attempts starts just before a hard spot
PRACTICE_BEFORE_M = (50, 400)  # how far before the spot
SECTION_M = 50             # remember moments for every 50 m of track
ON_ROAD_M = 12             # only remember moments this close to the recorded line

GOAL_SECONDS = 55.0        # the time to beat (the gold medal is 55.69, the author medal 52.86)
SPLIT_M = 500              # measure the speed in every 500 m of track

LESSON_BATCH = 32          # this many of the memories studied per step are your lessons
LESSON_MARGIN = 1.0        # your keys should score at least this much above the others...
LESSON_FADE = 300_000      # ...a rule that fades out over this many steps, so it can beat you
LESSON_PRACTICE = 0.4      # this part of the practice starts inside your newest lessons


def load_lessons():
    return pickle.loads(LESSON_FILE.read_bytes()) if LESSON_FILE.exists() else []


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

    def columns(self):
        return (self.saw, self.action, self.points, self.then_saw, self.future)

    def add(self, saw, action, points, then_saw, future):
        i = self.count % self.size  # when full, overwrite the oldest memory
        self.saw[i], self.action[i], self.points[i] = saw, action, points
        self.then_saw[i], self.future[i] = then_saw, future
        self.count += 1

    def sample(self, amount):
        return self.pick(np.random.randint(0, min(self.count, self.size), amount))

    def pick(self, i):
        return [torch.from_numpy(column[i]) for column in self.columns()]

    def save(self, file):
        used = min(self.count, self.size)
        oldest = self.count % self.size if self.count > self.size else 0
        np.savez(file, *[np.roll(column[:used], -oldest, axis=0) for column in self.columns()])

    def load(self, file):
        with np.load(file) as data:
            for column, name in zip(self.columns(), data.files):
                saved = data[name]
                column[:len(saved)] = saved
        self.count = len(saved)


class Practice:
    """Remembers moments the AI reached by itself, to practise the hard spots from there."""

    def __init__(self):
        self.moments = {}               # section of the track -> the newest moments there
        self.ends = deque(maxlen=200)   # where the latest attempts ended, in metres
        self.lesson_moments = []        # moments from your newest driving

    def notice(self, env, metres):
        """Save this moment, unless the car is already flying off the road."""
        if env.off_line > ON_ROAD_M:
            return
        section = int(metres // SECTION_M)
        self.moments.setdefault(section, deque(maxlen=10)).append(env.moment())

    def choose(self):
        """Pick a moment shortly before a spot where attempts end. None = the start line."""
        if not self.ends or np.random.random() > PRACTICE_SHARE:
            return None
        ends = sorted(self.ends)
        if self.lesson_moments and np.random.random() < LESSON_PRACTICE:
            return self.lesson_moments[np.random.randint(len(self.lesson_moments))]
        if np.random.random() < 0.5:    # half of the time: one of the furthest spots
            ends = ends[-max(len(ends) // 4, 1):]
        metres = ends[np.random.randint(len(ends))] - np.random.uniform(*PRACTICE_BEFORE_M)
        sections = [s for s in self.moments if 0 < s * SECTION_M <= metres]
        if not sections:
            return None
        moments = self.moments[max(sections)]
        return moments[np.random.randint(len(moments))]


class Agent:
    def __init__(self, inputs, actions):
        self.network = make_network(inputs, actions)
        self.target = make_network(inputs, actions)  # a slow copy, keeps learning stable
        self.target.load_state_dict(self.network.state_dict())
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        self.memory = Memory(MEMORY_SIZE, inputs)
        self.practice = Practice()
        self.lessons = None    # memories of your driving, if there are any
        self.lesson_ages = []  # for how many steps it has been learning from each lesson
        self.recent = deque()  # the last few steps, not yet in memory
        self.steps = 0
        self.attempts = 0
        self.best = (0.0, 0.0)  # (metres, -seconds) of the best test attempt

    def randomness(self):
        """How many of the key presses in the next attempt are random."""
        part = min(self.steps / RANDOM_STEPS, 1.0)
        if part == 1.0:  # many random keys find new tricks, few allow a clean fast lap
            return float(np.random.choice(RANDOM_LATER))
        return RANDOM_START + part * (RANDOM_END - RANDOM_START)

    @torch.no_grad()
    def best_action(self, saw):
        """Ask the network to score every key combination, and take the highest."""
        return int(self.network(torch.from_numpy(saw)).argmax())

    def use_lessons(self, lessons):
        """Turn your driving into memories that are never overwritten."""
        self.lesson_ages += [0] * (len(lessons) - len(self.lesson_ages))  # 0 = new lesson
        sizes = [len(lesson["steps"]) for lesson in lessons]
        self.lesson_of = np.repeat(np.arange(len(lessons)), sizes)  # memory -> its lesson
        steps = sum(sizes)
        self.lessons = Memory(steps, self.memory.saw.shape[1])
        for lesson, age in zip(lessons, self.lesson_ages):
            for i, (saw, action, points, then_saw, ended) in enumerate(lesson["steps"]):
                last = i == len(lesson["steps"]) - 1
                self.remember(saw, action, points, then_saw, ended, last, self.lessons)
            if age < LESSON_FADE:
                self.practice.lesson_moments += [moment for _, moment in lesson["moments"]]

    def lesson_trust(self):
        """For every memory of your driving: 1 = copy it, fading to 0 = just an example."""
        ages = np.array(self.lesson_ages, np.float32)[self.lesson_of]
        return np.maximum(0, 1 - ages / LESSON_FADE)

    def remember(self, saw, action, points, then_saw, ended, stopped, memory=None):
        """Store each step together with the points of the steps right after it."""
        memory = memory or self.memory
        self.recent.append((saw, action, points))
        while self.recent and (len(self.recent) == LOOK_STEPS or stopped):
            total = sum(step[2] * FUTURE**i for i, step in enumerate(self.recent))
            future = 0.0 if ended else FUTURE ** len(self.recent)
            first = self.recent.popleft()
            memory.add(first[0], first[1], total, then_saw, future)

    def learn(self):
        """One learning step: forward, loss, backpropagation, nudge the weights."""
        batch = self.memory.sample(BATCH_SIZE)
        if self.lessons:
            trust = self.lesson_trust()
            new = np.flatnonzero(trust) if trust.any() else np.arange(len(trust))
            chosen = np.random.choice(new, LESSON_BATCH)  # study the newest lessons first
            batch = [torch.cat(pair) for pair in zip(batch, self.lessons.pick(chosen))]
        saw, action, points, then_saw, future = batch

        # Prediction: how many points did we expect from the keys we pressed?
        scores = self.network(saw)
        prediction = scores.gather(1, action[:, None]).squeeze(1)

        # Target: the points we really got, plus what we expect from there on.
        with torch.no_grad():
            next_action = self.network(then_saw).argmax(1, keepdim=True)
            next_score = self.target(then_saw).gather(1, next_action).squeeze(1)
            target = points + future * next_score

        loss = nn.functional.smooth_l1_loss(prediction, target)

        # In your lessons, the keys you pressed should get the highest score.
        if self.lessons and trust.any():
            others = scores[-LESSON_BATCH:] + LESSON_MARGIN
            others.scatter_(1, action[-LESSON_BATCH:, None], prediction[-LESSON_BATCH:, None])
            missing = others.max(1).values - prediction[-LESSON_BATCH:]
            loss = loss + (torch.from_numpy(trust[chosen]) * missing).mean()
            self.lesson_ages = [age + 1 for age in self.lesson_ages]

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
            "lesson_ages": self.lesson_ages,
        }, file)

    def load(self, file):
        data = torch.load(file)
        self.network.load_state_dict(data["network"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.steps = data["steps"]
        self.attempts = data["attempts"]
        self.best = tuple(data["best"])
        # Older brains only stored one age, for the first 5 lessons together.
        self.lesson_ages = data.get("lesson_ages", [data["lesson_steps"]] * 5 if data.get("lesson_steps") else [])


def drive(env, agent, learning, moment=None, randomness=0.0):
    """One attempt, from the start line or a saved moment, until it ends."""
    saw, info = env.reset(options={"moment": moment})
    start_time, started_at = info["race_time"], info["distance_m"]
    reached = started_at
    agent.recent.clear()
    total, done = 0.0, False
    splits = [start_time]  # the race time at 0 m, 500 m, 1000 m...
    started = time.perf_counter()

    while not done:
        if np.random.random() < randomness:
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
        if info["distance_m"] >= len(splits) * SPLIT_M:
            splits.append(info["race_time"])

        # Entered a new section of the track? Then remember this moment.
        if not done and info["distance_m"] // SECTION_M > reached // SECTION_M:
            agent.practice.notice(env, info["distance_m"])
            reached = info["distance_m"]

    if not env.finished:
        agent.practice.ends.append(info["distance_m"])
    info["started_at"] = started_at
    info["splits"] = splits + [info["race_time"]]
    info["real_speed"] = (info["race_time"] - start_time) / (time.perf_counter() - started)
    return total, info


def part_speeds(info):
    """The average speed in km/h in each 500 m of a run from the start line."""
    times = info["splits"]
    ends = [i * SPLIT_M for i in range(len(times) - 1)] + [info["distance_m"]]
    return [3.6 * (ends[i + 1] - ends[i]) / max(times[i + 1] - times[i], 0.1)
            for i in range(len(times) - 1)]


def train(env, agent):
    if not LOG_FILE.exists():
        LOG_FILE.write_text("attempt,steps,test,metres,seconds,points,reason\n")

    while True:
        agent.attempts += 1
        is_test = agent.attempts % TEST_EVERY == 0
        randomness = 0.0 if is_test else agent.randomness()
        moment = None if is_test else agent.practice.choose()
        total, info = drive(env, agent, learning=not is_test, moment=moment,
                            randomness=randomness)
        metres, seconds = info["distance_m"], info["race_time"]
        reason = info["reason"] or "time up"

        kind = "TEST, no random keys" if is_test else f"{randomness:.1%} random"
        is_practice = info["started_at"] >= SECTION_M
        if is_practice:
            kind = f"practice from {info['started_at']:.0f} m"
        print(f"Attempt {agent.attempts}: {metres:.0f} m in {seconds:.1f} s ({reason}) "
              f"[{kind}] {info['real_speed']:.1f}x speed")
        with LOG_FILE.open("a") as log:  # test: 0 = normal, 1 = test, 2 = practice
            log.write(f"{agent.attempts},{agent.steps},{2 if is_practice else int(is_test)},{metres:.0f},"
                      f"{seconds:.1f},{total:.1f},{reason}\n")

        if reason == "FINISHED" and not is_practice:
            speeds = part_speeds(info)
            with SPLIT_FILE.open("a") as log:  # attempt, test, seconds, km/h in each 500 m
                log.write(f"{agent.attempts},{int(is_test)},{seconds:.2f},"
                          + ",".join(f"{speed:.0f}" for speed in speeds) + "\n")

        if is_test:
            # Further is better. At the same distance, faster is better.
            if (metres, -seconds) > agent.best:
                agent.best = (metres, -seconds)
                agent.save(BEST_FILE)
                print(f"   *** New best: {metres:.0f} m in {seconds:.2f} s ***")
                if reason == "FINISHED":
                    print(f"   {seconds - GOAL_SECONDS:+.2f} s from the {GOAL_SECONDS:.0f} s goal. "
                          "Speed in each 500 m: "
                          + ", ".join(f"{speed:.0f}" for speed in speeds) + " km/h")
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
        if MEMORY_FILE.exists():
            agent.memory.load(MEMORY_FILE)
            print(f"Loaded {agent.memory.count:,} memories.")
        lessons = load_lessons()
        if lessons:
            agent.use_lessons(lessons)
            new = sum(age < LESSON_FADE for age in agent.lesson_ages)
            print(f"Learning from your {len(lessons)} lessons ({new} of them new).")
        train(env, agent)
    except (KeyboardInterrupt, ConnectionError) as reason:
        if isinstance(reason, ConnectionError):
            print("The game closed. Start it again with launch_game.ps1, then train.py.")
        if not options.watch:
            agent.save(BRAIN_FILE)
            print("Saving its memories...")
            agent.memory.save(MEMORY_FILE)
            print("Saved.")
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
