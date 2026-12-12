# Trackmania neural network

A **reinforcement learning** project: a neural network that taught itself to drive
**D04-Race** in TrackMania Nations Forever, mostly by crashing. It now finishes the track
in **52.91 s**, faster than the gold medal and less than half the time of my own run.

The agent is a DQN (Deep Q-Network), helped by a few human demonstrations at the two
hardest parts of the track. It runs on a laptop CPU: the network is small (about 79,000
weights), and it learns by playing the real game at 5x speed.

## Results

| Time on D04-Race | Seconds | Beaten by the AI |
|---|---|---|
| My own run (used to record the track) | 128.24 | yes |
| Bronze medal | 78.87 | yes |
| Silver medal | 64.28 | yes |
| Gold medal | 55.69 | yes |
| **The AI's best** | **52.91** | |

The 52.91 s lap is a test lap: the AI drives with no random key presses. The game's
physics are deterministic, so the saved brain drives exactly the same lap every time.
During training, which runs the game at 5x speed, the same brain finished in 53.02 s.
At normal speed the game's own clock shows 52.91 s, probably because the key presses
line up slightly differently with the physics at a different game speed.

| Attempt | Steps | What happened |
|---|---|---|
| 1 | 155 | Random keys, 296 m before leaving the road |
| 2,940 | 663,000 | Gets 3,372 of 4,646 m, then gets stuck on a climb |
| 4,198 | 935,000 | First finish from the start line: 80.3 s |
| 4,820 | 1,102,000 | 71.36 s |
| 5,390 | 1,259,000 | 62.9 s, an hour after the second set of lessons |
| 8,020 | 2,042,000 | 54.59 s, after one night of training |
| 9,250 | 2,458,000 | 53.02 s in training, 52.91 s at normal speed: the final best |

In total that's 2.46 million steps of 0.1 s, about 68 hours of driving in game time.

## How it works

```mermaid
flowchart LR
    subgraph Game["TrackMania Nations Forever"]
        TMI["TMInterface<br/>+ Python_Link plugin"]
    end
    subgraph Python
        ENV["env.py<br/>the game as a<br/>Gymnasium environment"]
        AGENT["train.py<br/>DQN agent"]
        MEM[("replay memory<br/>300,000 steps")]
    end
    TMI -- "car state every 0.1 s" --> ENV
    ENV -- "keys to hold" --> TMI
    ENV -- "43 numbers + points" --> AGENT
    AGENT -- "one of 7 actions" --> ENV
    AGENT <--> MEM
```

The game runs with [TMInterface](https://donadigo.com/tminterface/), which lets plugins
read and control the simulation. A small AngelScript plugin (`Python_Link.as`, from the
[Linesight](https://github.com/pb4git/linesight) project) opens a socket on
`127.0.0.1:8478`. Every 0.1 s of race time the game pauses, sends the car's state to
Python and waits for an answer. Python sets the keys, the game continues for another
0.1 s, and so on. Because the game waits for Python, it can run at 5x speed without the
AI missing anything.

### What the AI sees: 43 numbers

All directions are measured from the driver's seat, so "the road turns left" looks the
same anywhere on the track.

| Inputs | Count |
|---|---|
| Velocity (sideways, up, forward) | 3 |
| Spin (angular velocity) | 3 |
| Which way is up (tilt) | 3 |
| Road ahead: 9 points of a recorded line, 5 to 200 m ahead | 27 |
| Previous action | 7 |

The "road" is a line recorded from my own drive (`record.py`), one point every 2 m.
The AI doesn't have to follow it. The line only tells it where the track goes and how far
along the track it is.

### What it can do: 7 actions, 10 times per second

Gas, gas + left, gas + right, nothing, brake, brake + left, brake + right. TMNF on a
keyboard is digital, so these cover every useful key combination.

### Points (reward)

- 1 point for every 10 m along the track, and minus points for going backwards
- 10 points for finishing
- The attempt ends after 3 s without progress, more than 30 m from the line, or at the finish

There is no penalty for time. Points in the future count less (0.99 per 0.1 s), so 50 m now
is worth more than 50 m in 5 seconds. That alone makes faster driving score higher.

### The network and how it learns

```
43 inputs -> 256 (ReLU) -> 256 (ReLU) -> 7 outputs
```

![The trained network: 43 inputs, two hidden layers of 256 neurons, 7 outputs, with its strongest weights drawn as lines](docs/network.svg)

This is the network that drives the 52.91 s lap, drawn from its real weights (only the
strongest 1,150 of 78,336 are shown). Most of the strongest input weights (288 of the top
450) come from how much the road ahead rises or falls. That isn't proof those inputs matter
most: heights change by only a few metres, so they are small numbers, and the network needs
large weights just to use them.

Each neuron's shade shows how often it is active (above zero) while the AI drives, measured
on 30,000 of its saved moments. A typical neuron is active about 40 % of the time. 10 neurons
in the second layer are never active, so they don't affect the driving at all.

Each output is the network's guess of how many points that action leads to. The AI
presses the key combination with the highest guess. Learning means improving those guesses:

- **Replay memory:** every step is saved (saw this, pressed that, got these points). Each
  learning step studies 256 random memories, so it doesn't only learn from the last few seconds.
- **Double DQN with 3-step returns:** the target is the points of the next 3 steps plus a
  guess for everything after that. A slowly following copy of the network makes that guess
  (soft update, 0.5 % per step), which keeps learning stable.
- **Exploration:** at first every key press is random. Over 40,000 steps this drops to
  3 %. After that each attempt uses 3 %, 1 % or 0.3 %, so some laps try new things and
  others are clean. Every 10th attempt is a test with no random keys, and the best test
  lap is saved as `brain_D04_best.pt`.

### Practice from saved moments

TMInterface can save the full state of the simulation and jump back to it. While driving,
the AI saves a moment every 50 m. Half of all attempts start 50 to 400 m before a place
where recent attempts ended. So it practises the hard parts more, instead of driving the
easy first kilometre again every time.

### Lessons from a human

`teach.py` lets a person take over at a hard part. The AI drives there, the game freezes,
and you drive to the end of that part with the arrow keys. Your keys are converted to the AI's 7 actions
and saved. During training, 32 of every 288 memories studied come from these lessons, with
an extra rule: in your lessons, your action must score higher than the others. This rule
fades out over 300,000 steps for each lesson, so the AI first copies you and can then
become faster than you.

## What worked

**Practice from saved moments** got it past most of the track, but not a short climb at
3,300 m. In 99 practice runs it never got past 3,500 m. I drove that part 5 times with
`teach.py`, and afterwards 215 of its next 312 practice runs got past it. Soon after, it
finished the whole track for the first time.

**The drop at 3,965 m** was the biggest time loss after that. The road ends and lands 15 m
lower. The AI braked to about 120 km/h and fell down the edge. My recorded line follows a
parabola: I had flown over it at around 285 km/h. At in-between speeds the car crashes, and
the AI had only 2 successes in 20 tries above 200 km/h. So it couldn't find the fast way
by small improvements. I drove 16 runs over it, kept the 11 fastest (about 410 km/h, no
braking), and the AI's best lap went from 71.4 s to 62.9 s in an hour, to 54.6 s
overnight and to 52.9 s the next morning. It now crosses the drop at about 430 km/h.

**How the slow parts were found:** there is no logging of positions. Every saved memory
stores 3-step discounted points, so the points of each single step, and with them the
distance driven, can be solved backwards from the end of each attempt. Combined with the
road points it saw, that rebuilds where it was and how fast, for its last 300,000 steps.

## Project layout

```
src/
├── launch_game.ps1   starts the game through TMLoader and opens port 8478 for the plugin
├── speed.py          prints the car's live speed; also holds the socket helpers the others use
├── control.py        first test of control: Python holds gas and steers, then restarts
├── record.py         records a human run and saves it as the track line
├── track_D04.npz     the recorded line for D04-Race, one point every 2 m
├── env.py            the game as a Gymnasium environment: inputs, actions, points, saved moments
├── train.py          the DQN: network, replay memory, practice, lessons, training loop, --watch
└── teach.py          lets a human drive a hard part and saves it as lessons
```

The files are in the order they were made, from the first connection test to training.

Training writes these next to `src` (not in the repo): `brain_D04.pt` (newest brain),
`brain_D04_best.pt` (best test lap), `memory_D04.npz` (replay memory, about 100 MB),
`lessons_D04.pkl`, `training_D04.csv` (every attempt) and `training_D04_splits.csv`
(speed in each 500 m of every finished lap).

## Running it

Windows only (TMInterface is a Windows tool).

**Needed:** TrackMania Nations Forever (free, on Steam),
[TMLoader](https://tomashu.pages.dev/software/tmloader) with TMInterface 2.1 in a profile named
`default`, and Python 3.11.

1. Copy `Python_Link.as` from Linesight
   ([`trackmania_rl/tmi_interaction/Python_Link.as`](https://github.com/pb4git/linesight/blob/main/trackmania_rl/tmi_interaction/Python_Link.as))
   to `Documents\TMInterface\Plugins`.
2. Install the Python packages:
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install numpy gymnasium tminterface torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
   ```
3. Start the game with the script, not the Play button in TMLoader (only the script opens the port):
   ```powershell
   .\src\launch_game.ps1
   ```
4. Open D04-Race, then:
   ```powershell
   .venv\Scripts\python.exe src\train.py            # train at 5x speed (Ctrl+C saves everything)
   .venv\Scripts\python.exe src\train.py --watch    # watch the best lap at normal speed
   .venv\Scripts\python.exe src\teach.py --start 3600 --until 4250   # drive a part yourself
   ```

For another track, set `TRACK` in `record.py`, drive it once with `record.py` to record
the line, then train.

Only one script can be connected to the game at a time.

## Limitations

- It only knows one track. A new track needs a new recorded line and training from scratch.
- It only sees numbers, not the screen. It doesn't know about walls or the road edges,
  only the recorded line and its own movement, and learns the rest from crashing.
- The lap isn't perfect. The AI's fastest passes through each 100 m, taken from different
  laps, add up to about 51 s. It never put them all into one lap.

## Credits

- [Linesight](https://github.com/pb4git/linesight), for the `Python_Link.as` plugin and as
  a reference for how to set up RL in TrackMania.
- [TMInterface](https://donadigo.com/tminterface/) by donadigo, and TMLoader.
