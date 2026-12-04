# voice-turret

Talk to a robotic turret and watch it respond in a physics simulation. Say "go right a bit and
up" or "shoot the red one": on-device speech recognition hears you, a local LLM turns your words
into tool calls, and a MuJoCo-simulated turret moves, aims and fires at targets on a test range.
The turret is modeled on a remote weapon station: armored housing, sight pod, ammo box, a
jacketed barrel that recoils on a spring-damped slide, and a muzzle flash. Sound is synthesized
in code: a servo whine that follows how fast the turret turns, a gunshot, and a steel ring
when a plate is hit. Everything runs on
your machine; nothing goes to the cloud.

```text
you: "shoot the red one"
heard: shoot the red one
tool: aim_at_target(target=red) -> aimed at red: right 30.0°, up 1.3°, 9.0 m
tool: fire() -> hit red
```

## Architecture

```mermaid
flowchart LR
    Mic([Microphone]) --> Ears
    Ears[Ears<br/>Moonshine streaming STT] -- utterance queue --> Brain
    Ears -- "stop / freeze / halt" --> Safety[[Stop]]
    Brain[Brain<br/>Ollama tool calling] -- tool calls --> Skills
    Skills[Skills<br/>move_by, move_to, aim_at_target, fire, reset_targets] --> Driver
    Driver[TurretDriver HAL<br/>SimTurret: servo-style motion] --> World
    Safety --> Driver
    World[MuJoCo world<br/>500 Hz physics, shells, hits] --> Viewer[MuJoCo viewer]
    Ears & Brain & Driver -.-> Telemetry[Rerun dashboard + terminal log]
```

| Piece | What it does |
|---|---|
| **Ears** (`speech.py`) | Moonshine streaming speech-to-text with voice-activity detection and live captions. Stop phrases are caught here, before any LLM, so stopping never depends on the model. |
| **Brain** (`agent.py`) | One fresh request per command to a local Ollama model: the turret's state, the last 3 commands and what you said. The model answers with tool calls. |
| **Skills** (`skills.py`) | The five tools the model can call. Arguments are validated; aiming at a target uses a ballistic solver instead of the model's guess. |
| **Driver** (`driver.py`) | The hardware abstraction (`TurretDriver`, `Perception`). `SimTurret` emulates servo firmware with trapezoidal, time-coordinated motion. A real servo driver would implement the same protocol. |
| **World** (`world.py`, `scene.xml`) | MuJoCo scene: turret with position-controlled servos, four knock-down targets, a pool of physically simulated shells with hit detection. |
| **Telemetry** (`telemetry.py`) | Terminal log plus a Rerun dashboard: turret angles (goal vs actual), latency per stage, and a log of what was heard, called and replied. |

Design notes and the decisions behind them: [docs/design.md](docs/design.md).

## Requirements

- macOS on Apple Silicon (developed on an M4 Pro). The simulation and tests also run on Linux.
- Python 3.12 or newer.
- [Ollama](https://ollama.com) running, with the default model pulled (it needs about 25 GB of
  memory while loaded):
  ```bash
  ollama pull gemma4:26b-nvfp4
  ```

## Setup

```bash
python3 -m venv .venv
make setup
```

The first voice run downloads the speech model (about 260 MB) and macOS asks for microphone
access. Allow it for the terminal app you run from.

## Run

| Command | What you get |
|---|---|
| `make run` | Voice control: the 3D viewer and the Rerun dashboard open; just talk. |
| `make text` | Type commands in the terminal instead of speaking. |
| `.venv/bin/voice-turret --model qwen3.5:4b-mlx` | Another Ollama model. |
| `.venv/bin/voice-turret --no-rerun` | Without the dashboard. |
| `.venv/bin/voice-turret --no-sound` | Without the motor and gunshot sounds. |
| `.venv/bin/voice-turret --no-voice` | The turret doesn't talk back (it still shows its messages). |
| `.venv/bin/voice-turret --text --headless --no-rerun` | No windows at all (scripts, CI). |

On macOS the viewer must run under MuJoCo's `mjpython` launcher; `voice-turret` switches to it by
itself. Ctrl+C or closing the viewer shuts down cleanly.

### Things to say

- "go right a bit and up", "turn left a lot", "a little lower", "slowly turn right"
- "center", "face ninety degrees left"
- "aim at the red target", "shoot the blue one", "shoot green then red", "knock down the yellow one", "fire"
- "more", "again", "the other way" (relative to your last command)
- "reset the targets"
- "stop" / "freeze" / "halt": stops immediately. "stop, go left instead" stops, then goes left;
  "go left, stop" cancels the move.

Chatter never moves it. It stays silent only when the words are clearly not for it, like people
nearby talking to each other ("I'll fire him tomorrow"). Anything that might be for it gets an
answer: a greeting, a question, a complaint, even a garbled order ("Did you mean shoot blue,
green, then yellow?"). Right after it speaks or acts, whatever you say next always gets an
answer, if only "Sorry, I didn't catch that."

### It talks back

Like a radio readback, the turret says what it understood before it acts, then what happened,
out loud and in the viewer's "Turret says" line:

```text
you: shoot the red one          turret: Aiming at red, firing.  ...  Hit red.
you: where are you pointing     turret: I'm pointing right 30°, up 1°.
you: shoot the purple one       turret: I don't see a purple target; the targets are ...
you: aim at the target          turret: Which target should I aim at?
you: that's not what I said     turret: Sorry, what should I do?
```

The readback and results are built from the actual tool calls, so what it says always matches
what it did; the model only writes answers and clarifying questions. While it talks, the mic
ignores everything except "stop", so it never obeys its own voice and your stop always works.
It never says a stop word itself: a model answer that contains one is shown, not spoken.

### Keys in the viewer

| Key | Action |
|---|---|
| Space | Emergency stop. It stays engaged until you press Space again; voice can't release it. |
| 8 | Mute or unmute the microphone. |
| 9 | Stand the targets back up. |

The red aiming laser shows where the barrel points, so even small moves are easy to see.
The light on the back of the turret shows its state: green listening, amber thinking, grey
muted, red e-stop. The top-left overlay shows what was heard and the last action. Press `]` to
cycle to the turret's bore-sight camera.

## Configuration

`voice_turret.toml` overrides any default from `src/voice_turret/config.py`, for example:

```toml
rerun = true
sound = true

[agent]
model = "gemma4:26b-nvfp4"

[turret]
speeds_deg_s = { slow = 30.0, normal = 90.0, fast = 180.0 }

[speech]
model_arch = "medium-streaming"   # or small-streaming / tiny-streaming for lower latency
```

## Quality

```bash
make lint       # ruff + mypy (strict)
make test       # unit tests and headless physics tests
make test-all   # also the integration tests (real speech model, macOS `say` audio)
make eval       # the LLM eval against your Ollama model
```

The physics tests aim and fire at every target in the real simulation and check that each one is
hit and topples. The LLM eval sends 41 spoken commands through the real agent and checks the tool
calls, including chatter that must not move the turret and words to the turret that must get an
answer. It gates on at least 90% correct and zero actions on non-commands. Results on an M4 Pro
(the other models were measured on the earlier 31-case set):

| Model | Correct | Acted on chatter | First response (p50) |
|---|---|---|---|
| **gemma4:26b-nvfp4** (default) | **95%** | **0** | **0.48 s** |
| qwen3.5:4b-mlx | 71% | 0 | 0.89 s |
| qwen3.5:4b | 65% | 3 | 2.52 s |
| qwen3.5:35b-mlx | 26% | 0 | returns no tool calls |

Known misses with the default model: the terse "hit green then red" sometimes gets "Did you mean
shoot green, then red?" instead of shots (say "shoot green then red"), and "go right a bit and
up" reads the "up" as the default 15°.

## Safety

The turret turns all the way around like a real slip-ring mount; tilt limits are enforced in
the robot model, the servo command range and the tools. Fire has a
cooldown (0.3 s) and a cap (5 shots per command). The agent stops after 4 model calls per
command, and every wait has a timeout. Voice "stop" halts at once without the LLM; the Space
e-stop latches.

## Towards ROS 2 and real hardware

The components map onto ROS 2: Ears publishes utterances (`/voice/utterance`), the skills become
action servers, `TurretDriver` becomes a `ros2_control` hardware interface, the MuJoCo world maps
to `mujoco_ros2_control`, and Rerun to Foxglove or RViz. Driving real servos means implementing
`TurretDriver` and `Perception` for the hardware; the brain, speech and tools stay the same.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Ollama is not running` | `ollama serve` |
| `Model … is not pulled` | `ollama pull <model>` |
| `Speech recognition could not start` | System Settings > Privacy & Security > Microphone: allow your terminal. Or use `make text`. |
| Commands are misheard | Speak close to the microphone; try `model_arch = "medium-streaming"` (the default) if you changed it. |
| No dashboard window | `--no-rerun`, or reinstall with `make setup` (the Rerun viewer ships with `rerun-sdk`). |
