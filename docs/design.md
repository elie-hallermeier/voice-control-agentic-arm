# Robot Whisperer: Design

Status: approved and implemented · 2026-11-28

## 1. Intent

Speak to a robotic turret in plain English ("go right a bit and up", "shoot the red one")
and watch it respond live in a physics simulation. A local LLM turns speech into tool
calls; the tools drive the turret through the same kind of interface a real robot would
expose.

The owner wants two things at once:

- **Industry grade, not a prototype.** Built the way a robotics company would build it:
  a real physics simulator, a proper robot model, servo-like motion, a hardware
  abstraction, deterministic safety, telemetry, tests and an LLM eval suite.
- **Simple and working.** Few moving parts, readable code, one install command and one
  run command.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Hands-free voice control: always listening, live captions, commands executed as soon
   as you stop talking.
2. Physically simulated pan/tilt turret in MuJoCo with a live 3D viewer.
3. Targets in the scene that can be aimed at by name and shot with simulated projectiles,
   with hit detection.
4. Fully local and offline after the first model downloads: on-device speech-to-text,
   local LLM via Ollama.
5. A telemetry dashboard (Rerun) showing what was heard, what the LLM decided, and how the
   turret responded, with per-stage latency.
6. Tests, an LLM eval suite, linting and type checking, CI config.

**Non-goals (for now)**

- Real hardware. The driver interface is designed so it can be added later.
- ROS 2. The architecture maps onto ROS 2 nodes, topics and actions (section 13), but ROS
  is not installed or used.
- Cloud LLMs (Claude, OpenAI). The owner chose local only.
- Spoken replies (text-to-speech), wake words, multiple turrets, computer vision.
- A camera (`look`) tool for the agent. All three local models accept images, so it can
  be added later as one more tool without redesign.

**Anti-goals (a failure even if it technically works)**

- The turret acts on speech that was not a command (background talk, filler words).
- It feels laggy: more than ~2.5 s from the end of speech to the turret starting to move.
- Motion that teleports or is physically implausible.
- Setup that needs more than one install command plus one run command (Ollama and its
  model are already on the machine).
- Abstractions that make the code harder to follow than the problem requires.

## 3. Constraints

- macOS 26, Apple M4 Pro, 48 GB RAM. Python 3.14 in the PyCharm-created `.venv`.
  Every dependency below has a Python 3.14 / macOS arm64 wheel (checked on PyPI).
- Ollama 0.40.16 server with `qwen3.5:4b-mlx`, `qwen3.5:4b`, `qwen3.5:35b-mlx`,
  `gemma4:26b-nvfp4` already pulled.
- On macOS, MuJoCo's passive viewer (`mujoco.viewer.launch_passive`) only works when the
  script runs under MuJoCo's `mjpython` launcher, because rendering must own the main
  thread. The run command must hide this.
- No commits or pushes unless the owner asks in that turn.

## 4. Approaches considered

| Approach | Trade-offs | Verdict |
|---|---|---|
| **A. MuJoCo, ROS-style architecture, pip only** | Industry-grade physics (Google DeepMind; PickNik's MoveIt Pro and `ros2_control` integrate it), native on Apple Silicon, `pip install`. Not literally ROS; needs `mjpython` on macOS. | **Chosen by the owner** |
| B. Full ROS 2 Jazzy (RoboStack conda) + `ros2_control` + RViz2 | The literal industry stack, but community-only on macOS, Python 3.12 conda env instead of the venv, GBs of installs, build/launch tooling, fragile. | Rejected |
| NVIDIA Isaac Sim | Needs an NVIDIA RTX GPU. | Impossible on this Mac |
| PyBullet / game engines (pygame, Ursina) | PyBullet is unmaintained with no 3.14 wheel; game engines are not robotics tooling. | Rejected |

Owner decisions: A; **local Ollama only**; **hands-free listening**; **targets + firing**;
**commands queue while the turret is busy, and only "stop" cuts in**.

## 5. Architecture

Five components, each a future ROS 2 node, connected by thread-safe queues and a
lock-protected turret API. One process.

```mermaid
flowchart LR
    Mic([Microphone]) --> Ears
    subgraph App[robot_whisperer process]
        Ears[Ears<br/>Moonshine streaming STT + VAD] -- utterance queue --> Brain
        Ears -- "stop / freeze / halt" --> Safety[[E-stop]]
        Brain[Brain<br/>Ollama agent loop] -- tool calls --> Skills
        Skills[Skills<br/>move_by, move_to, aim_at_target, fire, reset_targets] --> Driver
        Driver[Turret driver HAL<br/>SimTurret: setpoint generator] --> Sim
        Safety --> Driver
        Sim[MuJoCo world<br/>physics 1 kHz, projectiles, hit detection] --> Viewer[MuJoCo viewer 60 Hz]
        Ears & Brain & Driver & Sim -.-> Telemetry[Rerun telemetry]
    end
```

**Threads**

| Thread | Owns | Notes |
|---|---|---|
| Main (under `mjpython`, the GUI runs on the real main thread) | Sim loop: step physics in real time, run the setpoint generator, check hits, sync the viewer at ~60 Hz | Only thread that touches `MjData`. Everything else goes through the driver's lock-protected API. |
| Audio (Moonshine's own) | Mic capture, VAD, transcription | Callbacks only enqueue; never block. |
| Brain | Pops utterances, calls Ollama, executes tools | Tools block until their action completes (like ROS actions), so "aim then fire" is naturally sequential. |
| Telemetry | Rerun SDK's internal threads | Logging calls are non-blocking. |

## 6. Robot and scene (MJCF)

Frames follow ROS REP-103: x forward, y left, z up, SI units, radians internally.

- **Turret:** modeled on a remote weapon station, built from MuJoCo primitives. A bolted
  pedestal on a concrete pad carries the `pan` stage (turntable, electronics housing,
  trunnion cheeks, antenna, status light). The `tilt` stage (axis chosen so positive = up)
  carries the receiver, ammo box, sight pod with lenses, and a jacketed barrel with a muzzle
  brake. The barrel rides a spring-damped `recoil` slide and is kicked back with the shell's
  momentum when it fires; a 50 ms muzzle flash (geoms plus a point light) shows at the same
  time. The `muzzle` site is 1.16 m from the tilt pivot, and `turret_cam` is a bore sight just
  past it.
- **Limits:** pan turns all the way around, any number of times (a slip ring, as on real
  remote weapon stations); absolute aims take the shortest way around and angles are reported
  within ±180°. Tilt is limited to −10°…+60°, enforced by the MJCF joint range, the actuator
  control range and the skills layer (three layers, as on real robots).
- **Aiming laser:** the viewer draws a red beam from the muzzle along the barrel to the first
  thing it hits (a MuJoCo ray cast), so even a 5° nudge is easy to see.
- **Actuators:** MuJoCo `position` actuators with critical damping and force limits, which
  behave like hobby/industrial servos.
- **Targets:** 4 colored plates (red, green, blue, yellow) on posts at different bearings
  (about −50°…+50°) and distances (about 6–15 m); at least one elevated so tilt matters.
  Plates have free joints so they physically topple when hit. "Down" = tipped more than
  45° from upright. A reset restores the initial poses.
- **Projectiles:** a fixed pool (about 8) of small spheres with free joints, parked out of
  view when idle (MuJoCo can't add bodies at runtime without recompiling). Firing places
  one at the muzzle with the barrel's velocity; it despawns after a few seconds. A short
  tracer trail is drawn in the viewer's user scene.
- **Look:** checker floor, sky gradient, shadows, industrial colors. Free camera starts
  behind and above the turret.

## 7. Motion control (driver / HAL)

```python
class TurretDriver(Protocol):
    def move_to(self, pan: float, tilt: float, speed: Speed) -> None: ...  # radians, non-blocking
    def wait_until_settled(self, timeout: float) -> bool: ...
    def stop(self) -> None: ...          # e-stop: hold current position, cancel pending motion
    def fire(self) -> Shot: ...          # returns a handle resolved to hit/miss
    def state(self) -> TurretState: ...  # angles, velocities, targets, settled flag
```

`SimTurret` implements it against MuJoCo, emulating servo firmware: a per-tick setpoint
generator with velocity and acceleration limits (trapezoidal profile) that feeds the
position actuators. Both axes are time-scaled to arrive together (coordinated motion).
Retargeting mid-motion is smooth. Speeds: `slow`, `normal`, `fast` map to configurable
max velocities. A future `ServoTurret` (for example Dynamixel servos, which have the same
profile-velocity/acceleration model in firmware) implements the same protocol.

## 8. Skills and LLM tools

The LLM sees five tools. Arguments are in **degrees** with human-friendly signs; the
conversion to REP-103 radians happens only at this boundary.

| Tool | Arguments | Behavior | Returns |
|---|---|---|---|
| `move_by` | `right_deg`, `up_deg`, `speed?` | Relative move (negative = left/down), clamped to limits | Final angles, and whether it was clamped |
| `move_to` | `right_deg`, `up_deg`, `speed?` | Absolute aim (0, 0 = straight ahead, level) | Final angles |
| `aim_at_target` | `target` (enum of target names) | Code solves the ballistic aim (bearing plus low-arc elevation for the muzzle speed and gravity, iterated for the muzzle offset) and moves there | Angles, distance |
| `fire` | — | Fires one projectile once the turret has settled; waits until it hits or lands | `hit <name>` or `miss` |
| `reset_targets` | — | Stands all targets back up | Confirmation |

Arguments are validated (pydantic) before execution. Invalid input goes back to the
model as a tool error so it can correct itself. Every move tool blocks until the turret
settles (with a timeout), so a single model response like `aim_at_target(red)` then
`fire()` runs in the right order.

## 9. Brain (agent)

- Ollama Python client, default model `gemma4:26b-nvfp4`, chosen by the eval (section 14).
  `think=False`, temperature 0, model kept loaded (`keep_alive`), and a warm-up request at
  startup that also loads the prompt.
- **System prompt:** the turret's role and sign conventions, the magnitude scale (numbers
  are used as said; "a bit"/"slightly" ≈ 5°, unspecified ≈ 15°, "a lot" ≈ 45°;
  "slowly"/"quickly" set the speed), the limits, and rules: act only on orders to the turret,
  answer anything else that might be meant for it (a greeting, a question, a complaint, a
  garbled order) in one short sentence, reply "ignored" only when the words are obviously
  people nearby talking to each other, aim without firing unless told to fire, and use
  aim_at_target for named targets.
- **One fresh request per command (built differently from the first draft):** the draft
  kept a growing chat history. In live tests a 4B model kept repeating earlier commands
  from that history and acted on chatter. So every command is now a single request: the
  system prompt plus one message with the current `[state]`, a `[recent]` line with the
  last 3 commands and what was done or said (so "more", "again", "the other way" work, and
  an answer to the turret's own question reads as one), and `[heard]`. Ignored words are
  left out: in tests, a `[recent]` full of "no action" made the model keep ignoring the
  operator, and chatter could become the "last command".
- **Follow-up window:** right after the turret replies or acts, the next words within 10 s
  are taken as meant for it, like the follow-up mode of smart speakers. If the model still
  says "ignored", the turret answers "Sorry, I didn't catch that." That fallback doesn't
  reopen the window, so people talking nearby get at most one such answer.
- **What the agent knows:** the agent never sees pixels or physics. Code reads the true
  state from MuJoCo and gives it text, which plays the role a real robot's encoders and
  perception system would:

  ```text
  [state] aim right 12°, up 3° · e-stop off · standing: red (right 30°, up 0°, 9.0 m),
          blue (left 45°, up 14°, 8.2 m) · down: green, yellow
  [recent] "go right a bit" → move_by(right_deg=5, up_deg=0)
  [heard] shoot the blue one
  → aim_at_target(target="blue")   ⇒ "aimed at blue: left 45.0°, up 15.1°, 8.2 m"
  → fire()                         ⇒ "miss: passed 0.4 m from blue"
  ```

  | Fact | Read from (sim) | Real-robot equivalent |
  |---|---|---|
  | Turret angles | Joint positions | Servo encoders |
  | Target direction (right/left, up/down) and distance | Target body positions relative to the turret | Camera + object detector |
  | Standing / down | Target orientation | Camera + object detector |
  | Hit / miss, where it landed | Projectile contacts | Hit sensor or camera |
- **Loop:** one response may hold several tool calls ("shoot red, then blue" →
  `aim_at_target`, `fire`, `aim_at_target`, `fire`). They run one after another, never in
  parallel, because they share one physical turret. When every call succeeds, the command is
  done; there is no follow-up model call, which is faster and stops small models from
  repeating themselves. If a call fails (invalid arguments, unknown target, e-stop
  engaged), the rest of that response's calls are skipped and reported, and the results
  go back to the model so it can re-plan. That follow-up happens at most 4 times per command.
  A miss is not a failure: to shoot again, the operator says "again" or "fire".
- **While busy (owner's choice):** a new command never interrupts the turn in progress;
  only a stop phrase does (section 11). Everything said in the meantime is combined, in
  order, into the next request, and a pending command skips any follow-up round.
- If the model emits text that looks like a tool call instead of a real tool call (a
  known Qwen 3.5 quirk), nothing executes and a warning is logged; the eval suite tracks it.

## 10. Ears (speech)

- `moonshine-voice` `MicTranscriber`, English **Medium Streaming** model (245M params,
  6.65% WER on the Open ASR leaderboard; Small/Tiny Streaming are config switches if
  latency needs it). Domain words (turret, fire, shoot, colors, directions) registered as
  key terms.
- `on_text` → live caption; `on_line` (a finished line, decided by its VAD) → utterance
  queue with timestamps.
- Filters: drop empty lines and pure filler ("um", "uh").
- **Deterministic voice stop:** a whole-word stop phrase anywhere in a finished line
  (stop, freeze, halt, cease fire, abort; negations like "don't stop" excluded) halts
  immediately, before the LLM sees anything. The LLM is never in the safety path. Details
  in section 11.
- Mute toggle from the keyboard (uses Moonshine's `mute()`).

## 11. Safety

Layered as on real robots: joint limits in the model, clamped control ranges, skill-level
validation and clamping, a fire rate limit (cooldown and a per-utterance shot cap), an
agent iteration cap, and timeouts on every blocking wait. Two stop levels, mirroring
industrial "stop" vs "emergency stop":

- **Voice stop (not latched).** Holds the current position, cancels pending motion,
  aborts the agent turn in progress (remaining tool calls are skipped and an in-flight
  LLM response is discarded when it arrives) and clears queued utterances. The next
  command works normally. If the line says more than the stop phrase ("stop, go left
  instead"), the rest goes to the brain after the halt, so false triggers cost at most a
  pause.
- **Keyboard e-stop (latched).** Same halt, then every motion and fire tool returns an
  error ("e-stop engaged") until the same key releases it. The brain's state line says
  the e-stop is engaged; voice cannot release it. The viewer shows a red indicator.

## 12. Operator experience

- **Run:** one command (`make run`, or the `robot-whisperer` entry point), which re-executes
  itself under `mjpython` on macOS when needed. The MuJoCo viewer and the Rerun dashboard
  open.
- **Viewer keys:** Space = e-stop (latched; press again to release), 8 = mute microphone,
  9 = reset targets. Every letter is already a MuJoCo viewer shortcut. Space's built-in
  "pause" does nothing here, because the app, not the viewer, steps the physics. A legend
  sits in the bottom-left corner.
- **In the viewer:** a status light on the turret (green listening, amber thinking, grey
  muted, red e-stop), a top-left overlay with the status, what was heard (live while you
  speak) and the last action, shell tracer trails, and a bore-sight camera at the muzzle
  (cycle cameras with `]`).
- **Sound (on by default, `--no-sound` to disable):** synthesized in `sound.py`, no audio
  files. A servo whine whose pitch and volume follow the turret's angular speed, a gunshot
  (crack, boom, rumble, one echo) on every shot, and a steel ring on every hit. Played through
  one mixing output stream. Fed through the speech recognizer, none of them produce text, so
  the turret can't trigger itself.
- **Talk-back (on by default, `--no-voice` to silence it):** like a radio readback, the turret
  says what it understood before acting ("Aiming at red, firing."), then the outcome ("Hit
  red.", "Missed, 40 centimeters from blue.") and any problem in plain words ("The emergency
  lock is on."). The readback and outcomes come from `narration.py`, built from the real tool
  calls and results, never written by the LLM. The LLM's words are used only to answer
  questions ("Red and blue are still standing.") and to ask when an order is unclear ("Which
  target?"). Spoken with macOS `say` on its own thread and shown as "Turret says" in the
  overlay. While it talks, the mic acts only on a stop phrase; the turret's own sentences never
  contain one (an LLM answer that does is shown but not spoken), so it can't obey or halt
  itself and the operator's stop always works.
- **Shutdown:** closing the viewer, Ctrl+C or SIGTERM stops everything cleanly.
- **Terminal:** concise color log: caption → heard → tool calls → result → latency.
- **Rerun dashboard (on by default, `--no-rerun` to disable):** time series of pan/tilt
  target vs actual, a text log of transcripts, tool calls, replies and hits, and
  per-stage latency (speech end → text, LLM, motion).
- **`--text` mode:** type commands in the terminal instead of speaking. It uses the same
  queue and pipeline, for noisy rooms and debugging.
- **Startup checks** with actionable messages: Ollama not running or model missing,
  microphone permission denied, first-run model download progress.

## 13. Path to ROS 2 and real hardware

| Here | ROS 2 equivalent |
|---|---|
| Ears → utterance queue | `/voice/utterance` topic (`std_msgs/String`) |
| Skills (blocking tools) | Action servers (`MoveTo`, `AimAtTarget`, `Fire`) |
| `TurretDriver` | `ros2_control` hardware interface |
| MuJoCo world | `mujoco_ros2_control` |
| Rerun telemetry | Foxglove / RViz |

## 14. Quality

- **Unit tests:** setpoint generator (limits, coordinated arrival, retargeting), ballistic
  solver, tool argument validation and clamping, stop-word detection, prompt/state
  formatting, agent loop against a scripted fake model.
- **Headless sim tests:** `move_to` reaches the target within tolerance and time;
  `aim_at_target` + `fire` actually hits each target in the physics simulation.
- **Speech test (macOS only):** WAV files generated with macOS `say` go through Moonshine
  and produce the expected text.
- **LLM eval suite:** about 40 golden utterances with expected tool calls and argument
  tolerances, including non-commands (chatter, filler, questions) that must produce no
  tool call, some of which must get an answer rather than be ignored. It runs against the live local model and reports the pass rate and p50/p95
  latency. It has two gates: ≥ 90% overall, and **zero** moves or shots on non-commands
  (reported separately, since a 90% average can hide a false fire). It exits non-zero if
  either gate fails.
- **Default model chosen by the eval:** tune the prompt and tool schemas first, then run
  the eval across the pulled models and make the default the fastest one that passes
  both gates within the latency budget. If none passes, report the numbers instead of
  lowering the bar.
- **Tooling:** `pyproject.toml` (src layout, package `robot_whisperer`), ruff (lint + format),
  mypy, pytest, Makefile (`setup`, `run`, `test`, `eval`, `lint`), GitHub Actions CI
  (lint, types, unit and sim tests; speech and LLM tests are skipped there), README with
  the architecture diagram and troubleshooting.
- **Dependencies (direct):** `mujoco`, `moonshine-voice`, `ollama`, `rerun-sdk`, `numpy`,
  `pydantic` (already pulled in by `ollama`). Dev: `pytest`, `ruff`, `mypy`.

## 15. Latency budget

Target: under 2 s from the end of speech to the turret starting to move.

| Stage | Expected |
|---|---|
| VAD decides the line is finished | 0.3–0.6 s |
| Final transcription (streaming, mostly done already) | < 0.1 s |
| LLM first response (`qwen3.5:4b-mlx`, measured 0.8–1.5 s in research) | ~1 s |
| Motion starts | immediate |

Every stage is measured and logged, so regressions show up in the dashboard and the eval.

## 16. Calls made by the designer (owner may override)

- Package name `robot_whisperer`; design doc lives at `docs/design.md`.
- Rerun dashboard on by default.
- Five tools (above); no `get_state` tool (state is injected instead); speed is an optional
  `slow | normal | fast` argument.
- pip + `pyproject.toml` in the existing `.venv` (no conda, no uv), so PyCharm keeps
  working as is.
- Moonshine over Parakeet/Whisper because it bundles mic capture, VAD and streaming captions,
  which keeps the speech code to a few lines.
- `git init` with a `.gitignore` is proposed in the plan; nothing is committed without the
  owner's ask.
- Two stop levels: a voice stop that halts but doesn't latch, and a latched keyboard
  e-stop (section 11).
- The eval picks the default local model, with a zero-false-fire gate (section 14).

## 17. Left to the builder

Exact gains, speeds and scene coordinates; key bindings; prompt wording; file split inside
the package; Rerun layout; number and wording of eval cases; CI details; how `mjpython`
re-exec is detected.
