# P11 - Fly It Yourself, Safely
### Team
| Member | Matricola |
| :--- | :---: |
| Alessio Maria Falchi | 2064959 |
| Julia Claudia Istoc | 2058878 |
| Francesca Cinelli | 2046606 |

## Project Overview

This repository implements a shared-control framework for piloting a quadrotor with a keyboard in CoppeliaSim. The final objective is to let a human provide velocity or acceleration commands while a Control Barrier Function (CBF) safety filter modifies those commands only when needed to avoid collisions.

The current implementation provides the baseline, manual-flight portion of the project: a CoppeliaSim quadrotor scene, keyboard input, direct quadrotor dynamics control, obstacle monitoring, and flight logging. The CBF safety filter is planned for the later milestones and is not yet applied to the pilot commands.

### Repository organization

```text
FlyItYourself/
├── README.md
├── requirements.txt
├── run_m1.py                  # M1 entry point and CoppeliaSim runtime loop
├── bridge/
│   └── logger.py              # CSV flight-data logger
├── control/
│   └── quadrotor_controller.py # Pilot-command mapping and SE(3) wrench control
├── input/
│   └── keyboard_input.py      # Keyboard pilot commands and frame control
├── logs/
│   └── m1_flight.csv          # Generated flight log (at execution time)
├── scene/
│   └── world.ttt              # Main CoppeliaSim scene
├── docs/                      # Course and control reference material
└── user_feedback/             # User feedback system implementation (TODO)
```

## How To Run

### Prerequisites

- CoppeliaSim with the ZMQ remote API enabled
- Python 3
- The Python dependencies listed in `requirements.txt`

### Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Open `scene/world.ttt` in CoppeliaSim, leave CoppeliaSim running, and execute the simulation script from another terminal:

```bash
python run_m1.py
```

By default, the pilot commands are acceleration commands:

```bash
python run_m1.py --mode acceleration
```

Velocity mode is also available:

```bash
python run_m1.py --mode velocity
```

### Keyboard controls

| Key | Action |
| :--- | :--- |
| W / S | Forward / backward |
| A / D | Left / right |
| R / F | Up / down |
| Q / E | Yaw left / yaw right |
| H | Toggle between body-NED and world-NED pilot commands |
| Ctrl+C | Stop the script and simulation |

The script converts the pilot commands into a desired quadrotor acceleration, computes the corresponding force and torque in the NED reference frame, applies them to the CoppeliaSim rigid body, and periodically logs the drone state and obstacle distances. Simulation data is written to `logs/m1_flight.csv` until the run ends.

## Milestone 1

Milestone 1 is the baseline required before the safety-filter implementation. Its objective is to demonstrate a working model, scene, input device, and uncontrolled flight loop.

The implementation currently includes:

- A CoppeliaSim scene with a dynamic quadrotor, static and moving obstacles, and a goal.
- Automatic identification of the quadrotor mass and inertia from the simulated rigid bodies.
- A keyboard pilot interface using velocity or acceleration commands.
- A direct quadrotor controller that maps the pilot command to force and torque on the vehicle using NED coordinates and geometric attitude tracking on SO(3).
- A body/world NED command-frame toggle for pilot testing.
- Collision detection and minimum-distance monitoring for the static and moving obstacles.
- CSV logging of position, velocity, nominal and applied commands, obstacle distances, goal distance, and collision status.
- A periodally moving obstacle, providing a simple dynamic-safety test case.

At M1 stage, `u_applied` is the nominal pilot command and no CBF is modifying it yet. This gives a reproducible baseline for comparing safe filtered control against unfiltered manual flight in the following milestones.