"""parametric quadruped in mujoco with an open-loop sine gait.

fitness is forward (+x) displacement of the torso after a fixed sim time.
the sim is deterministic: same params and physics give the same number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Param:
    name: str
    unit: str
    lo: float
    hi: float
    desc: str


PARAMS: tuple[Param, ...] = (
    Param("torso_length", "m", 0.2, 0.8, "length of the box body along the walking direction"),
    Param("torso_width", "m", 0.1, 0.4, "width of the box body"),
    Param("thigh_length", "m", 0.05, 0.35, "upper leg segment length"),
    Param("shin_length", "m", 0.05, 0.35, "lower leg segment length"),
    Param("leg_radius", "m", 0.01, 0.05, "radius of the leg capsules"),
    Param("hip_range", "deg", 5.0, 80.0, "max hip swing angle either side of vertical"),
    Param("knee_range", "deg", 5.0, 80.0, "max knee bend angle either side of straight"),
    Param("gait_frequency", "Hz", 0.5, 5.0, "frequency of the sine gait"),
    Param("hip_amplitude", "fraction of hip_range", 0.0, 1.0, "hip swing amplitude"),
    Param("knee_amplitude", "fraction of knee_range", 0.0, 1.0, "knee swing amplitude"),
    Param("phase_left_right", "rad", 0.0, 2 * math.pi, "phase lag of right legs vs left legs"),
    Param("phase_front_back", "rad", 0.0, 2 * math.pi, "phase lag of hind legs vs front legs"),
    Param("knee_phase", "rad", 0.0, 2 * math.pi, "phase lag of each knee vs its hip"),
    Param("joint_stiffness", "N m/rad", 5.0, 100.0, "position servo gain at every joint"),
)
NAMES = tuple(p.name for p in PARAMS)
DIM = len(PARAMS)
LO = np.array([p.lo for p in PARAMS])
HI = np.array([p.hi for p in PARAMS])


@dataclass(frozen=True)
class Physics:
    gravity: float = 9.81
    friction: float = 1.0
    sim_time: float = 2.0
    # 0.0005, not 0.002: at 0.002 cma-es found designs that exploit integration
    # error (4.33 m at 0.002, 0.86 m at 0.0005; scripts/timestep_check.py)
    timestep: float = 0.0005


NATURAL = Physics()
# counterfactual physics: moon gravity and a slippery floor. on 400 random
# designs the rank correlation of scores between NATURAL and ALTERED is about
# 0, so knowing what walks on earth does not say what moves here.
ALTERED = Physics(gravity=1.62, friction=0.3)

MAX_TORQUE = 6.0  # N m per joint, so designs cannot launch themselves
MIN_UPRIGHT = 0.35  # episode ends when the torso z axis tips past ~70 degrees

# legs: name, x sign (front +1 / hind -1), y sign (left +1 / right -1)
LEGS = (("fl", 1, 1), ("fr", 1, -1), ("hl", -1, 1), ("hr", -1, -1))


def to_dict(x) -> dict[str, float]:
    return {n: float(v) for n, v in zip(NAMES, x)}


def build_xml(x: np.ndarray, phys: Physics) -> str:
    p = to_dict(np.clip(x, LO, HI))
    hl, hw = p["torso_length"] / 2, p["torso_width"] / 2
    r = p["leg_radius"]
    th, sh = p["thigh_length"], p["shin_length"]
    hip = p["hip_range"]
    knee = p["knee_range"]
    kp = p["joint_stiffness"]
    z0 = th + sh + r + 0.06
    legs, acts = [], []
    for name, sx, sy in LEGS:
        legs.append(f"""
      <body name="{name}_thigh" pos="{sx * hl * 0.9:.4f} {sy * (hw + r):.4f} -0.03">
        <joint name="{name}_hip" type="hinge" axis="0 1 0" range="{-hip:.3f} {hip:.3f}" damping="0.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-th:.4f}" size="{r:.4f}" density="500"/>
        <body name="{name}_shin" pos="0 0 {-th:.4f}">
          <joint name="{name}_knee" type="hinge" axis="0 1 0" range="{-knee:.3f} {knee:.3f}" damping="0.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-sh:.4f}" size="{r:.4f}" density="500"/>
        </body>
      </body>""")
        for j in ("hip", "knee"):
            acts.append(
                f'<position joint="{name}_{j}" kp="{kp:.3f}" ctrlrange="-3.2 3.2" '
                f'forcelimited="true" forcerange="-{MAX_TORQUE} {MAX_TORQUE}"/>'
            )
    return f"""<mujoco>
  <compiler angle="degree"/>
  <option timestep="{phys.timestep}" gravity="0 0 {-phys.gravity:.4f}" integrator="implicitfast"/>
  <default><geom friction="{phys.friction:.4f} 0.005 0.0001" condim="3"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="50 50 0.1"/>
    <body name="torso" pos="0 0 {z0:.4f}">
      <freejoint/>
      <geom type="box" size="{hl:.4f} {hw:.4f} 0.04" density="1000"/>{''.join(legs)}
    </body>
  </worldbody>
  <actuator>
    {' '.join(acts)}
  </actuator>
</mujoco>"""


def gait_targets(p: dict[str, float], t: float) -> np.ndarray:
    """joint targets in radians, ordered like the actuators (per leg: hip, knee)."""
    w = 2 * math.pi * p["gait_frequency"]
    ha = math.radians(p["hip_range"]) * p["hip_amplitude"]
    ka = math.radians(p["knee_range"]) * p["knee_amplitude"]
    out = []
    for name, sx, sy in LEGS:
        ph = (p["phase_left_right"] if sy < 0 else 0.0) + (p["phase_front_back"] if sx < 0 else 0.0)
        out.append(ha * math.sin(w * t + ph))
        out.append(ka * math.sin(w * t + ph + p["knee_phase"]))
    return np.array(out)


# contact dynamics make a single rollout chaotic: a 1e-6 change in params can
# move the score by over 0.5 m. the score is therefore the mean over a fixed
# set of small initial torso velocity kicks. still deterministic.
N_INIT = 4
_rng = np.random.default_rng(0)
INIT_KICKS = np.c_[_rng.normal(0, 0.02, (N_INIT, 3)), _rng.normal(0, 0.05, (N_INIT, 3))]


def rollout(x, phys: Physics = NATURAL, kick=None) -> tuple[float, bool]:
    """one rollout. returns (forward distance in m, ok). ok is False if the
    sim blew up. if the torso falls over, the episode stops there and any
    forward progress is forfeited (score min(distance, 0)). without this rule
    cma-es found tall bodies that walk ~1.6 s then tip forward for ~1.1 m."""
    x = np.clip(np.asarray(x, dtype=float), LO, HI)
    model = mujoco.MjModel.from_xml_string(build_xml(x, phys))
    data = mujoco.MjData(model)
    if kick is not None:
        data.qvel[:6] = kick
    p = to_dict(x)
    x0 = float(data.qpos[0])
    n = int(round(phys.sim_time / phys.timestep))
    fell = False
    for i in range(n):
        data.ctrl[:] = gait_targets(p, i * phys.timestep)
        mujoco.mj_step(model, data)
        if data.xmat[1][8] < MIN_UPRIGHT:
            fell = True
            break
    q = data.qpos
    ok = bool(np.all(np.isfinite(q))) and abs(q[2]) < 5.0 and abs(q[0]) < 50.0
    if not ok:
        return 0.0, False
    d = float(q[0] - x0)
    return (min(d, 0.0) if fell else d), True


def simulate(x, phys: Physics = NATURAL) -> tuple[float, bool]:
    """the fitness: mean forward distance over the fixed initial kicks."""
    rs = [rollout(x, phys, k) for k in INIT_KICKS]
    return float(np.mean([r[0] for r in rs])), all(r[1] for r in rs)
