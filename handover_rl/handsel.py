"""Pick the hand model: HR_HAND=dex3 (default; Justin's Dex3, hands_dex3.py) or inspire (primitive, hands.py).

Exports, for either hand: HAND (name), HAND_DOF (per-hand joint suffixes), HAND_ACT (left then right joint names),
CLOSED / LO / HI (per joint name, radians), get_robot_cfg, DATA_SUFFIX (prep output differs per hand: the padded
motions carry that hand's joints)."""
import os

HAND = os.environ.get("HR_HAND", "dex3")
if HAND == "dex3":
  from handover_rl import hands_dex3 as _H
  HAND_DOF, HAND_ACT, CLOSED, get_robot_cfg = _H.HAND_DOF, _H.HAND_ACT, _H.CLOSED, _H.get_robot_cfg
  LO = {n: float(v[0]) for n, v in _H.LIMITS.items()}; HI = {n: float(v[1]) for n, v in _H.LIMITS.items()}
  DATA_SUFFIX = "_dex3"
elif HAND == "inspire":
  from handover_rl import hands as _H
  HAND_DOF, get_robot_cfg = _H.HAND_DOF, _H.get_robot_cfg
  HAND_ACT = [f"{s}_hand_{n}_joint" for s in ("left", "right") for n in HAND_DOF]
  CLOSED = {f"{s}_hand_{n}_joint": _H.CLOSED[n] for s in ("left", "right") for n in HAND_DOF}
  LO = {n: 0.0 for n in HAND_ACT}
  HI = {f"{s}_hand_{n}_joint": _H.RANGE[n] for s in ("left", "right") for n in HAND_DOF}
  DATA_SUFFIX = ""
else:
  raise ValueError(f"HR_HAND={HAND}: use dex3 or inspire")
