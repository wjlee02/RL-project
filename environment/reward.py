"""Reward: did the gripper really take the object?  (simulator ground truth, used ONLY for the reward)

After a pick, the next motion (lift / pull) runs for one executed chunk (10 steps). The pick counts as held if the
object followed the gripper over that window:
  * the object moved at least FOLLOW x the gripper's displacement,
  * it did not fly off (more than LAUNCH_RATIO x the gripper's displacement AND more than LAUNCH_M metres),
  * on a lift, it also rose at least LIFT_Z x the gripper's rise (a knocked-over object moves, but not up),
  * at least one finger touches it.
A pick that is never read (the arm stalls) is a failure as well; environment/pick_env.py ends it with reward 0.
"""
import numpy as np

FOLLOW, LAUNCH_RATIO, LAUNCH_M, LIFT_Z, MIN_MOVE = 0.3, 3.0, 0.4, 0.3, 0.01


def grasp_held(gripper0, gripper1, object0, object1, finger_contacts=None, lifting=False):
    """World xyz [m] of the gripper and of the object, before and after the motion that follows the pick.
    finger_contacts: how many finger links touch the object afterwards (None = unknown)."""
    g0, g1, o0, o1 = (np.asarray(x, float) for x in (gripper0, gripper1, object0, object1))
    d_grip, d_obj = np.linalg.norm(g1 - g0), np.linalg.norm(o1 - o0)
    if d_grip < MIN_MOVE:                          # too little motion to judge by: contact decides
        return finger_contacts is None or finger_contacts >= 1
    held = FOLLOW * d_grip <= d_obj <= max(LAUNCH_RATIO * d_grip, LAUNCH_M)
    rise = g1[2] - g0[2]
    if held and lifting and rise >= 0.01:
        held = (o1[2] - o0[2]) >= LIFT_Z * rise
    if held and finger_contacts is not None:
        held = finger_contacts >= 1
    return bool(held)


if __name__ == "__main__":
    up = [0, 0, 0.05]
    assert grasp_held([0, 0, 0], up, [0, 0, 0], up, 2, lifting=True)                    # lifted with the gripper
    assert not grasp_held([0, 0, 0], up, [0, 0, 0], [0, 0, 0], 0, lifting=True)         # left on the table
    assert not grasp_held([0, 0, 0], up, [0, 0, 0], [0.04, 0, 0], 1, lifting=True)      # pushed aside
    assert not grasp_held([0, 0, 0], up, [0, 0, 0], up, 0, lifting=True)                # no finger on it
    assert not grasp_held([0, 0, 0], up, [0, 0, 0], [0, 0, 0.9], 1, lifting=True)       # launched
    print("reward checks ok")
