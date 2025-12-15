import time
import pybullet as p
import torch
import numpy as np

from .load_model import connect_gui, load_kuka, step


TASK_IN_PROGRESS = None
TASK_SEQUENCE_STEP = 0
TASK_DURATION_FRAMES = 10


GESTURE_TASK_MAP = {
    0: "rest",
    1: "move_up",
    2: "move_down",
    3: "extend_forward",
    4: "retract",
    5: "rotate_left",
    6: "rotate_right",
    13: "open_gripper",
    14: "close_gripper",
    15: "perform_pick_and_place",
    20: "go_home_pose",
    21: "shake_left",
    22: "shake_right",
    "default": "rest"
}


IIWA_TASK_MAP = {
    "rest": [0, 0, 0, 0, 0, 0, 0],
    "move_up": [0.3, 0.5, 0.8, 0.6, 0.3, 0.2, 0.1],
    "move_down": [-0.3, -0.5, -0.8, -0.6, -0.3, -0.2, -0.1],
    "extend_forward": [0.0, -0.5, 1.2, 0.8, 0.3, 0.0, 0.0],
    "retract": [0.0, 0.6, -1.0, -0.8, -0.3, 0.0, 0.0],
    "rotate_left": [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.8],
    "rotate_right": [0.0, -0.2, 0.0, -1.0, 0.0, 0.0, -0.8],
    "go_home_pose": [0, -0.8, 1.0, 0.5, 0, -0.5, 0],
}

 
PICK_PLACE_POSES = {
    "HOME": [0.0, -0.8, 1.0, 0.5, 0.0, -0.5, 0.0],
    "ABOVE_PICK": [0.6, 0.0, 0.6, 0.2, 0.0, 0.0, 0.0],
    "GRASP_HEIGHT": [0.6, 0.0, 0.1, 0.2, 0.0, 0.0, 0.0],
    "ABOVE_PLACE": [0.6, 0.4, 0.6, 0.2, 0.0, 0.0, 0.0],
}

STEP = 0.12

def map_gesture_to_task(gesture_id):
    return GESTURE_TASK_MAP.get(gesture_id, GESTURE_TASK_MAP["default"])

def pose_reached(iiwa, target_joints, tol=0.01):
    """Check if all 7 joints have reached their target positions within tolerance."""
    for j in range(7):
        joint_pos = p.getJointState(iiwa, j)[0]
        if abs(joint_pos - target_joints[j]) > tol:
            return False
    return True

def map_task_to_joints(task, iiwa):
    """
    Returns joint targets for the given task. For PICK_PLACE sequence, 
    holds each pose until reached before advancing.
    """
    global TASK_IN_PROGRESS, TASK_SEQUENCE_STEP

    if TASK_IN_PROGRESS == "PICK_PLACE":
        step_index = TASK_SEQUENCE_STEP // TASK_DURATION_FRAMES

        TARGET_POSE = None
        if step_index == 0:
            print("Seq 0: Go Home")
            TARGET_POSE = PICK_PLACE_POSES["HOME"]
        elif step_index == 1:
            print("Seq 1: Move Above Pick")
            TARGET_POSE = PICK_PLACE_POSES["ABOVE_PICK"]
        elif step_index == 2:
            print("Seq 2: Move Down to Grasp")
            TARGET_POSE = PICK_PLACE_POSES["GRASP_HEIGHT"]
        elif step_index == 3:
            print("Seq 3: CLOSE GRIPPER")
            TARGET_POSE = PICK_PLACE_POSES["GRASP_HEIGHT"]
        elif step_index == 4:
            print("Seq 4: Lift Object")
            TARGET_POSE = PICK_PLACE_POSES["ABOVE_PICK"]
        elif step_index == 5:
            print("Seq 5: Move Above Place")
            TARGET_POSE = PICK_PLACE_POSES["ABOVE_PLACE"]
        elif step_index == 6:
            print("Seq 6: OPEN GRIPPER")
            TARGET_POSE = PICK_PLACE_POSES["ABOVE_PLACE"]
        else:
            print("--- PICK_PLACE Sequence Complete ---")
            TASK_IN_PROGRESS = None
            TASK_SEQUENCE_STEP = 0
            return PICK_PLACE_POSES["HOME"]

        if pose_reached(iiwa, TARGET_POSE):
            TASK_SEQUENCE_STEP += TASK_DURATION_FRAMES
        return TARGET_POSE

    elif task == "perform_pick_and_place":
        print("--- Initiating Pick and Place Sequence ---")
        TASK_IN_PROGRESS = "PICK_PLACE"
        TASK_SEQUENCE_STEP = 0
        return map_task_to_joints(task, iiwa)

    else:
        return IIWA_TASK_MAP.get(task, IIWA_TASK_MAP["rest"])

def run_robot_realtime(
        encoder,
        head,
        X_stream,
        y_stream,
        prototype_dict,
        latent_mean,
        latent_std,
        device="cpu",
        step_delay=0.04):

    print("X_stream size: ", X_stream.shape)

    encoder.to(device)
    head.to(device)
    encoder.eval()
    head.eval()

    latent_mean_t = torch.tensor(latent_mean, dtype=torch.float32).to(device)
    latent_std_t  = torch.tensor(latent_std, dtype=torch.float32).to(device)

    connect_gui()
    load_ret = load_kuka()
    if isinstance(load_ret, tuple) or isinstance(load_ret, list):
        if len(load_ret) == 2:
            robot_id, second = load_ret
            EE = None
            JOINT_INDICES = None
            # decide whether second is EE or joint list
            if isinstance(second, (list, tuple, np.ndarray)):
                JOINT_INDICES = list(second)
            elif isinstance(second, int):
                EE = int(second)
            else:
                try:
                    EE = int(second)
                except Exception:
                    JOINT_INDICES = None
        elif len(load_ret) >= 3:
            robot_id = load_ret[0]
            EE = load_ret[1]
            JOINT_INDICES = list(load_ret[2])
        else:
            robot_id = load_ret[0]
            EE = None
            JOINT_INDICES = None
    else:
        robot_id = load_ret
        EE = None
        JOINT_INDICES = None

    if JOINT_INDICES is None:
        JOINT_INDICES = list(range(p.getNumJoints(robot_id)))

    if 'EE' not in locals() or EE is None:
        EE = None
        num_j = p.getNumJoints(robot_id)
        for idx in range(num_j):
            info = p.getJointInfo(robot_id, idx)
            name = info[12].decode() if isinstance(info[12], bytes) else str(info[12])
            if 'ee' in name.lower() or 'end' in name.lower() or 'tool' in name.lower():
                EE = idx
                break
        if EE is None:
            EE = num_j - 1  # fallback to last joint index

    print(f"[Robot] Loaded with {len(JOINT_INDICES)} joints. EE link: {EE}")

    targetOri = p.getQuaternionFromEuler([0, 0, 0])

    total = 0
    correct = 0
    num_classes = max(max(prototype_dict.keys()) + 1, 18) if prototype_dict else 18
    conf = np.zeros((num_classes, num_classes), dtype=int)

    from collections import deque
    vote_buf = deque(maxlen=1)

    try:
        for i, frame in enumerate(X_stream):
            tframe = torch.tensor(frame, dtype=torch.float32).unsqueeze(0).to(device)  # (1,20,70)

            with torch.no_grad():
                h_full = encoder(tframe)
                h_flat = h_full.view(1, -1)
                h_norm = (h_flat - latent_mean_t) / latent_std_t
                h_norm_np = h_norm.cpu().numpy().reshape(-1)

            if prototype_dict:
                dists = {int(g): np.linalg.norm(h_norm_np - proto) for g, proto in prototype_dict.items()}
                proto_pred = int(min(dists, key=dists.get))
            else:
                proto_pred = None

            with torch.no_grad():
                logits = head(h_norm)
                head_pred = int(torch.argmax(logits, dim=1).cpu().item())

            gesture_id = proto_pred if (proto_pred is not None and proto_pred in prototype_dict) else head_pred

            vote_buf.append(gesture_id)
            smoothed_gesture = max(set(vote_buf), key=vote_buf.count)

            true_g = int(y_stream[i])
            total += 1
            if smoothed_gesture == true_g:
                correct += 1

            if true_g >= conf.shape[0] or smoothed_gesture >= conf.shape[1]:
                maxc = max(true_g, smoothed_gesture) + 1
                new_conf = np.zeros((maxc, maxc), dtype=int)
                new_conf[:conf.shape[0], :conf.shape[1]] = conf
                conf = new_conf
            conf[true_g, smoothed_gesture] += 1

            if i % 100 == 0 and i > 0:
                print(f"[Realtime Eval] Frames {i}, running accuracy: {correct/total:.3f}")

            task_name = map_gesture_to_task(smoothed_gesture)
            joint_targets = map_task_to_joints(task_name, robot_id)

            if joint_targets is not None:
                if isinstance(joint_targets, (list, tuple, np.ndarray)) and len(joint_targets) == len(JOINT_INDICES):
                    for j_idx, target in zip(JOINT_INDICES, joint_targets):
                        p.setJointMotorControl2(
                            bodyUniqueId=robot_id,
                            jointIndex=int(j_idx),
                            controlMode=p.POSITION_CONTROL,
                            targetPosition=float(target),
                            force=200
                        )
                elif isinstance(joint_targets, (list, tuple, np.ndarray)) and len(joint_targets) == 7:
                    for j_local, target in enumerate(joint_targets):
                        j_idx = JOINT_INDICES[j_local] if j_local < len(JOINT_INDICES) else j_local
                        p.setJointMotorControl2(
                            bodyUniqueId=robot_id,
                            jointIndex=int(j_idx),
                            controlMode=p.POSITION_CONTROL,
                            targetPosition=float(target),
                            force=200
                        )
                elif isinstance(joint_targets, (list, tuple, np.ndarray)) and len(joint_targets) == 3:
                    x, y, z = joint_targets
                    jointPoses = p.calculateInverseKinematics(robot_id, EE, [float(x), float(y), float(z)], targetOri)
                    for j_local, j_idx in enumerate(JOINT_INDICES):
                        if j_local >= len(jointPoses):
                            break
                        p.setJointMotorControl2(
                            bodyUniqueId=robot_id,
                            jointIndex=int(j_idx),
                            controlMode=p.POSITION_CONTROL,
                            targetPosition=float(jointPoses[j_local]),
                            force=200
                        )
                else:
                    print(f"Warning: unsupported joint_targets shape: {type(joint_targets)} len={len(joint_targets) if hasattr(joint_targets,'__len__') else 'NA'}")

            step()
            time.sleep(step_delay)

    except KeyboardInterrupt:
        print("Realtime loop interrupted by user.")
    except Exception as e:
        print("Exception in realtime loop:", e)

    finally:
        print("finished")
        overall_acc = (correct / total) if total > 0 else 0.0
        print(f"Total frames: {total}, Overall accuracy: {overall_acc:.3f}")
        print("Confusion matrix:\n", conf)
        try:
            if p.isConnected():
                p.disconnect()
        except Exception:
            pass

    return conf

