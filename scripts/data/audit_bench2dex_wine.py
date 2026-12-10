"""只读审核倒酒 HDF5 的模态、动作有效性、返航截断与重复轨迹。"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np


def scalar(file, key):
    value = file[key][()]
    if isinstance(value, bytes):
        return value.decode()
    return value.item() if isinstance(value, np.generic) else value


def trajectory_hash(qpos, actions, steps):
    digest = hashlib.sha256()
    for array in (qpos, actions, steps):
        # NaN 的底层 payload 不参与轨迹身份判断；有效性单独审核。
        normalized = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(normalized).tobytes())
        digest.update(np.isfinite(array).tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    entries = [item for item in manifest["files"] if item["type"] == "file"]
    missing = [item["path"] for item in entries if not (args.data_root / item["path"]).is_file()]
    if missing:
        raise RuntimeError(f"Download incomplete: {len(missing)} files missing")
    rules = []
    for joint in ET.parse(args.urdf).getroot().findall("joint"):
        mimic = joint.find("mimic")
        if mimic is not None:
            rules.append((joint.get("name"), mimic.get("joint"),
                          float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))))
    episodes, groups = [], defaultdict(list)
    for entry in entries:
        if "/replay-generalization/" not in entry["path"]:
            continue
        path = args.data_root / entry["path"]
        with h5py.File(path, "r") as file:
            actions = file["action/commanded"][:]
            qpos = file["robot/qpos"][:]
            steps = file["time/sim_step"][:]
            names = [name.decode() for name in file["robot/joint_names"][:]]
            homing = int(scalar(file, "meta/homing_start_sim_step"))
            finite = np.isfinite(actions).all(1)
            finite_state = np.isfinite(qpos).all(1)
            valid = file["frame_valid"][:] & file["action/action_valid"][:] & finite & finite_state
            before_homing = steps < homing if homing >= 0 else np.ones(len(steps), dtype=bool)
            eligible = valid & before_homing
            identity = trajectory_hash(qpos, actions, steps)
            groups[identity].append(path.name)
            errors = []
            for child, parent, multiplier, offset in rules:
                if child in names and parent in names and eligible.any():
                    error = np.abs(actions[eligible, names.index(child)]
                                   - (actions[eligible, names.index(parent)] * multiplier + offset))
                    errors.append(float(error.max()))
            # 此处只数完整有效的 50 帧窗口，首动作与观测的精确对齐仍需训练适配器核实。
            windows = 0
            if len(eligible) >= 50:
                window_valid_counts = np.convolve(eligible.astype(np.int32),
                                                  np.ones(50, dtype=np.int32), mode="valid")
                windows = int((window_valid_counts == 50).sum())
            row = dict(file=path.name, frames=len(steps), action_dim=actions.shape[1],
                       success=bool(scalar(file, "meta/success")),
                       demo_eligible=bool(scalar(file, "meta/demo_eligible")),
                       collection_mode=scalar(file, "meta/collection_mode"),
                       effective_fps=float(scalar(file, "meta/effective_fps")),
                       homing_start_sim_step=homing, valid_frames_before_homing=int(eligible.sum()),
                       invalid_action_frames=int((~finite).sum()),
                       nonfinite_state_frames=int((~finite_state).sum()),
                       invalid_frames=int((~valid).sum()),
                       homing_and_later_frames=int((~before_homing).sum()),
                       candidate_valid_50_frame_windows=windows,
                       camera_names=list(file["cameras"]),
                       tactile_sites=list(file["robot/tactile/tacmap"]),
                       tactile_shape=list(file["robot/tactile/tacmap/right_thumb_pad"].shape),
                       trajectory_group=identity, max_mimic_target_error_rad=max(errors, default=None))
            if len(row["camera_names"]) != 6 or len(row["tactile_sites"]) != 10 or actions.shape[1] != 48:
                raise ValueError(f"Unexpected observation/action schema: {path.name}")
            episodes.append(row)
    report = dict(repository=manifest["repository"], revision=manifest["revision"],
                  file_count=len(entries), expected_bytes=sum(item["size"] for item in entries),
                  replay_files=len(episodes), total_replay_frames=sum(row["frames"] for row in episodes),
                  unique_replay_trajectory_groups=len(groups), trajectory_groups=dict(groups),
                  success_files=sum(row["success"] for row in episodes),
                  invalid_action_frames=sum(row["invalid_action_frames"] for row in episodes),
                  nonfinite_state_frames=sum(row["nonfinite_state_frames"] for row in episodes),
                  invalid_frames=sum(row["invalid_frames"] for row in episodes),
                  homing_and_later_frames=sum(row["homing_and_later_frames"] for row in episodes),
                  valid_frames_before_homing=sum(row["valid_frames_before_homing"] for row in episodes),
                  candidate_valid_50_frame_windows=sum(row["candidate_valid_50_frame_windows"] for row in episodes),
                  effective_fps_values=sorted({row["effective_fps"] for row in episodes}),
                  max_mimic_target_error_rad=max(row["max_mimic_target_error_rad"] for row in episodes),
                  episodes=episodes,
                  boundary="Static data audit only; not dynamic replay, model training, or approved dataset split.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("trajectory_groups", "episodes")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
