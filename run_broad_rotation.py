"""Replay non-overlapping BROAD windows; no calibration is fitted on the test trials."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from das_agi.rotation_memory import rotor_product


TRIALS = {
    "03_undisturbed_slow_rotation_C": "66b4081d2e29550613e87805bc106425b1c8bf63",
    "07_undisturbed_fast_rotation_B": "3fef8390b83c3e28183de921e24d6d335f00af4c",
}


def errors_deg(output: np.ndarray, target: np.ndarray) -> np.ndarray:
    unit = output / np.linalg.norm(output, axis=-1, keepdims=True)
    return np.rad2deg(2 * np.arccos(np.clip(abs((unit * target).sum(axis=-1)), 0, 1)))


def evaluate(root: Path) -> list[dict]:
    rows = []
    for name, blob in TRIALS.items():
        path = root / f"{name}.hdf5"
        raw = path.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob:
            raise ValueError(f"{path}: wrong BROAD file")
        with h5py.File(path) as f:
            gyro, optical = f["imu_gyr"][()], f["opt_quat"][()]
            dt = 5 / float(f.attrs["sampling_rate"])
        n = len(gyro) // 5
        gyro = gyro[:5*n].reshape(n, 5, 3).mean(1)
        optical = optical[:5*n:5]
        for sec in (2, 10, 30):
            steps = round(sec / dt)
            start = np.arange(0, n - steps, steps)
            end = start + steps
            valid = np.isfinite(optical[start]).all(1) & np.isfinite(optical[end]).all(1)
            s, e = start[valid], end[valid]
            # Optical labels use SciPy, independently of the Clifford multiplication under test.
            r0 = Rotation.from_quat(np.roll(optical[s], -1, axis=1))
            r1 = Rotation.from_quat(np.roll(optical[e], -1, axis=1))
            target = np.roll((r0.inv() * r1).as_quat(), 1, axis=1)
            v = gyro[s[:, None] + np.arange(steps)] * (dt / 2)
            if not np.isfinite(v).all():
                raise ValueError("Gyroscope contains invalid samples in an evaluated window")
            angle = np.linalg.norm(v, axis=-1, keepdims=True)
            rotors = np.concatenate((np.cos(angle), v * np.sinc(angle / np.pi)), axis=-1)
            predictions = {"ordered": rotor_product(rotors, body_frame=True),
                           "reversed": rotor_product(rotors, body_frame=False),
                           "identity": np.broadcast_to([1., 0, 0, 0], target.shape)}
            err = {key: errors_deg(pred, target) for key, pred in predictions.items()}
            rows.append(dict(trial=name, blob=blob, seconds=sec, steps=steps, dt=dt,
                             windows=len(s), excluded=int((~valid).sum()), starts=s.tolist(),
                             median_deg={k: float(np.median(v)) for k, v in err.items()},
                             errors_deg={k: v.tolist() for k, v in err.items()}))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    print(json.dumps(evaluate(parser.parse_args().data_dir), indent=2))
