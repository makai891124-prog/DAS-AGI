"""Bounded-cache and checkpointed-training experiments, not an LLM runtime.

Only NumPy and the standard library are used. Shards are synthetic float64
matrices. Logical file reads are counted; physical SSD traffic is not measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Adapter = tuple[Array, Array]
SCALE = 0.1


@dataclass(frozen=True)
class ShardStore:
    directory: Path
    width: int
    digests: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.digests)

    @property
    def shard_bytes(self) -> int:
        return self.width * self.width * 8

    @classmethod
    def open(cls, directory: Path) -> ShardStore:
        meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != "synthetic-f64-v1":
            raise ValueError("unsupported synthetic shard manifest")
        width, digests = meta.get("width"), meta.get("sha256")
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ValueError("manifest width must be a positive integer")
        if not isinstance(digests, list) or not digests:
            raise ValueError("manifest must contain at least one shard digest")
        if any(not isinstance(d, str) or len(d) != 64
               or any(c not in "0123456789abcdef" for c in d) for d in digests):
            raise ValueError("invalid SHA-256 digest in manifest")
        return cls(directory, width, tuple(digests))

    def read(self, index: int) -> Array:
        if not 0 <= index < self.count:
            raise IndexError(f"shard index {index} outside [0, {self.count})")
        path = self.directory / f"block-{index:03d}.bin"
        if path.stat().st_size != self.shard_bytes:
            raise ValueError(f"wrong byte length for shard {index}")
        matrix = np.empty((self.width, self.width), dtype="<f8")
        buffer = memoryview(matrix).cast("B")
        with path.open("rb") as handle:
            if handle.readinto(buffer) != self.shard_bytes or handle.read(1):
                raise ValueError(f"short or changing shard {index}")
        if hashlib.sha256(buffer).hexdigest() != self.digests[index]:
            raise ValueError(f"checksum mismatch for shard {index}")
        matrix.flags.writeable = False
        return matrix


def create_store(directory: Path, count: int, width: int, seed: int) -> ShardStore:
    if count <= 0 or width <= 0:
        raise ValueError("count and width must be positive")
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    digests = []
    for index in range(count):
        matrix = np.asarray(rng.standard_normal((width, width)) / math.sqrt(width), dtype="<f8")
        buffer = memoryview(matrix).cast("B")
        with (directory / f"block-{index:03d}.bin").open("xb") as handle:
            handle.write(buffer)
        digests.append(hashlib.sha256(buffer).hexdigest())
    manifest = {"format": "synthetic-f64-v1", "width": width, "sha256": digests}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ShardStore.open(directory)


class Weights(Protocol):
    count: int
    width: int

    def matmul(self, index: int, value: Array, *, transpose: bool = False) -> Array: ...


class ResidentWeights:
    def __init__(self, store: ShardStore):
        self.count, self.width = store.count, store.width
        self.matrices = tuple(store.read(i) for i in range(store.count))

    def matmul(self, index: int, value: Array, *, transpose: bool = False) -> Array:
        matrix = self.matrices[index]
        return (matrix.T if transpose else matrix) @ value


class BlockCache:
    """Single-threaded, synchronous cache; weight arrays never leave its API.

    Evict BEFORE allocating a miss. Pinned policy reserves one slot for streaming
    and pins the first slots-1 blocks, without looking at the evaluation trace.
    The payload bound excludes array headers, outputs, BLAS and OS page caches.
    """

    def __init__(self, store: ShardStore, budget_bytes: int,
                 policy: Literal["lru", "pinned"] = "lru"):
        if budget_bytes < store.shard_bytes:
            raise ValueError("budget cannot hold one complete shard")
        if policy not in ("lru", "pinned"):
            raise ValueError(f"unknown cache policy: {policy}")
        self.store = store
        self.count, self.width = store.count, store.width
        self.slots = min(budget_bytes // store.shard_bytes, store.count)
        self.budget_bytes = budget_bytes
        self.pinned = frozenset(range(self.slots - 1)) if policy == "pinned" else frozenset()
        self._cache: OrderedDict[int, Array] = OrderedDict()
        self.hits = self.misses = self.logical_read_bytes = self.peak_payload_bytes = 0

    def _get(self, index: int) -> Array:
        if not 0 <= index < self.count:
            raise IndexError(f"shard index {index} outside [0, {self.count})")
        if index in self._cache:
            self.hits += 1
            self._cache.move_to_end(index)
            return self._cache[index]
        if len(self._cache) == self.slots:
            victim = next(key for key in self._cache if key not in self.pinned)
            del self._cache[victim]
        in_flight_payload = (len(self._cache) + 1) * self.store.shard_bytes
        self.peak_payload_bytes = max(self.peak_payload_bytes, in_flight_payload)
        matrix = self.store.read(index)
        self.misses += 1
        self.logical_read_bytes += self.store.shard_bytes
        self._cache[index] = matrix
        return matrix

    def touch(self, index: int) -> float:
        matrix = self._get(index)
        return float(matrix[0, 0] + matrix[-1, -1])

    def matmul(self, index: int, value: Array, *, transpose: bool = False) -> Array:
        matrix = self._get(index)
        return (matrix.T if transpose else matrix) @ value

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "accesses": total, "hits": self.hits, "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
            "logical_read_bytes": self.logical_read_bytes,
            "budget_bytes": self.budget_bytes, "peak_payload_bytes": self.peak_payload_bytes,
        }


def forward_step(weights: Weights, index: int, state: Array, adapter: Adapter) -> Array:
    a, b = adapter
    return np.tanh(state + SCALE * (weights.matmul(index, state) + b @ (a @ state)))


def predict(weights: Weights, inputs: Array, adapters: tuple[Adapter, ...]) -> Array:
    state = inputs
    for index in range(weights.count):
        state = forward_step(weights, index, state, adapters[index])
    return state


def backward_step(weights: Weights, index: int, before: Array, after: Array,
                  upstream: Array, adapter: Adapter) -> tuple[Array, Adapter]:
    a, b = adapter
    delta = upstream * (1.0 - after * after)
    bt_delta = b.T @ delta
    da = SCALE * (bt_delta @ before.T)
    db = SCALE * (delta @ (a @ before).T)
    previous = delta + SCALE * (weights.matmul(index, delta, transpose=True) + a.T @ bt_delta)
    return previous, (da, db)


@dataclass
class GradientResult:
    loss: float
    output: Array
    gradients: tuple[Adapter, ...]
    input_gradient: Array
    activation_slots: int
    recomputed_layers: int


def full_gradient(weights: Weights, inputs: Array, targets: Array,
                  adapters: tuple[Adapter, ...]) -> GradientResult:
    states = [inputs]
    for index in range(weights.count):
        states.append(forward_step(weights, index, states[-1], adapters[index]))
    residual = states[-1] - targets
    loss = float(0.5 * np.sum(residual * residual) / inputs.shape[1])
    upstream = residual / inputs.shape[1]
    gradients = [(np.zeros_like(a), np.zeros_like(b)) for a, b in adapters]
    for index in reversed(range(weights.count)):
        upstream, gradients[index] = backward_step(
            weights, index, states[index], states[index + 1], upstream, adapters[index])
    return GradientResult(loss, states[-1], tuple(gradients), upstream, len(states), 0)


def checkpoint_gradient(weights: Weights, inputs: Array, targets: Array,
                        adapters: tuple[Adapter, ...], chunk: int) -> GradientResult:
    if chunk <= 0:
        raise ValueError("checkpoint chunk must be positive")
    checkpoints = {0: inputs}
    state = inputs
    for index in range(weights.count):
        state = forward_step(weights, index, state, adapters[index])
        if (index + 1) % chunk == 0 or index + 1 == weights.count:
            checkpoints[index + 1] = state
    output = state
    residual = output - targets
    loss = float(0.5 * np.sum(residual * residual) / inputs.shape[1])
    upstream = residual / inputs.shape[1]
    gradients = [(np.zeros_like(a), np.zeros_like(b)) for a, b in adapters]
    boundaries = sorted(checkpoints)
    peak_slots = len(checkpoints)
    for start, stop in reversed(list(zip(boundaries[:-1], boundaries[1:]))):
        local = [checkpoints[start]]
        for index in range(start, stop):
            local.append(forward_step(weights, index, local[-1], adapters[index]))
        peak_slots = max(peak_slots, len(checkpoints) + len(local) - 1)
        for index in reversed(range(start, stop)):
            upstream, gradients[index] = backward_step(
                weights, index, local[index - start], local[index - start + 1],
                upstream, adapters[index])
        del local
    return GradientResult(loss, output, tuple(gradients), upstream, peak_slots, weights.count)


def updated(adapters: tuple[Adapter, ...], gradients: tuple[Adapter, ...],
            rate: float) -> tuple[Adapter, ...]:
    return tuple((a - rate * da, b - rate * db) for (a, b), (da, db) in zip(adapters, gradients))


def max_adapter_error(left: tuple[Adapter, ...], right: tuple[Adapter, ...]) -> float:
    return max(float(np.max(np.abs(x - y)))
               for pair_left, pair_right in zip(left, right) for x, y in zip(pair_left, pair_right))


def make_adapters(count: int, width: int, rank: int, rng: np.random.Generator,
                  scale: float = 0.05) -> tuple[Adapter, ...]:
    return tuple((rng.normal(0, scale, (rank, width)), rng.normal(0, scale, (width, rank)))
                 for _ in range(count))


def make_traces(count: int, repetitions: int, seed: int) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    dense = list(range(count)) * repetitions
    shuffled = [int(i) for i in rng.permutation(dense)]
    clustered = [i for i in range(count) for _ in range(repetitions)]
    drift = [int(i) for start in range(0, count, 4)
             for i in rng.choice(np.arange(start, min(start + 4, count)),
                                 min(4, count - start) * repetitions)]
    return {"dense_scan": dense, "clustered_equal_hist": clustered,
            "shuffled_equal_hist": shuffled, "hot_then_shift": drift}


def run_trace(store: ShardStore, trace: list[int], policy: Literal["lru", "pinned"],
              slots: int, fingerprints: list[float]) -> dict:
    cache = BlockCache(store, slots * store.shard_bytes, policy)
    values, latencies = [], []
    for index in trace:
        before = time.perf_counter_ns()
        values.append(cache.touch(index))
        latencies.append((time.perf_counter_ns() - before) / 1e6)
    checksum = math.fsum(values)
    expected = math.fsum(fingerprints[index] for index in trace)
    if not math.isclose(checksum, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError("cache changed a shard value")
    if cache.peak_payload_bytes > cache.budget_bytes:
        raise AssertionError("cache payload exceeded its admission budget")
    return {
        "policy": policy, **cache.stats(), "checksum": checksum, "value_parity": True,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)), "access_latency_ms": latencies,
    }


def training_audit(store: ShardStore, seed: int) -> dict:
    rng = np.random.default_rng(seed + 1000)
    inputs = rng.normal(0, 0.3, (store.width, 4))
    initial = make_adapters(store.count, store.width, 4, rng)
    teacher = make_adapters(store.count, store.width, 4, rng, scale=0.15)
    resident = ResidentWeights(store)
    targets = predict(resident, inputs, teacher)
    baseline = initial
    references = []
    baseline_start = time.perf_counter()
    for _ in range(3):
        result = full_gradient(resident, inputs, targets, baseline)
        baseline = updated(baseline, result.gradients, 0.03)
        references.append((result, baseline))
    baseline_seconds = time.perf_counter() - baseline_start
    final_prediction = predict(resident, inputs, baseline)
    final_loss = float(0.5 * np.sum((final_prediction - targets) ** 2) / inputs.shape[1])
    del resident

    cache = BlockCache(store, 4 * store.shard_bytes)
    adapters = initial
    forward_error = gradient_error = update_error = input_gradient_error = 0.0
    checkpoint_slots = 0
    streamed_start = time.perf_counter()
    for reference, next_reference in references:
        actual = checkpoint_gradient(cache, inputs, targets, adapters, chunk=4)
        forward_error = max(forward_error, float(np.max(np.abs(actual.output - reference.output))))
        gradient_error = max(gradient_error, max_adapter_error(actual.gradients, reference.gradients))
        input_gradient_error = max(
            input_gradient_error, float(np.max(np.abs(actual.input_gradient - reference.input_gradient))))
        np.testing.assert_allclose(actual.loss, reference.loss, atol=1e-12, rtol=1e-12)
        adapters = updated(adapters, actual.gradients, 0.03)
        update_error = max(update_error, max_adapter_error(adapters, next_reference))
        checkpoint_slots = max(checkpoint_slots, actual.activation_slots)
    streamed_seconds = time.perf_counter() - streamed_start
    if max(forward_error, gradient_error, update_error, input_gradient_error) > 1e-12:
        raise AssertionError("streamed training disagrees with resident reference")
    if cache.peak_payload_bytes > cache.budget_bytes:
        raise AssertionError("training cache exceeded its payload budget")
    return {
        "seed": seed, "steps": 3, "rank": 4, "batch": 4, "chunk": 4,
        "learning_rate": 0.03, "forward_max_abs_error": forward_error,
        "gradient_max_abs_error": gradient_error, "update_max_abs_error": update_error,
        "input_gradient_max_abs_error": input_gradient_error,
        "initial_training_loss": references[0][0].loss, "final_training_loss": final_loss,
        "resident_activation_slots": references[0][0].activation_slots,
        "checkpoint_activation_slots": checkpoint_slots,
        "activation_bytes_per_slot": inputs.nbytes,
        "resident_base_payload_bytes": store.count * store.shard_bytes,
        "resident_layer_matmuls_per_step": 2 * store.count,
        "checkpoint_layer_matmuls_per_step": 3 * store.count,
        "resident_training_seconds": baseline_seconds,
        "streamed_training_seconds": streamed_seconds, "cache": cache.stats(),
    }


def gaussian_moment_audit() -> dict:
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    grids = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    weight_grids = np.meshgrid(weights, weights, weights, indexing="ij")
    rho, temperature = 2.0, 3.0
    velocity = np.array([1.0, 0.0, 0.0])
    v = velocity + math.sqrt(2 * temperature) * np.stack(grids, axis=-1).reshape(-1, 3)
    measure = rho * np.prod(np.stack(weight_grids, axis=-1), axis=-1).reshape(-1) / math.pi ** 1.5
    mass = float(measure.sum())
    momentum = measure @ v
    second = float(measure @ np.sum(v * v, axis=1))
    recovered_u = momentum / mass
    recovered_t = (second / mass - float(recovered_u @ recovered_u)) / 3
    np.testing.assert_allclose([mass, *momentum, recovered_t], [2, 2, 0, 0, 3], atol=1e-12)
    return {
        "method": "8-point tensor Gauss-Hermite quadrature in d=3",
        "rho": rho, "u": velocity.tolist(), "temperature": temperature,
        "mass_integral": mass, "momentum_integral": momentum.tolist(),
        "energy_integral": second / 2,
        "v1_temperature_expression": (second - 3 * mass) / 3,
        "corrected_velocity": recovered_u.tolist(), "corrected_temperature": recovered_t,
    }


def resource_examples() -> dict:
    return {
        "weight_budgets": [
            {"parameters_billion": p, "q4_GiB": p * 1e9 * 0.5 / 2**30,
             "fp16_GiB": p * 1e9 * 2 / 2**30, "adam16_bytes_GiB": p * 1e9 * 16 / 2**30}
            for p in (3, 8, 14, 70)
        ],
        "kv_example_bytes": 2 * 32 * 1 * 4096 * 8 * 128 * 2,
        "io_example": {"required_weights_GiB": 14, "resident_capacity_GiB": 6,
                       "assumed_io_GiB_per_second": 2, "minimum_seconds_per_token": 4},
        "stability_examples": [
            {"L": factor, "eta": 1e-4, "horizon": 1000,
             "bound": 1e-4 * sum(factor**j for j in range(1000))}
            for factor in (0.99, 1.0, 1.01)
        ],
    }


def run(output: Path) -> None:
    traces, training = [], []
    seeds = (17, 23, 41)
    with tempfile.TemporaryDirectory(prefix="hilbert6-synthetic-") as temporary:
        for seed in seeds:
            directory = Path(temporary) / f"seed-{seed}"
            store = create_store(directory, count=12, width=256, seed=seed)
            fingerprints = []
            for index in range(store.count):
                matrix = store.read(index)
                fingerprints.append(float(matrix[0, 0] + matrix[-1, -1]))
            del matrix
            for name, trace in make_traces(store.count, 24, seed).items():
                for policy in ("lru", "pinned"):
                    traces.append({"seed": seed, "trace": name,
                                   **run_trace(store, trace, policy, 4, fingerprints)})
            training.append(training_audit(store, seed))
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             check=True, capture_output=True, text=True).stdout.strip()
        physical_memory = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"], check=True, capture_output=True, text=True).stdout)
    else:
        cpu, physical_memory = platform.machine(), None
    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "cpu": cpu, "physical_memory_bytes": physical_memory,
            "system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__,
            "free_disk_bytes_at_finish": shutil.disk_usage(output.parent).free,
            "thread_environment": {key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        },
        "protocol": {
            "seeds": seeds, "shards": 12, "width": 256, "dtype": "<f8",
            "shard_bytes": 256 * 256 * 8, "weight_payload_bytes": 12 * 256 * 256 * 8,
            "cache_slots": 4, "accesses_per_trace": 288, "hash_verified_on_each_miss": True,
            "cache_scope": "owned weight array payload, including synchronous miss allocation",
            "io_scope": "logical file bytes; OS page cache is warm/uncontrolled, not cold SSD",
            "latency_scope": "Python cache lookup + full shard read/hash on miss + scalar touch",
            "training_scope": "synthetic residual tanh network; no LLM, GPU or quantized training",
            "resident_training_timing": "three gradient/SGD steps after all base weights are loaded",
            "streamed_training_timing": "three checkpointed gradient/SGD steps including reads/hashes",
            "policy_order": ["lru", "pinned"], "purged_os_caches": False,
        },
        "traces": traces, "training": training,
        "gaussian_moments": gaussian_moment_audit(), "analytic_examples": resource_examples(),
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "trace_runs": len(traces), "training_seeds": len(training),
        "max_gradient_error": max(t["gradient_max_abs_error"] for t in training),
        "max_cache_payload_MiB": max(t["peak_payload_bytes"] for t in traces) / 2**20,
        "gaussian_corrected_temperature": result["gaussian_moments"]["corrected_temperature"],
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    run(args.output)
