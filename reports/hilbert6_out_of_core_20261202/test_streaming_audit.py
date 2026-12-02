"""Focused tests for the experiment's ownership, numerical and failure contracts."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from streaming_audit import (
    BlockCache, ResidentWeights, ShardStore, checkpoint_gradient, create_store,
    full_gradient, make_adapters, make_traces, max_adapter_error, predict, updated,
)


class StreamingAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="hilbert6-test-")
        self.addCleanup(self.temporary.cleanup)
        self.store = create_store(Path(self.temporary.name) / "shards", 5, 8, 17)

    def test_roundtrip_and_budget_include_miss_buffer(self):
        reopened = ShardStore.open(self.store.directory)
        cache = BlockCache(reopened, 2 * reopened.shard_bytes)
        x = np.arange(8, dtype=np.float64)
        for index in [0, 1, 0, 2, 3, 4, 0]:
            np.testing.assert_array_equal(cache.matmul(index, x), reopened.read(index) @ x)
            self.assertLessEqual(cache.peak_payload_bytes, cache.budget_bytes)
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.logical_read_bytes, 6 * reopened.shard_bytes)

    def test_dense_scan_thrash_and_reserved_pinned_slot(self):
        lru = BlockCache(self.store, 3 * self.store.shard_bytes)
        pinned = BlockCache(self.store, 3 * self.store.shard_bytes, "pinned")
        for index in list(range(5)) * 3:
            self.assertEqual(lru.touch(index), pinned.touch(index))
        self.assertEqual(lru.hits, 0)
        self.assertEqual(pinned.hits, 4)
        self.assertEqual(pinned.peak_payload_bytes, pinned.budget_bytes)

    def test_invalid_budget_and_indices_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "one complete shard"):
            BlockCache(self.store, self.store.shard_bytes - 1)
        cache = BlockCache(self.store, self.store.shard_bytes)
        for index in (-1, self.store.count):
            with self.subTest(index=index), self.assertRaises(IndexError):
                cache.touch(index)

    def test_truncated_and_corrupt_shards_are_not_returned(self):
        path = self.store.directory / "block-000.bin"
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "byte length"):
            BlockCache(self.store, self.store.shard_bytes).touch(0)
        changed = bytearray(original)
        changed[0] ^= 1
        path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "checksum"):
            BlockCache(self.store, self.store.shard_bytes).touch(0)

    def test_checkpointed_forward_gradients_and_update_match(self):
        rng = np.random.default_rng(42)
        inputs, targets = rng.normal(size=(8, 2)), rng.normal(size=(8, 2))
        adapters = make_adapters(5, 8, 2, rng)
        resident = full_gradient(ResidentWeights(self.store), inputs, targets, adapters)
        cache = BlockCache(self.store, self.store.shard_bytes)
        streamed = checkpoint_gradient(cache, inputs, targets, adapters, chunk=2)
        np.testing.assert_array_equal(resident.output, streamed.output)
        np.testing.assert_allclose(resident.input_gradient, streamed.input_gradient, atol=1e-12)
        self.assertLessEqual(max_adapter_error(resident.gradients, streamed.gradients), 1e-12)
        self.assertLessEqual(max_adapter_error(
            updated(adapters, resident.gradients, 0.03),
            updated(adapters, streamed.gradients, 0.03)), 1e-12)
        self.assertEqual(streamed.recomputed_layers, 5)
        self.assertLessEqual(cache.peak_payload_bytes, self.store.shard_bytes)

    def test_gradient_matches_independent_central_differences(self):
        rng = np.random.default_rng(91)
        inputs, targets = rng.normal(size=(8, 2)), rng.normal(size=(8, 2))
        adapters = make_adapters(5, 8, 2, rng, scale=0.2)
        weights = ResidentWeights(self.store)
        result = full_gradient(weights, inputs, targets, adapters)
        epsilon = 1e-6
        for layer, side, row, column in [(0, 0, 1, 3), (2, 1, 4, 1), (4, 0, 0, 2)]:
            with self.subTest(layer=layer, side=side):
                losses = []
                for sign in (-1, 1):
                    changed = tuple((a.copy(), b.copy()) for a, b in adapters)
                    changed[layer][side][row, column] += sign * epsilon
                    difference = predict(weights, inputs, changed) - targets
                    losses.append(0.5 * np.sum(difference * difference) / inputs.shape[1])
                derivative = (losses[1] - losses[0]) / (2 * epsilon)
                self.assertAlmostEqual(derivative, result.gradients[layer][side][row, column], delta=2e-8)

    def test_equal_histograms_do_not_determine_miss_counts(self):
        traces = make_traces(5, 8, 7)
        dense, clustered = traces["dense_scan"], traces["clustered_equal_hist"]
        np.testing.assert_array_equal(np.bincount(dense), np.bincount(clustered))
        misses = []
        for trace in (dense, clustered):
            cache = BlockCache(self.store, 2 * self.store.shard_bytes)
            for index in trace:
                cache.touch(index)
            misses.append(cache.misses)
        self.assertEqual(misses, [40, 5])

    def test_partial_hot_group_preserves_trace_length(self):
        traces = make_traces(5, 8, 7)
        self.assertEqual(len(traces["hot_then_shift"]), len(traces["dense_scan"]))


if __name__ == "__main__":
    unittest.main()
