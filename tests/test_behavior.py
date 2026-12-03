"""Behavior checks required before reorganizing the production implementation."""

from copy import deepcopy
import json
from pathlib import Path
import random
import unittest

import numpy as np

import generator.config as configuration_runtime
from generator.config import configure
from generator.events.run import completed_rows
from generator.events.run import physical_response
from generator.config import _seed_streams_intersect
from generator.config import validate
from generator.tables.read import HardTables
from generator.tables.read import TableCoverageError
from generator.tables import H_INELASTIC_FIELD
from generator.files import read
from generator.files import save
from generator.tables.read import bind_inputs
from generator.tables.read import read_bundle

from fixtures import ROOT
from fixtures import configuration
from fixtures import inclusive_values
from fixtures import inelastic_value
from fixtures import lookup_snapshot
from fixtures import response_point
from fixtures import table_bundle
from fixtures import temporary_directory


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.previous = configuration_runtime._configuration

    def tearDown(self):
        configure(self.previous)

    def test_shipped_presets_validate(self):
        for path in sorted((ROOT / "configs").glob("confirmed_native_*.json")):
            with self.subTest(preset=path.name):
                config = json.loads(path.read_text())
                self.assertIs(validate(config), config)

    def test_invalid_inputs_are_rejected(self):
        cases = [("schema_version", None, 0), ("collision", "sqrt_s_GeV", -1),
                 ("inputs", "hard_force_positive", 1), ("shower", "histories", 0),
                 ("sampling", "native_seed_stride", 127), ("shower", "rng_index_stride", 0),
                 ("target", "S_perp_mb", 0), ("run", "name", "../outside")]
        for section, key, value in cases:
            with self.subTest(section=section, key=key):
                config = configuration()
                if key is None:
                    config[section] = value
                else:
                    config[section][key] = value
                with self.assertRaises(ValueError):
                    validate(config)

    def test_seed_intersection_matches_explicit_sets(self):
        rng = random.Random(20261203)
        for modulus in (17, 18, 35, 900000000):
            for _ in range(500):
                def stream():
                    return (rng.randrange(0, 2 * modulus), rng.randrange(1, 51), rng.randrange(0, 16), "test")
                first, second = stream(), stream()
                a = {(first[0] + i * first[1]) % modulus for i in range(first[2])}
                b = {(second[0] + i * second[1]) % modulus for i in range(second[2])}
                with self.subTest(modulus=modulus, first=first, second=second):
                    self.assertEqual(_seed_streams_intersect(first, second, modulus), bool(a & b))
                    self.assertEqual(_seed_streams_intersect(second, first, modulus), bool(a & b))


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.previous = configuration_runtime._configuration
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.point = Path(self.temp.name)
        self.config = configuration()
        response_point(self.point, self.config)

    def tearDown(self):
        configure(self.previous)

    def test_signed_cancellation_and_response_normalization(self):
        result = physical_response(self.point, self.config, "draw")
        self.assertEqual(result["values"][:4], [3., 6., 9., 9.])
        self.assertEqual(result["values"][4:27], [0.] * 23)
        self.assertEqual(result["errors"], [0.] * len(result["values"]))
        self.assertEqual(result["stats"]["physical_hadron_records"], 12)

    def test_response_errors_are_normalized(self):
        requests = read(self.point / "REQUESTS.json")
        requests[0]["terms"] = [{"weight": "6", "error": "0.6"}]
        requests[1]["terms"] = [{"weight": "-3", "error": "0.3"}]
        save(self.point / "REQUESTS.json", requests)
        result = physical_response(self.point, self.config, "draw")
        self.assertEqual(result["values"][:3], [3., 6., 9.])
        np.testing.assert_allclose(result["errors"][:3], [.9, 1.8, 2.7], rtol=1e-15, atol=0)

    def test_incomplete_histories_or_fragments_are_rejected(self):
        original = read(self.point / "RESPONSES.json")
        for missing_history in (True, False):
            with self.subTest(missing_history=missing_history):
                data = deepcopy(original)
                if missing_history:
                    data.pop()
                else:
                    data[0]["records"].pop()
                save(self.point / "RESPONSES.json", data)
                with self.assertRaises(ValueError):
                    physical_response(self.point, self.config, "draw")

    def test_unverified_zero_is_rejected(self):
        data = read(self.point / "RESPONSES.json")
        data[0]["records"][0].update(physical=None, kind="FAILED")
        save(self.point / "RESPONSES.json", data)
        with self.assertRaises(ValueError):
            physical_response(self.point, self.config, "draw")


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "events.jsonl"

    def test_only_partial_final_record_is_removed_during_recovery(self):
        complete = b'{"index":0,"key":"a"}\n{"index":1,"key":"b"}\n'
        interrupted = complete + b'{"index":2'
        self.path.write_bytes(interrupted)
        with self.assertRaises(ValueError):
            completed_rows(self.path)
        self.assertEqual(self.path.read_bytes(), interrupted)
        self.assertEqual(set(completed_rows(self.path, recover=True)), {0, 1})
        self.assertEqual(self.path.read_bytes(), complete)
        self.assertEqual(set(completed_rows(self.path)), {0, 1})

    def test_duplicate_or_complete_malformed_record_is_rejected(self):
        for content in (b'{"index":0}\n{"index":0}\n', b'{"index":0}\ninvalid\n'):
            for recover in (False, True):
                with self.subTest(content=content, recover=recover):
                    self.path.write_bytes(content)
                    with self.assertRaises(ValueError):
                        completed_rows(self.path, recover=recover)
                    self.assertEqual(self.path.read_bytes(), content)


class TableTests(unittest.TestCase):
    def setUp(self):
        self.previous = configuration_runtime._configuration
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config = configuration()
        table_bundle(self.directory, self.config)
        self.tables = HardTables(self.directory, self.config)

    def tearDown(self):
        configure(self.previous)

    def test_lookup_matches_known_analytic_functions(self):
        snapshot = lookup_snapshot(self.directory, self.config)
        for row in snapshot["single"]:
            expected = inclusive_values(row["flavor"], *row["coordinates"])
            np.testing.assert_allclose(row["values"], expected, rtol=5e-14, atol=0)
            self.assertEqual(row["errors"], [0., 0., 0.])
        for row in snapshot["geometry"]:
            p, q, _, phi, xh, _ = row["coordinates"]
            np.testing.assert_allclose(row["value"][H_INELASTIC_FIELD],
                                       inelastic_value(p, q, phi, xh), rtol=5e-14, atol=0)

    def test_manifest_validation_and_copy_preserve_lookups(self):
        read_bundle(self.directory, self.config)
        copied = self.directory / "copied"
        bind_inputs(self.directory, copied)
        read_bundle(copied, self.config)
        self.assertEqual(lookup_snapshot(self.directory, self.config), lookup_snapshot(copied, self.config))
        changed = deepcopy(self.config)
        changed["inputs"]["pdf_member"] += 1
        with self.assertRaises(ValueError):
            read_bundle(self.directory, changed)

    def test_outside_table_is_rejected(self):
        with self.assertRaises(TableCoverageError):
            self.tables.lookup("S", 2, (4., .4, .004))

    def test_recorded_lookups_are_preserved(self):
        recording = json.loads((ROOT / "tests" / "python_baseline.json").read_text())
        self.assertEqual(lookup_snapshot(self.directory, self.config), recording["lookups"])


if __name__ == "__main__":
    unittest.main()
