import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from qs_replay import FluxStage, carry_flux, main, ordered_launches


class Records(dict):
    def __init__(self, total, indices):
        super().__init__((rid, SimpleNamespace(launch_index=index)) for rid, index in indices.items())
        self.total_launches = total


class ReplaySelectionTest(unittest.TestCase):
    @patch("builtins.print")
    @patch("qs_replay.RecordedExecution.from_json")
    @patch("qs_replay.replay")
    def test_selection(self, replay, load, _print):
        load.return_value = Records(2, {"b": 2, "a": 1})
        with TemporaryDirectory() as tmp:
            argv = ["qs_replay.py", "--record-db", "db.json", "--pipeline", "default<O3>", "--out", tmp]
            for flags, expected in [
                ([], ["a", "b"]),
                (["--all-instances"], ["a", "b"]),
                (["--independent"], ["a", "b"]),
                (["--record-id", "b"], ["b"]),
                (["--verify"], [None]),
            ]:
                with self.subTest(flags=flags), patch("sys.argv", argv + flags):
                    replay.reset_mock()
                    main()
                    self.assertEqual([call.args[1] for call in replay.call_args_list], expected)


class LaunchOrderTest(unittest.TestCase):
    def test_interleaved_configurations_and_repeated_hash(self):
        records = Records(3, {"12": 2, "34": 1, "34-1": 3})
        self.assertEqual(ordered_launches(records), ["34", "12", "34-1"])

    def test_rejects_truncated_cycle_or_missing_total(self):
        for total in (3, None):
            with self.subTest(total=total), self.assertRaisesRegex(ValueError, "TotalLaunches"):
                ordered_launches(Records(total, {"12": 1, "12-1": 2}))

    def test_rejects_incomplete_or_ambiguous_order(self):
        for indices in [(1, 3), (1, 1), (None, 2)]:
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                ordered_launches(Records(2, dict(enumerate(indices))))


class CarryFluxTest(unittest.TestCase):
    def test_repeats_restore_their_own_flux_only(self):
        name = "scalar_flux.0.0"
        experiment = MagicMock()
        experiment.recording.epilogue.arrays.__enter__.return_value = {name: np.array([1.])}
        kernel = experiment.load.return_value.__enter__.return_value
        kernel.inputs = {"particles": np.array([100.]), name: np.array([2.])}
        kernel.launch.side_effect = lambda n: SimpleNamespace(memory={name: kernel.inputs[name] + 1})
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            for i in range(2):
                np.savez(Path(tmp) / f"run{i}.npz", **{name: np.array([i + 3.])})
            result = FluxStage(str(out), 2, False, tmp).execute(experiment)
            self.assertEqual(result.errors, [3., 4.])
            np.testing.assert_array_equal(kernel.inputs["particles"], [100.])

    def test_two_cycles_reset_all_repeats_then_resume_carry(self):
        names = ("scalar_flux.0.0", "scalar_flux.1.0")
        with TemporaryDirectory() as tmp:
            previous = None
            for index, (start, expected) in enumerate([(0, 1), (1, 2), (0, 1), (1, 2)]):
                experiment = MagicMock()
                kernel = experiment.load.return_value.__enter__.return_value
                kernel.inputs = {names[0]: np.zeros(1), names[1]: np.array([float(start)])}
                experiment.recording.epilogue.arrays.__enter__.return_value = {
                    names[0]: np.zeros(1), names[1]: np.array([float(expected)])}
                # Replay contributes twice the FP64 increment.
                kernel.launch.side_effect = lambda n: SimpleNamespace(memory={
                    names[0]: np.zeros(1), names[1]: kernel.inputs[names[1]] + 2})
                out = Path(tmp) / str(index)
                out.mkdir()
                result = FluxStage(str(out), 2, False, previous).execute(experiment)
                self.assertEqual(result.starts_cycle, index in (0, 2))
                self.assertEqual(result.errors, [1., 1.])
                previous = str(out)

    def test_rejects_missing_domain(self):
        with self.assertRaisesRegex(ValueError, "names changed"):
            carry_flux({"scalar_flux.0.0": None, "scalar_flux.1.0": None}, {"scalar_flux.0.0": None})
