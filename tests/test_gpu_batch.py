import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from scripts import gpu_batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.manifest = self.directory / "jobs.json"

    def write_jobs(self, jobs):
        self.manifest.write_text(json.dumps(jobs), encoding="utf-8")

    def test_example(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "gpu_jobs.json"
        jobs = gpu_batch.load_jobs(example)
        self.assertEqual({job.kind for job in jobs}, {"sweep", "point"})
        self.assertTrue(any("--step" in job.args for job in jobs))

    def test_invalid_manifest(self):
        cases = (
            ([], "nonempty JSON list"),
            ([{"name": "../escape", "kind": "sweep"}], "name must"),
            ([{"name": "job", "kind": "sweep"}, {"name": "JOB", "kind": "sweep"}], "duplicate job"),
            ([{"name": "job", "kind": "point", "nu": True}], "JSON number"),
            ([{"name": "job", "kind": "point", "nu": float("inf")}], "finite number"),
            ([{"name": "job", "kind": "sweep", "nu": 0}], "sweep fillings"),
            ([{"name": "job", "kind": "sweep", "args": "--step 0.1"}], "list of strings"),
            ([{"name": "job", "kind": "sweep", "args": ["--step"]}], "requires a value"),
            ([{"name": "job", "kind": "sweep", "args": ["--dir=elsewhere"]}], "unsupported sweep option"),
            ([{"name": "job", "kind": "sweep", "args": ["--di", "elsewhere"]}], "unsupported sweep option"),
            ([{"name": "job", "kind": "point", "nu": 0, "args": ["--out", "other"]}], "unsupported point option"),
            ([{"name": "job", "kind": "sweep", "env": {"IPT_U": "nan"}}], "finite number"),
            ([{"name": "job", "kind": "sweep", "env": {"CUDA_VISIBLE_DEVICES": "1"}}], "unsupported model"),
        )
        for jobs, message in cases:
            with self.subTest(jobs=jobs):
                self.write_jobs(jobs)
                with self.assertRaisesRegex(ValueError, message):
                    gpu_batch.load_jobs(self.manifest)

    def test_rank_layout(self):
        layout = gpu_batch.rank_layout
        self.assertIsNone(layout(None, None, None, {"SLURM_NTASKS": "4"}))
        self.assertEqual(layout(3, 8, 1, {}), gpu_batch.Rank(3, 8, 1))
        self.assertEqual(
            layout(None, None, None, {"SLURM_PROCID": "5", "SLURM_NTASKS": "8", "SLURM_LOCALID": "2"}),
            gpu_batch.Rank(5, 8, 2),
        )
        self.assertEqual(
            layout(None, None, None, {"RANK": "5", "WORLD_SIZE": "8", "LOCAL_RANK": "1"}),
            gpu_batch.Rank(5, 8, 1),
        )
        with self.assertRaisesRegex(ValueError, "supplied together"):
            layout(0, None, None, {})
        with self.assertRaisesRegex(ValueError, "within world size"):
            layout(4, 4, 1, {})
        with self.assertRaisesRegex(ValueError, "must both be set"):
            layout(None, None, None, {"RANK": "0"})

    def test_devices_use_visible_ordinals(self):
        select = gpu_batch.select_devices
        rank = gpu_batch.Rank(6, 8, 2)
        self.assertEqual(select(3, None, None, {"CUDA_VISIBLE_DEVICES": "3,7,4"}), (0, 1, 2))
        self.assertEqual(select(3, None, "2,0", {}), (2, 0))
        self.assertEqual(select(3, rank, None, {}), (2,))
        self.assertEqual(select(1, rank, None, {"CUDA_VISIBLE_DEVICES": "GPU-id"}), (0,))
        with self.assertRaisesRegex(ValueError, "between 0 and 0"):
            select(1, rank, None, {})
        with self.assertRaisesRegex(ValueError, "unique"):
            select(3, None, "1,1", {})
        with self.assertRaisesRegex(ValueError, "only for local runs"):
            select(3, rank, "0", {})

    def test_local_workers_run_on_distinct_devices_concurrently(self):
        jobs = [gpu_batch.Job(name, "point", 0.0, (), {}) for name in ("first", "second")]
        both_running = Barrier(2)

        def run_job(job, root, device):
            both_running.wait(timeout=3)
            return True

        with patch.object(gpu_batch, "run_job", side_effect=run_job) as run:
            self.assertEqual(gpu_batch.run_jobs(jobs, self.directory, (0, 2)), 0)
        self.assertCountEqual([call.args[0] for call in run.call_args_list], jobs)
        self.assertCountEqual([call.args[2] for call in run.call_args_list], [0, 2])

    def test_integration_shards_jobs_and_preserves_results_on_relaunch(self):
        self.write_jobs([
            {"name": "other-rank", "kind": "point", "nu": 0},
            {"name": "reverse", "kind": "sweep", "args": ["--start", "0.4", "--stop=0", "--step", "-0.2"],
             "env": {"IPT_TERMS": "lmf", "IPT_U": 42}},
            {"name": "also-other-rank", "kind": "point", "nu": 1},
            {"name": "point", "kind": "point", "nu": -1e-7},
            {"name": "other-rank-again", "kind": "point", "nu": 2},
            {"name": "fails", "kind": "point", "nu": 0.2},
        ])
        solver = self.directory / "simulate_gpu.py"
        solver.write_text(
            """
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
device, kind = args[1:3]
if kind == "point":
    assert args[4] == "--out"
    path = Path(args[5])
    assert not path.exists()
else:
    assert args[3] == "--dir"
    path = Path(args[4])
    path.mkdir()
    path /= "mock.npz"
path.write_text(json.dumps({
    "args": args, "device": device, "terms": os.environ.get("IPT_TERMS"),
    "u": os.environ.get("IPT_U"),
}))
print("solver output")
sys.exit(3 if path.parent.name == "fails" else 0)
""",
            encoding="utf-8",
        )
        outputs = self.directory / "outputs"
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(gpu_batch, "SOLVER", solver),
            patch.object(gpu_batch, "cuda_device_count", return_value=1),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7", "IPT_TERMS": ""}, clear=True),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            command = [
                str(self.manifest), "--output-root", str(outputs),
                "--rank", "1", "--world-size", "2", "--local-rank", "1",
            ]
            self.assertEqual(gpu_batch.main(command), 1)
            self.assertEqual(gpu_batch.main(command), 1)
        self.assertEqual(sorted(path.name for path in outputs.iterdir()), ["fails", "point", "reverse"])
        sweep = json.loads((outputs / "reverse" / "sweep" / "mock.npz").read_text())
        self.assertEqual(sweep["args"][5:], ["--start", "0.4", "--stop=0", "--step", "-0.2"])
        self.assertEqual((sweep["device"], sweep["terms"], sweep["u"]), ("0", "lmf", "42"))
        point = json.loads((outputs / "point" / "point.npz").read_text())
        self.assertEqual((point["args"][3], point["terms"], point["u"]), ("-0.0000001", "", None))
        self.assertEqual((outputs / "reverse" / "job.log").read_text(), "solver output\n")
        self.assertIn("2/3 jobs completed", stdout.getvalue())
        self.assertIn("solver exited with status 3", stderr.getvalue())
        self.assertEqual(stderr.getvalue().count("output already exists"), 3)


if __name__ == "__main__":
    unittest.main()
