"""Queue/pack plumbing without GPUs: text screening in the result zip, status with no queue, stage list."""
import json
import os
import shutil
import tempfile
import unittest
import zipfile

os.environ["D8_RL_NO_LOCAL"] = "1"

from d8.rl import pack, queue


class TestPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.environ.get("D8_RUNS")
        os.environ["D8_RUNS"] = os.path.join(self.tmp, "runs")
        rd = os.path.join(self.tmp, "runs", "rl", "rubric-s0")
        os.makedirs(rd)
        with open(os.path.join(rd, "summary.json"), "w") as f:
            json.dump({"steps": 200}, f)
        with open(os.path.join(rd, "metrics.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"step": 1, "reward": 0.4}) + "\n")
            f.write(json.dumps({"step": 2, "note": "公司拖欠工资三个月怎么办我该去哪里申请劳动仲裁"}, ensure_ascii=False) + "\n")
        os.makedirs(os.path.join(rd, "telemetry"))
        with open(os.path.join(rd, "telemetry", "x.jsonl"), "w") as f:
            f.write("{}\n")

    def tearDown(self):
        if self.old is None:
            os.environ.pop("D8_RUNS", None)
        else:
            os.environ["D8_RUNS"] = self.old
        shutil.rmtree(self.tmp)

    def test_zip_is_text_free(self):
        self.assertEqual(pack.main([]), 0)
        z = zipfile.ZipFile(os.path.join(self.tmp, "outbox", "d8rl-results.zip"))
        names = z.namelist()
        self.assertIn("runs/rubric-s0/summary.json", names)
        self.assertFalse(any("telemetry" in n for n in names))            # judge records never leave the server
        self.assertNotIn("劳动仲裁", z.read("runs/rubric-s0/metrics.jsonl").decode())
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "outbox", "d8rl-results.zip.sha256")))
        self.assertEqual(pack.main([]), 0)                                   # previous zip kept under a new name
        self.assertEqual(len([n for n in os.listdir(os.path.join(self.tmp, "outbox")) if n.endswith(".zip")]), 2)

    def test_status_without_queue(self):
        self.assertEqual(queue.main(["status"]), 0)
        self.assertEqual(queue.STAGES[0], "preflight")
        self.assertEqual(queue.STAGES[-1], "export")


if __name__ == "__main__":
    unittest.main()
