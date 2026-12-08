import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ranklab.io import atomic_json
from ranklab.plan import DOMAINS, jobs
from ranklab.report import publish


class Report(unittest.TestCase):
    def test_complete_is_set_after_rendering_full_matrix(self):
        repo=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                Path("scripts").symlink_to(repo/"scripts")
                winners={d:"OneTrans" for d in DOMAINS}
                configs=jobs(winners)
                atomic_json("experiments/validation-selection.json",winners)
                test={"auc":.6,"gauc":.58,"logloss":.4,"rows":20,"gauc_users":2,"gauc_rows":10}
                for c in configs:
                    row={"config":c,"complete":True,"test":test,"data_rows":{"test":20},"best_validation_auc":.55,
                         "history":[{}],"training_seconds":1,"parameters":15,"dense_parameters":10,
                         "rank_trace":{"layers":[{"erank":2.,"ferank":.5}]},"efficiency":{"latency":[{"batch":64,"mode":"eager","p50_ms":1.,"peak_bytes":100}]}}
                    if c["model"]=="Spectral" and c["variant"]!="no-spectrum":
                        policy={"selected":"pool-sdpa","selected_micro":4,"trials":[
                            {"operator":"sequence-gram","micro":4,"status":"failed","steps":1,"error_kind":"spectral_numerics"},
                            {"operator":"pool-sdpa","micro":4,"steps":100,"steps_with_padding":100,"status":"stable",
                             "seconds":10,"rows_per_second":80,"peak_bytes":1000}]}
                        row["operator"]=policy["selected"]
                        row["operator_policy_sha256"]=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
                        atomic_json(f"experiments/operator-policy/{c['domain']}-{c['scale']}.json",policy)
                    atomic_json("experiments/runs/"+c["name"]+".json",row)
                publish(19,configs)
                self.assertTrue(json.loads(Path("experiments/summary.json").read_text())["complete"])
                self.assertEqual(len(list(Path("docs/figures").glob("*.svg"))),4)
                self.assertEqual(len(Path("experiments/results_ledger.csv").read_text().splitlines()),20)
                report=Path("docs/ranking-report.md").read_text()
                self.assertIn("快手等槽结构对照",report)
                self.assertIn("spectral_numerics",report)
            finally:
                os.chdir(repo)
