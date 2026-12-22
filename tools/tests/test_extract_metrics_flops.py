"""Regression tests for preserving measured FLOPs in experiment_metrics.xlsx.

`tools/extract_metrics_to_excel.py` rebuilds the workbook from train logs.
Because the current TEST RESULTS block does not contain a FLOPs field, the
rebuild must carry forward historical `FLOPs(G)` values by row key instead of
clearing them, and must not silently drop rows whose logs are absent.

Run:
    python -m unittest discover -s tools/tests -p 'test_extract_metrics_flops.py' -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

try:
    from openpyxl import Workbook, load_workbook
    import extract_metrics_to_excel as eme
    HAS_DEPS = True
except Exception:
    HAS_DEPS = False

HEADERS = [
    "Tag", "Run", "Experiment", "Dataset", "Recall", "Precision", "OA",
    "F1", "IoU", "Kappa", "Params(M)", "Trainable(M)", "FLOPs(G)", "Mode",
]


def _test_block(flops=None):
    lines = [
        "=== TEST RESULTS ===",
        "Recall=0.9000 | Precision=0.9000 | OA=0.9900 | F1=0.9000 | IoU=0.8000 | Kappa=0.8000",
        "[EFFECTIVE-PARAMS] 1.9555",
        "[TRAINABLE-PARAMS] 1.9931",
        "[MODE] deploy",
    ]
    if flops is not None:
        lines.append(f"[FLOPS] {flops}")
    lines.append("=== END TEST RESULTS ===")
    return "\n".join(lines)


@unittest.skipUnless(HAS_DEPS, "requires openpyxl")
class TestExtractMetricsFlops(unittest.TestCase):
    def _setup_workspace(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        outputs = os.path.join(tmp.name, "outputs")
        docs = os.path.join(tmp.name, "docs")
        os.makedirs(outputs)
        os.makedirs(docs)
        xlsx = os.path.join(docs, "experiment_metrics.xlsx")
        return outputs, docs, xlsx

    def _write_log(self, outputs, rel, block):
        path = os.path.join(outputs, rel, "train_log.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("training...\n" + block + "\n")
        return path

    def _write_old_xlsx(self, xlsx, rows):
        wb = Workbook()
        ws = wb.active
        ws.title = "metrics"
        ws.append(HEADERS)
        for row in rows:
            ws.append(row)
        wb.save(xlsx)
        wb.close()

    def _read_xlsx(self, xlsx):
        wb = load_workbook(xlsx, data_only=True)
        try:
            ws = wb["metrics"]
            return [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()

    def _run_main(self, outputs, docs, xlsx):
        with mock.patch.object(eme, "OUTPUTS", outputs), \
                mock.patch.object(eme, "DOCS", docs), \
                mock.patch.object(eme, "OUT_XLSX", xlsx):
            eme.main()

    def test_rebuild_preserves_old_flops_when_log_has_none(self):
        outputs, docs, xlsx = self._setup_workspace()
        self._write_old_xlsx(xlsx, [[
            "CASA-DualStream", "Run6", "ALL", "LEVIR-CD-256",
            90.0, 90.0, 99.0, 90.0, 80.0, 80.0, 1.9555, 1.9931, 0.9566, "deploy",
        ]])
        self._write_log(outputs, "CASA-DualStream/Run6/ALL/LEVIR-CD-256", _test_block(flops=None))

        self._run_main(outputs, docs, xlsx)

        rows = self._read_xlsx(xlsx)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][3], "LEVIR-CD-256")
        self.assertEqual(rows[1][12], 0.9566)

    def test_current_log_flops_overrides_old_value(self):
        outputs, docs, xlsx = self._setup_workspace()
        self._write_old_xlsx(xlsx, [[
            "CASA-DualStream", "Run6", "ALL", "LEVIR-CD-256",
            90.0, 90.0, 99.0, 90.0, 80.0, 80.0, 1.9555, 1.9931, 9.9999, "deploy",
        ]])
        self._write_log(outputs, "CASA-DualStream/Run6/ALL/LEVIR-CD-256", _test_block(flops=0.9566))

        self._run_main(outputs, docs, xlsx)

        rows = self._read_xlsx(xlsx)
        self.assertEqual(rows[1][12], 0.9566)

    def test_missing_existing_log_aborts_without_overwrite(self):
        outputs, docs, xlsx = self._setup_workspace()
        old_rows = [
            ["CASA-DualStream", "Run6", "ALL", "LEVIR-CD-256",
             90.0, 90.0, 99.0, 90.0, 80.0, 80.0, 1.9555, 1.9931, 0.9566, "deploy"],
            ["CASA-DualStream", "Run5", "ALL", "SYSU-CD-256",
             80.0, 80.0, 90.0, 80.0, 70.0, 70.0, 1.9555, 1.9931, 0.9566, "deploy"],
        ]
        self._write_old_xlsx(xlsx, old_rows)
        self._write_log(outputs, "CASA-DualStream/Run6/ALL/LEVIR-CD-256", _test_block(flops=None))

        with self.assertRaises(SystemExit):
            self._run_main(outputs, docs, xlsx)

        rows = self._read_xlsx(xlsx)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2][1], "Run5")


if __name__ == "__main__":
    unittest.main()
