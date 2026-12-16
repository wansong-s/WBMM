"""Selection, matched baselines, device accounting and adapter checks."""

import io
import os
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import benchmark_end_to_end as net
from . import benchmark_wbmm as op
from .common import record_ratios, result_text
from .execution import measure
from .operators import check, depthwise


def network_rows(cli):
    args = net.parse_args(cli.split())
    return [row for case in net.cases(args) for _, row in net._rows(args, case)]


class TestChoices(unittest.TestCase):
    def test_no_duplicate_dw(self):
        a = op.parse_args(
            (
                "--feature-sizes 14 28x42 28×42 --batch-sizes 1 8 "
                "--window-sizes 7x7 14 14 --dw-kernels 5 13x13 5 --execution both"
            ).split()
        )
        groups = list(op.groups(a))
        self.assertEqual(len(groups), 4)
        for rows in groups:
            self.assertEqual(len(rows), 8)
            for mode in ("eager", "graph"):
                self.assertEqual(
                    [(r["operator"], r["window"], r["dw_kernel"]) for r in rows if r["execution"] == mode],
                    [("dw", "", 5), ("dw", "", 13), ("wbmm", 7, ""), ("wbmm", 14, "")],
                )

    def test_shape_rules_and_cpu(self):
        args = op.parse_args("--window-size 14 --feature-sizes 7 17x31 --dw-kernels 5 --no-pad".split())
        self.assertTrue(
            all(
                r["status"] == ("planned" if r["operator"] == "dw" else "skipped_shape")
                for rows in op.groups(args)
                for r in rows
            )
        )
        args = op.parse_args(
            "--methods all --execution eager --batch-sizes 1 --window-size 14 --feature-sizes 17x31".split()
        )
        rows = next(op.groups(args))
        self.assertEqual([r["operator"] for r in rows], ["dw", "dw", "wbmm"])
        self.assertTrue(rows[-1]["padded"])
        self.assertEqual(rows[-1]["windows_per_channel"], 6)
        args = op.parse_args("--device cpu --methods dw --feature-sizes 17x31".split())
        self.assertEqual({r["operator"] for r in next(op.groups(args))}, {"dw"})
        for module in (op, net):
            for bad in (
                "--device cpu --methods wbmm",
                "--methods nc",
                "--methods cached",
                "--methods wbmm-c",
                "--methods wbmm-nc",
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    module.parse_args(bad.split())
        args = op.parse_args("--methods dw --dw-kernels 3 --window-sizes 7 14 --feature-sizes 13".split())
        self.assertTrue(
            all(r["dw_kernel"] == 3 and not r["window"] for group in op.groups(args) for r in group)
        )

    def test_network_grid(self):
        for task in ("classification", "segmentation", "detection"):
            rows = network_rows(
                f"--task {task} --image-sizes 224 384 512x768 --window-sizes 7 14 "
                "--methods wbmm dw --dw-kernels 5 13 --execution both"
            )
            self.assertEqual(len(rows), 48 if task == "detection" else 24)
            self.assertEqual({(r["height"], r["width"]) for r in rows}, {(224, 224), (384, 384), (512, 768)})
            self.assertEqual(sum(r["operator"] == "dw" for r in rows), len(rows) // 2)
            self.assertEqual(
                {(r["operator"], r["backend"]) for r in rows}, {("wbmm", "triton"), ("dw", "native")}
            )
        rows = network_rows("--task classification --image-size 192 320 --window-size 14")
        self.assertEqual((rows[0]["height"], rows[0]["width"], rows[0]["window"]), (192, 320, 14))
        rows = network_rows(
            "--task classification --model wbmm_p --image-sizes 224 448 "
            "--window-sizes 7 14 --dw-kernels 5 --execution eager"
        )
        self.assertEqual(sum(r["status"] == "skipped_shape" for r in rows), 2)

    def test_invalid(self):
        for cli in ("--dw-kernels 4", "--window-sizes 0", "--window-sizes 7x14", "--methods none"):
            for module in (op, net):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    module.parse_args(cli.split())
        for cli in (
            "--image-sizes 224x",
            "--window-sizes 7 14 --pretrained",
            "--task classification --window-sizes 7 14 --checkpoint dummy.pth",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                net.parse_args(cli.split())

    def test_ratios_and_display(self):
        base = dict(
            operator="dw",
            dw_kernel=5,
            execution="eager",
            scope="logits",
            status="ok",
            fps=100,
            input_copy=False,
            median_ms_batch=10,
            peak_allocated_mib=75,
        )
        baselines = {}
        record_ratios(base, baselines)
        record_ratios(dict(base, dw_kernel=13, status="oom"), baselines)
        row = dict(
            base,
            operator="wbmm",
            fps=125,
            median_ms_batch=8,
            matrix_cache_mib=2.953125,
            capture_peak_allocated_mib=81.625,
        )
        for changed in (dict(execution="graph"), dict(input_copy=True), dict(scope="full")):
            other = dict(row, **changed)
            record_ratios(other, baselines)
            self.assertNotIn("speedup_vs_dw5", other)
        record_ratios(row, baselines)
        self.assertEqual(row["speedup_vs_dw5"], 1.25)
        self.assertNotIn("speedup_vs_dw13", row)
        a = op.parse_args(["--dw-kernels", "5", "13"])
        self.assertIn("peak=75.00 MiB", result_text(row, a))
        self.assertIn("capture=81.62 MiB", result_text(row, a))
        self.assertIn("prepared=2.95 MiB", result_text(row, a))
        a = net.parse_args(["--dw-kernels", "5", "13", "--no-memory"])
        self.assertNotIn("MiB", result_text(row, a))
        self.assertIn("1.250x vs DW5", result_text(row, a))
        self.assertEqual(row["peak_allocated_mib"], 75)

    def test_allocator_counters(self):
        x = SimpleNamespace(device=torch.device("cuda:0"), is_cuda=True, shape=(4,))
        args = SimpleNamespace(warmup=0, benchmark_iters=2, num_runs=1)
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
            patch.object(torch.cuda, "memory_allocated", return_value=20 * 2**20),
            patch.object(torch.cuda, "max_memory_allocated", return_value=24 * 2**20),
            patch("benchmarks.execution._events", return_value=[[2.0]]),
        ):
            stats = measure(None, x, args, events=True)
        reset.assert_called_once_with(x.device)
        self.assertEqual(
            (stats["resident_allocated_mib"], stats["peak_allocated_mib"], stats["extra_peak_mib"]),
            (20, 24, 4),
        )
        self.assertEqual(stats["fps"], 2000)


class TestImplementations(unittest.TestCase):
    @torch.no_grad()
    def test_cpu_operators(self):
        x = torch.randn(2, 3, 17, 19)
        for k in (5, 13):
            conv = depthwise(3, k, 11, x.device, x.dtype)
            y = conv(x)
            patches = torch.nn.functional.unfold(x, k, padding=k // 2).view(2, 3, k * k, -1)
            ref = (patches * conv.weight.reshape(1, 3, k * k, 1)).sum(2).view_as(x)
            torch.testing.assert_close(y, ref)
            check(x, y, conv.weight, k, "fp32", dw=True)
            with self.assertRaises(AssertionError):
                check(x, y + 1, conv.weight, k, "fp32", dw=True)

    @torch.no_grad()
    def test_replace_only_w(self):
        from torch import nn

        from .model_variants import use_backend

        backbone = nn.Module()
        dev = torch.device("cpu")
        w, d = nn.Module(), nn.Module()
        w.dwconv = nn.Module()
        w.dwconv.register_buffer("bias_fused", torch.zeros(4))
        d.dwconv = nn.Conv2d(4, 4, 3, padding=1, groups=4)
        original, untouched = w.dwconv, d.dwconv
        backbone.stages = nn.ModuleList([nn.ModuleList([w, d])])
        backbone.eval()
        with use_backend(backbone, method="dw", device=dev, dw_kernel=13) as desc:
            self.assertEqual(len(desc), 1)
            self.assertEqual(w.dwconv.groups, 4)
            self.assertEqual(w.dwconv.kernel_size, (13, 13))
            self.assertIs(d.dwconv, untouched)
        self.assertIs(w.dwconv, original)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1", "requires real CUDA"
    )
    def test_gpu_classification(self):
        import csv
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            cli = (
                "--check-only --task classification --model wbmm_t --batch-sizes 1 "
                "--window-sizes 14 --image-sizes 224 --execution both --precisions fp16 --tune"
            )
            self.assertEqual(net.main(cli.split() + ["--output-dir", folder]), 0)
            with next(Path(folder).glob("*/fps.csv")).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["execution"] for r in rows], ["eager", "graph"])
            for row in rows:
                self.assertEqual((row["status"], row["backend"]), ("checked", "triton"))
                self.assertIn("14", row["schedule"])
                self.assertGreater(int(row["wbmm_sites"]), 0)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1", "requires real CUDA"
    )
    def test_gpu_sweep(self):
        import csv
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as outdir:
            cli = (
                "--run --batch-sizes 1 --feature-sizes 28 --channels 8 --precisions fp16 "
                "--tune --methods all --window-sizes 7 14 --dw-kernels 5 13 --warmup 1 --iterations 5 --repeats 2"
            )
            self.assertEqual(op.main(cli.split() + ["--output-dir", outdir]), 0)
            with next(Path(outdir).glob("*/results.csv")).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertGreater(float(row["peak_allocated_mib"]), 0)
                if row["execution"] == "graph":
                    self.assertGreater(float(row["capture_peak_allocated_mib"]), 0)
                else:
                    self.assertEqual(row["capture_peak_allocated_mib"], "")
                if row["operator"] != "dw":
                    self.assertGreater(float(row["speedup_vs_dw5"]), 0)
                    self.assertGreater(float(row["speedup_vs_dw13"]), 0)
