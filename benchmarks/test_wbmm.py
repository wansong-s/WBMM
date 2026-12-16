"""Run python -m unittest benchmarks.test_wbmm -v from the repo root."""

import os
import unittest
from contextlib import redirect_stderr
from functools import partial
from importlib.util import find_spec
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from . import benchmark_end_to_end as net
from . import benchmark_wbmm as op
from .execution import Execution
from .operators import (
    check,
    expand,
    make_weight,
    pack14,
    position_index,
    reference,
)
from .policy import candidates, prepared_elements, select_schedule


def local_conv(x, table, w):
    """Independent per-window cross-correlation with no BMM indexing."""
    _, c, h, width = x.shape
    out = torch.empty_like(x)
    kernel = table.view(c, 1, 2 * w - 1, 2 * w - 1)
    for i in range(0, h, w):
        for j in range(0, width, w):
            z = x[:, :, i : i + w, j : j + w]
            out[:, :, i : i + w, j : j + w] = F.conv2d(z, kernel, padding=w - 1, groups=c)
    return out


class TestSchedule(unittest.TestCase):
    def test_complete_sweep(self):
        rows = [r for pair in op.groups(op.parse_args([])) for r in pair]
        self.assertEqual(len(rows), 42)
        self.assertEqual(len({(r["window"], r["batch"], r["height"], r["execution"]) for r in rows}), 42)
        self.assertTrue(all(r["status"] == "planned" and r["method"] == "WBMM-Triton" for r in rows))
        self.assertEqual(sum(r["selected_layout"] == "M" for r in rows), 7)
        self.assertEqual(sum(r["selected_layout"] == "P" for r in rows), 10)
        self.assertEqual(len({r["schedule"] for r in rows}), 11)

    def test_schedule_labels(self):
        for side, batch, h, mode, label in [
            (7, 1, 7, "eager", "M/lanes7-mv1-4w"),
            (7, 1, 14, "graph", "M/lanes7-mv2-4w"),
            (7, 1, 28, "eager", "R/lanes7-dot16-2w"),
            (7, 32, 7, "graph", "M/lanes7-dot32-4w"),
            (7, 1, 56, "graph", "M/lanes7-dot64-4w"),
            (7, 128, 56, "graph", "R/lanes7-dot64-4w"),
            (14, 1, 14, "eager", "R/fold14-16x16x32-1w"),
            (14, 1, 14, "graph", "R/fold14-16x16x64-2w"),
            (14, 1, 28, "eager", "R/row14-16x16-2w"),
            (14, 1, 56, "graph", "R/row14-32x16-4w"),
            (14, 32, 14, "graph", "R/stripe14-32-4w"),
            (14, 128, 14, "eager", "P/packed14-64x128-4w"),
            (14, 32, 28, "graph", "P/packed14-64x128-4w"),
            (14, 128, 56, "graph", "P/packed14-64x128-4w"),
        ]:
            with self.subTest(label=label):
                plan = select_schedule((batch, 256, h, h), side, graph=mode == "graph")
                self.assertEqual(plan.label, label)

    def test_fixed_layout_search(self):
        from .tuning import _pick

        for n in (1, 4, 16, 24, 31, 64, 128):
            plan = select_schedule((n, 256, 14, 14), 14)
            options = candidates(plan)
            self.assertEqual(options[0], plan)
            self.assertGreaterEqual(len(options), 2)
            self.assertEqual({p.layout for p in options}, {plan.layout})
            self.assertEqual(_pick({plan: [10, 10, 11], options[1]: [9.9, 9.9, 9.8]}), plan)
            self.assertEqual(_pick({plan: [10, 10, 11], options[1]: [8, 8, 17]}), options[1])
        self.assertEqual(len(candidates(select_schedule((1, 256, 7, 7), 14))), 1)

    def test_observed_sweep(self):
        packed = 0
        for sm in (86, 120):
            for tf32 in (False, True):
                for graph in (False, True):
                    for batch in (1, 32, 128):
                        for h in (14, 28, 56):
                            plan = select_schedule((batch, 256, h, h), 14, sm=sm, graph=graph, tf32=tf32)
                            if plan.layout == "P":
                                self.assertEqual(plan.name, "packed14-64x128-4w")
                                packed += 1
                            if plan.kernel == "row14":
                                self.assertEqual(plan.meta[-1], 16 if sm == 86 else 32)
        self.assertEqual(packed, 40)

    def test_layout_switch_requires_gain(self):
        from .tuning import _pick

        for rows in (2, 4, 5, 8, 9, 16, 17, 32, 63):
            base = select_schedule((rows, 128, 14, 14), 14)
            choices = candidates(base, allow_packed=True)
            self.assertEqual(choices[0], base)
            self.assertEqual(len(choices), len(set(choices)))
            self.assertTrue(all(p.layout == "R" for p in candidates(base, allow_packed=False)))
            alt = next(c for c in choices if c.layout == "P")
            self.assertEqual(_pick({base: [10], alt: [9.6]}), base)
            self.assertEqual(_pick({base: [10], alt: [9.4]}), alt)

    @unittest.skipUnless(find_spec("triton"), "Triton package required")
    def test_trial_allocations(self):
        import weakref

        from . import fused_triton as ft

        # Isolate allocation accounting from device compilation and timing.
        x = torch.zeros(1, 3, 28, 28)
        r = torch.randn(3, 729)
        for limit, desired in ((0, "R"), (1, "R"), (1, "P")):
            budget = ft.MatrixBudget(limit)
            op = ft.PreparedWBMM(r, 14, tune=True, budget=budget)
            trials = []

            def select(plan, x, resolve, bias, graph, launch_for, *, allow_packed):
                self.assertEqual(allow_packed, limit != 0)
                self.assertIs(resolve("R"), r)
                if allow_packed:
                    trials.append(weakref.ref(resolve("P")))
                return next(p for p in candidates(plan, allow_packed=allow_packed) if p.layout == desired)

            with (
                patch.object(ft, "_validate"),
                patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
                patch.object(ft, "launch_for"),
                patch("benchmarks.tuning.tune14", select),
            ):
                op._bind(x, False, False)
                op._bind(x, True, False)
            self.assertEqual(budget.used, 3 * 6048 * 4 if desired == "P" else 0)
            if desired == "R":
                self.assertIsNone(op.matrix)
                self.assertTrue(all(t() is None for t in trials))
            else:
                self.assertTrue(all(t() is op.matrix for t in trials))

    @unittest.skipUnless(find_spec("triton"), "Triton package required")
    @torch.no_grad()
    def test_fixed_eager_contract(self):
        from .fused_triton import PreparedWBMM

        # A copy stub exercises the same pointer, lifetime and ABI guards.
        x = torch.ones(1, 2, 14, 14, dtype=torch.float16)
        r = torch.randn(2, 729, dtype=x.dtype)
        prepared = PreparedWBMM(r, 14)
        prepared.key = (x.shape, x.dtype, False, False)

        def kernel(source, weight, out, bias, extra):
            self.assertIs(weight, r)
            self.assertIs(bias, r)
            self.assertEqual(extra, 14)
            out.copy_(source)

        prepared.launch = SimpleNamespace(bound=(kernel, (14,)), fast=True)
        with patch.object(torch.cuda, "current_device", return_value=x.device.index):
            run = prepared.bind_eager(x)
            a = run()
            x.neg_()
            b = run()
            self.assertNotEqual(a.data_ptr(), b.data_ptr())
            torch.testing.assert_close(a, -b)
            x.resize_(1, 2, 7, 28)
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                run()
            self.assertIsNone(prepared.bind_eager(x))

    def test_budget(self):
        for mib, target in ((0, "R"), (2, "R"), (3, "P"), (6, "P")):
            a = op.parse_args(
                (
                    "--window-sizes 14 --feature-sizes 28 --batch-sizes 32 "
                    f"--cache-mib {mib} --precisions fp16 tf32 --tune"
                ).split()
            )
            self.assertTrue(a.tune)
            for rows in op.groups(a):
                for row in rows:
                    expect = "R" if row["precision"] == "tf32" and mib < 6 else target
                    self.assertEqual(row["selected_layout"], expect)

    def test_cli(self):
        with redirect_stderr(StringIO()):
            args = op.parse_args("--window-sizes 7 --compare-v2 --tune".split())
            self.assertEqual(sum(len(r) for r in op.groups(args)), 24)
            args = net.parse_args("--task classification --batch-sizes 1 8 16 32 64 128 --tune".split())
        rows = [r for item in net.cases(args) for _, r in net._rows(args, item)]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["method"] == "WBMM-Triton" for r in rows))
        padded = op.parse_args("--window-sizes 14 --feature-sizes 19x30 --pad --cache-mib 0".split())
        self.assertTrue(all(r["schedule"].startswith("dot-") for group in op.groups(padded) for r in group))

    def test_fallback(self):
        self.assertEqual(select_schedule((128, 256, 56, 56), 14, allow_cache=False).layout, "R")
        self.assertEqual(select_schedule((1, 256, 14, 14), 14, dense_input=True).layout, "M")
        self.assertEqual(select_schedule((512, 1024, 112, 112), 7).kernel, "_window_dot")
        self.assertEqual(select_schedule((3, 256, 7, 7), 7).name, "lanes7-mv1-4w")
        self.assertIn("dot", select_schedule((1, 256, 7, 7), 7, tf32=True).name)


class TestWBMM(unittest.TestCase):
    def test_window_boundaries(self):
        x = torch.arange(1.0, 99).view(1, 1, 7, 14)
        table = torch.zeros(1, 169)
        table[0, 6 * 13 + 7] = 1
        y = reference(x, expand(table, position_index(7, x.device), 7), 7)
        torch.testing.assert_close(y[:, :, :, 0], x[:, :, :, 1])
        self.assertTrue((y[:, :, :, 6::7] == 0).all())

    def test_pack14_exact(self):
        # Distinct indices expose sign errors, edge aliasing and channel leaks.
        c = 3
        r = torch.arange(c * 729).view(c, 729)
        p = pack14(r)
        self.assertEqual(p.numel(), prepared_elements(c, 14))
        self.assertTrue(p.is_contiguous())
        self.assertEqual(p[..., 14:].count_nonzero().item(), 0)
        k = torch.arange(196)[:, None]
        n = torch.arange(196)[None, :]
        actual = p[:, k % 14, 13 - k // 14 + n // 14, n % 14]
        torch.testing.assert_close(actual, expand(r, position_index(14, r.device), 14), rtol=0, atol=0)

    def test_padded_oracle(self):
        for side in (1, 3, 7, 14):
            x = torch.randn(2, 3, 15, 29)
            r = make_weight(3, side, 11, x.device, x.dtype)
            y = reference(x, expand(r, position_index(side, x.device), side), side)
            torch.testing.assert_close(y, local_conv(x, r, side))

    def test_check_and_restore(self):
        x = torch.randn(2, 3, 8, 9)
        original = x.clone()
        r = make_weight(3, 7, 7, x.device, x.dtype)
        call = Execution(lambda z: z.clone(), x, "eager", "both")

        def fail(z, y):
            torch.testing.assert_close(z, -original)
            y[-1, -1, -1, -1] = float("nan")
            return check(z, y, r, 7, "fp32")

        with self.assertRaises(AssertionError):
            call.validate(fail)
        torch.testing.assert_close(x, original)

    @torch.no_grad()
    def test_deploy_and_restore(self):
        from reparameterize import reparameterize_model

        from .model_variants import _compact_deploy, build_network, sites, use_backend

        args = net.parse_args("--task classification --model wbmm_p --device cpu --methods dw".split())
        model = build_network(args, "classification")
        x = torch.randn(1, 3, 224, 224)
        expected = model(x)
        reparameterize_model(model, cache=True)
        _compact_deploy(model)
        orig = [block.dwconv for _, _, block in sites(model)]
        self.assertEqual(len(orig), 6)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            with use_backend(model):
                pass
        with self.assertRaisesRegex(RuntimeError, "abort test"):
            with use_backend(model, method="dw", dw_kernel=5):
                self.assertEqual(model(x).shape, expected.shape)
                raise RuntimeError("abort test")
        self.assertEqual(orig, [block.dwconv for _, _, block in sites(model)])
        torch.testing.assert_close(model(x), expected)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "set TRITON_INTERPRET=1")
    @torch.no_grad()
    def test_triton_math(self):
        from .fused_triton import launch_for

        torch.manual_seed(7)
        # Include irregular borders, incomplete tiles, small and large window
        # counts, dense inputs with no relative symmetry and mixed model dtypes.
        shapes = [
            (7, 1, 7, 7),
            (7, 1, 14, 14),
            (7, 3, 7, 7),
            (7, 1, 28, 28),
            (7, 32, 7, 7),
            (7, 1, 56, 56),
            (7, 1, 8, 9),
            (7, 9, 15, 20),
            (14, 1, 7, 7),
            (14, 65, 7, 7),
            (14, 1, 14, 14),
            (14, 1, 28, 28),
            (14, 1, 56, 56),
            (14, 2, 14, 14),
            (14, 3, 14, 14),
            (14, 5, 14, 14),
            (14, 9, 14, 14),
            (14, 8, 14, 28),
            (14, 33, 14, 14),
            (14, 17, 14, 14),
            (14, 32, 14, 14),
            (14, 65, 14, 14),
            (14, 17, 28, 28),
            (14, 4, 56, 56),
            (14, 11, 28, 42),
            (14, 4, 42, 84),
            (14, 2, 29, 43),
            (5, 2, 10, 12),
            (1, 2, 4, 5),
        ]
        for w, b, h, width in shapes:
            c = 128 if w == 7 and h == 14 else 2
            for dtype, bias in [(torch.float32, None), (torch.float16, torch.randn(c))]:
                x = torch.randn(b, c, h, width)
                table = make_weight(c, w, 1, x.device, dtype)
                matrix = expand(table, position_index(w, x.device), w)
                cases = [(False, False, True), (True, False, True)]
                if (h == w and b == 1) or (w, b, h) == (14, 1, 7):
                    cases.append((False, True, True))
                if (w, b, h) == (14, 65, 14):
                    cases.append((False, False, False))
                visited = set()
                for graph, raw, cache in cases:
                    plan = select_schedule(
                        x.shape, w, graph=graph, has_bias=bias is not None, dense_input=raw, allow_cache=cache
                    )
                    for plan in candidates(plan, allow_packed=cache and not raw):
                        if plan in visited and not raw:
                            continue
                        visited.add(plan)
                        with self.subTest(plan=plan.label, w=w, shape=x.shape, dtype=dtype, raw=raw):
                            m = torch.randn_like(matrix) * 0.02 if raw else matrix
                            weight = (
                                pack14(table) if plan.layout == "P" else (table if plan.layout == "R" else m)
                            )
                            target = reference(x.to(dtype).float(), m.float(), w).to(dtype)
                            if bias is not None:
                                target = target + bias[:, None, None]
                            y = torch.full_like(target, float("nan"), memory_format=torch.contiguous_format)
                            launch = launch_for(
                                plan, x.device, x.dtype, dtype, None if bias is None else bias.dtype
                            )
                            launch(x, weight, y, weight if bias is None else bias)
                            tol = 3e-5 if dtype == torch.float32 else 0.003
                            torch.testing.assert_close(y, target, atol=tol, rtol=tol)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1", "CUDA required")
    @torch.inference_mode()
    def test_packed_budget_and_tuning(self):
        from .execution import set_precision
        from .fused_triton import PreparedWBMM

        for precision in ("fp16", "tf32"):
            device = torch.device("cuda", torch.cuda.current_device())
            if precision == "tf32" and torch.cuda.get_device_capability(device)[0] < 8:
                continue
            dtype = set_precision(precision, device)
            x = torch.randn(17, 8, 28, 28, device=device, dtype=dtype)
            r = make_weight(8, 14, 9, device, dtype)
            for budget in (0, 4):
                op = PreparedWBMM(r, 14, cache_mib=budget, tune=True)
                for mode in ("eager", "graph"):
                    call = Execution(op, x, mode, "both")
                    call.validate(partial(check, weight=r, size=14, precision=precision))
                    self.assertEqual(op.plan.layout, "P" if budget else "R")
                    self.assertEqual(op.matrix_mib, 8 * 6048 * r.element_size() / 2**20 if budget else 0)
        set_precision("fp32", device)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1", "CUDA required")
    @torch.inference_mode()
    def test_cuda_replay(self):
        from .fused_triton import PreparedWBMM

        for w in (7, 14):
            for b, h, width in [
                (1, w, w),
                (1, 56, 56),
                (3, 2 * w + 1, 2 * w),
                (32, w, w),
                (65, w, w),
                (16, 28, 28),
            ]:
                x = torch.randn(b, 4, h, width, device="cuda", dtype=torch.float16)
                r = make_weight(4, w, 9, x.device, x.dtype)
                op = PreparedWBMM(r, w)
                compare = partial(check, weight=r, size=w, precision="fp16")
                for mode in ("eager", "graph"):
                    for refresh in ("none", "both"):
                        call = Execution(op, x, mode, refresh)
                        call.validate(compare)
                        major, minor = torch.cuda.get_device_capability(x.device)
                        self.assertEqual(
                            op.plan, select_schedule(x.shape, w, graph=mode == "graph", sm=major * 10 + minor)
                        )


if __name__ == "__main__":
    unittest.main()
