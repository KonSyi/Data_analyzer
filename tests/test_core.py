"""Проверки расчётного ядра на синтетических данных.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pmview import config, demod, density, rawdata, store  # noqa: E402


class DensityFormulaTest(unittest.TestCase):
    def test_roundtrip_without_reference(self):
        t = np.arange(2000) / 10_000.0
        ne = 5e17 * np.sin(2 * np.pi * 120 * t)
        dl = 3e-9 * np.sin(2 * np.pi * 240 * t + 0.3)
        l1, l2 = 532.0e-9, 1550.12e-9
        from pmview.density import R_E
        phi1 = -R_E * l1 * ne + 2 * np.pi * dl / l1
        phi2 = -R_E * l2 * ne + 2 * np.pi * dl / l2
        params = config.DensityParams(ref_mode="none", lambda1_nm=532.0,
                                      lambda2_nm=1550.12)
        result = density.compute(
            {"t": t, "phase": phi1, "fs": 10_000.0, "channel": "C1"},
            {"t": t, "phase": phi2, "fs": 10_000.0, "channel": "C3"},
            params,
        )
        np.testing.assert_allclose(result.Ne, ne, rtol=1e-9, atol=1e4)
        np.testing.assert_allclose(result.dL, dl, rtol=1e-9, atol=1e-18)
        self.assertGreater(result.summary["ne_contrast"], 0.0)

    def test_reference_window_is_linear(self):
        t = np.arange(3000) / 12_000.0
        ne = 2e17 + 1e17 * np.sin(2 * np.pi * 300 * t)
        dl = 2e-9 + 1e-9 * np.cos(2 * np.pi * 150 * t)
        l1, l2 = 532.0e-9, 1550.12e-9
        from pmview.density import R_E
        phi1 = -R_E * l1 * ne + 2 * np.pi * dl / l1 + 0.05
        phi2 = -R_E * l2 * ne + 2 * np.pi * dl / l2 - 0.03
        start, end = 0.02, 0.05
        params = config.DensityParams(ref_mode="window", ref_start=start,
                                      ref_end=end, lambda1_nm=532.0,
                                      lambda2_nm=1550.12)
        result = density.compute(
            {"t": t, "phase": phi1, "fs": 12_000.0},
            {"t": t, "phase": phi2, "fs": 12_000.0},
            params,
        )
        mask = (t >= start) & (t <= end)
        np.testing.assert_allclose(result.Ne, ne - ne[mask].mean(),
                                   rtol=1e-9, atol=1e4)
        np.testing.assert_allclose(result.dL, dl - dl[mask].mean(),
                                   rtol=1e-9, atol=1e-18)

    def test_common_grid_intersection(self):
        t1 = np.arange(1000) / 10_000.0
        t2 = 0.01 + np.arange(800) / 8_000.0
        p1 = np.sin(2 * np.pi * 10 * t1)
        p2 = np.cos(2 * np.pi * 5 * t2)
        t, a, b, fs = density.common_grid(t1, p1, t2, p2)
        self.assertGreaterEqual(t[0], max(t1[0], t2[0]) - 1e-12)
        self.assertLessEqual(t[-1], min(t1[-1], t2[-1]) + 1e-12)
        self.assertAlmostEqual(fs, 8_000.0, places=6)
        np.testing.assert_allclose(a, np.sin(2 * np.pi * 10 * t), atol=1e-2)

    def test_window_detrend_removes_reference_line(self):
        """Линейный дрейф, найденный в окне без плазмы, снимается со всей записи."""
        t = np.arange(4000) / 20_000.0
        start, end = 0.02, 0.06
        ne = 2e17 * np.exp(-0.5 * ((t - 0.16) / 0.008) ** 2)
        dl = 3e-9 * np.exp(-0.5 * ((t - 0.15) / 0.010) ** 2)
        l1, l2 = 532.0e-9, 1550.12e-9
        from pmview.density import R_E
        drift1 = 0.35 + 420.0 * t
        drift2 = -0.15 + 260.0 * t
        phi1 = -R_E * l1 * ne + 2 * np.pi * dl / l1 + drift1
        phi2 = -R_E * l2 * ne + 2 * np.pi * dl / l2 + drift2

        def run(detrend: bool):
            params = config.DensityParams(
                ref_mode="window", ref_start=start, ref_end=end,
                detrend=detrend, lambda1_nm=532.0, lambda2_nm=1550.12)
            return density.compute(
                {"t": t, "phase": phi1, "fs": 20_000.0},
                {"t": t, "phase": phi2, "fs": 20_000.0},
                params,
            )

        result = run(True)
        self.assertTrue(result.summary["detrend"])
        self.assertAlmostEqual(result.summary["ref_slope1"], 420.0, delta=1e-6)
        self.assertAlmostEqual(result.summary["ref_slope2"], 260.0, delta=1e-6)
        np.testing.assert_allclose(
            result.Ne, np.interp(result.t, t, ne), rtol=1e-9, atol=5e7)
        np.testing.assert_allclose(
            result.dL, np.interp(result.t, t, dl), rtol=1e-9, atol=1e-18)
        mask = (result.t >= start) & (result.t <= end)
        self.assertGreater(int(np.count_nonzero(mask)), 100)
        np.testing.assert_allclose(result.Ne[mask], 0.0, atol=5e7)
        np.testing.assert_allclose(result.dL[mask], 0.0, atol=1e-18)

        plain = run(False)
        slope = np.polyfit(result.t[mask], plain.Ne[mask], 1)[0]
        self.assertGreater(abs(slope), 1e15)

    def test_detrend_needs_reference_window(self):
        with self.assertRaises(ValueError):
            config.DensityParams(ref_mode="median", detrend=True).validate()
        with self.assertRaises(ValueError):
            config.DensityParams(ref_mode="none", detrend=True).validate()
        config.DensityParams(ref_mode="window", ref_start=0.0, ref_end=0.1,
                             detrend=True).validate()


class DemodTest(unittest.TestCase):
    def test_phase_recovery(self):
        fs = 200_000.0
        t = np.arange(200_000) / fs
        phi_true = 0.3 * np.sin(2 * np.pi * 100 * t) + 0.1 * np.sin(2 * np.pi * 300 * t)
        z = (0.05 * np.exp(1j * phi_true)).astype(np.complex64)
        bb = demod.BasebandInfo(z=z, fs=fs, fc=100e6, fc_fine=100e6,
                                fs_orig=2.5e9, t0=0.0, n_raw=z.size,
                                decimation=1)
        # нижняя граница 10 Гц: при 1 Гц переходный процесс ФВЧ на секундной
        # записи ещё не затухает и маскирует точность демодуляции
        params = config.DemodParams(band=1000.0, low=10.0, order=4,
                                   oversample=8.0, detrend=True)
        result = demod.demodulate(bb, params, channel="C1", shot="test")
        self.assertGreater(result.phase.size, 1000)
        recovered = np.interp(t, result.t, result.phase)
        edge = int(0.1 * recovered.size)
        ref = phi_true - phi_true.mean()
        rec = recovered - recovered.mean()
        err = rec[edge:-edge] - ref[edge:-edge]
        self.assertLess(float(np.std(err)), 5e-3)
        self.assertGreater(float(np.corrcoef(rec[edge:-edge], ref[edge:-edge])[0, 1]),
                           0.999)

    def test_short_window_rejected(self):
        z = np.ones(8, dtype=np.complex64)
        bb = demod.BasebandInfo(z=z, fs=100_000.0, fc=0.0, fc_fine=0.0,
                                fs_orig=100_000.0, t0=0.0, n_raw=8,
                                decimation=1)
        with self.assertRaises(ValueError):
            demod.demodulate(bb, config.DemodParams(band=1000.0))

    def test_manual_carrier_not_replaced_by_estimate(self):
        """В ручном режиме результат рапортует заданную несущую, а не уточнённую."""
        fs = 200_000.0
        t = np.arange(20_000) / fs
        z = (0.05 * np.exp(1j * 0.2 * np.sin(2 * np.pi * 100 * t))).astype(np.complex64)
        bb = demod.BasebandInfo(z=z, fs=fs, fc=100e6, fc_fine=100.012e6,
                                fs_orig=2.5e9, t0=0.0, n_raw=z.size,
                                decimation=1)
        manual = config.DemodParams(band=1000.0, low=10.0, order=4,
                                    oversample=8.0, fc_mode="manual", fc=100e6)
        result = demod.demodulate(bb, manual)
        self.assertEqual(result.carrier, 100e6)
        self.assertAlmostEqual(result.fc_fine, 100.012e6)  # оценка сохранена
        automatic = config.DemodParams(band=1000.0, low=10.0, order=4,
                                       oversample=8.0)
        self.assertAlmostEqual(demod.demodulate(bb, automatic).carrier, 100.012e6)


class RawDataTest(unittest.TestCase):
    def _write_csv(self, path: Path, n: int = 65536) -> None:
        fs = 2.5e9
        t0 = -1e-5
        t = t0 + np.arange(n) / fs
        x = 0.1 * np.cos(2 * np.pi * 100e6 * t + 0.2 * np.sin(2 * np.pi * 1e3 * t))
        with path.open("w", encoding="utf-8", newline="") as fh:
            fh.write("LECROYWR640Zi,60762,Waveform\n")
            fh.write(f"Segments,1,SegmentSize,{n}\n")
            fh.write("Segment,TrigTime,TimeSinceSegment1\n")
            fh.write("#1,03-Dec-2026 16:46:11,0\n")
            fh.write("Time,Ampl\n")
            for tt, xx in zip(t, x):
                fh.write(f"{tt:.10g},{xx:.9g}\n")

    def test_cache_preview_and_carrier(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "Data"
            cache_dir = Path(td) / "cache"
            data_dir.mkdir()
            csv = data_dir / "C1_test_shot.csv"
            self._write_csv(csv)
            info = rawdata.prepare(csv, None, cache_dir)
            self.assertTrue(info.cached)
            self.assertEqual(info.n, 65536)
            self.assertAlmostEqual(info.fs, 2.5e9, delta=100.0)
            self.assertAlmostEqual(info.t0, -1e-5, places=10)
            self.assertTrue(Path(info.cache_npy).exists())
            again = rawdata.probe(csv, cache_dir)
            self.assertTrue(again.cached)
            preview = rawdata.build_preview(info, cache_dir)
            self.assertAlmostEqual(preview["fc"], 100e6, delta=100e3)
            self.assertGreaterEqual(preview["env_t"].size, 3900)
            records = rawdata.scan_folder(data_dir, cache_dir)
            self.assertEqual(len(records), 1)
            # экспортированный результат не должен попадать в список записей
            (data_dir / "C1_C3_test_density.csv").write_text("t,Ne\n0,1\n",
                                                             encoding="utf-8")
            self.assertEqual(len(rawdata.scan_folder(data_dir, cache_dir)), 1)


class StoreTest(unittest.TestCase):
    def test_run_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            st = store.ResultsStore(Path(td) / "Results")
            writer = st.begin_run(
                kind="demod", label="C1", params={"band": 10000.0},
                source="Data/C1_test.csv", channels=["C1"], shot="shot",
                channel="C1")
            t = np.linspace(-0.005, 0.0014, 500)
            phase = 0.01 * np.sin(2 * np.pi * 1000 * t)
            meta = {"channel": "C1", "metrics": {"band": 10000.0}}
            writer.save_arrays(
                "phase.npz", t=t, phase=phase, phase_raw=phase, amp=np.ones_like(t),
                fs=np.float64(80_000.0), fc=np.float64(100e6),
                fc_fine=np.float64(100e6),
                meta=np.array(json.dumps(meta, ensure_ascii=False)),
            )
            writer.save_csv("phase.csv", "t_ms,phase", [t * 1e3, phase])
            entry = writer.finish({"phase_std": float(np.std(phase))},
                                  {"fc": 100e6, "fs": 80_000.0, "n": 500})
            st.add(entry)
            loaded = st.get(entry["id"])
            self.assertIsNotNone(loaded)
            data = st.load_phase(loaded)
            np.testing.assert_allclose(data["t"], t)
            np.testing.assert_allclose(data["phase"], phase)
            self.assertTrue(st.resolve_file(loaded, "phase").exists())
            self.assertTrue(st.resolve_file(loaded, "csv").exists())
            st.remove(entry["id"])
            self.assertIsNone(st.get(entry["id"]))

    def _write_phase_entry(self, st: store.ResultsStore, params: dict,
                           resolved: dict) -> dict:
        writer = st.begin_run(kind="demod", label="C1", params=params,
                              source="Data/C1_test.csv", channels=["C1"],
                              shot="shot", channel="C1")
        t = np.linspace(-0.005, 0.0014, 500)
        phase = 0.01 * np.sin(2 * np.pi * 1000 * t)
        writer.save_arrays("phase.npz", t=t, phase=phase, phase_raw=phase,
                           amp=np.ones_like(t), fs=np.float64(80_000.0))
        entry = writer.finish({}, resolved)
        st.add(entry)
        return entry

    def test_load_phase_reports_specified_manual_carrier(self):
        """Ручной режим: несущая результата — заданная, оценка — отдельно.

        Проверяются и новые карточки (resolved.fc = заданная), и старые, где
        в resolved.fc лежала уточнённая оценка.
        """
        with tempfile.TemporaryDirectory() as td:
            st = store.ResultsStore(Path(td) / "Results")
            params = {"fc_mode": "manual", "fc": 40e6}
            estimate = 40_003_966.0
            new_entry = self._write_phase_entry(
                st, params,
                {"fc": 40e6, "fc_fine": estimate, "fc_coarse": 40e6,
                 "fc_mode": "manual", "fs": 80_000.0})
            data = st.load_phase(st.get(new_entry["id"]))
            self.assertAlmostEqual(data["fc"], 40e6, delta=0.01)
            self.assertAlmostEqual(data["fc_estimate"], estimate, delta=0.01)
            old_entry = self._write_phase_entry(
                st, params,
                {"fc": estimate, "fc_coarse": 40e6, "fs": 80_000.0})
            old = st.load_phase(st.get(old_entry["id"]))
            self.assertAlmostEqual(old["fc"], 40e6, delta=0.01)
            self.assertAlmostEqual(old["fc_estimate"], estimate, delta=0.01)
            # авторежим: несущая результата — уточнённая оценка
            auto_entry = self._write_phase_entry(
                st, {"fc_mode": "auto"},
                {"fc": estimate, "fc_fine": estimate, "fs": 80_000.0})
            auto = st.load_phase(st.get(auto_entry["id"]))
            self.assertAlmostEqual(auto["fc"], estimate, delta=0.01)


if __name__ == "__main__":
    unittest.main()
