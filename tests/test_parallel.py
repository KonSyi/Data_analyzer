"""Проверки параллельного пакетного расчёта и работы с новыми файлами.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pmview import batch, config, rawdata, store, tasks  # noqa: E402
from pmview.errors import Cancelled  # noqa: E402

FS = 2.5e9
N = 2_000_000          # 0,8 мс записи — достаточно для фазы при полосе 20 кГц
FC = 100e6


def _write_npy(path: Path, seed: int = 0, nan: bool = False) -> None:
    """Запись в формате 2D .npy: столбцы «время, сигнал»."""
    rng = np.random.default_rng(seed)
    t0 = -1e-4
    t = t0 + np.arange(N, dtype=np.float64) / FS
    phase = 0.02 * np.sin(2 * np.pi * 700 * t) + 1e-3 * rng.standard_normal(N)
    x = 0.1 * np.cos(2 * np.pi * FC * t + phase)
    data = np.empty((N, 2), dtype=np.float32)
    data[:, 0] = t.astype(np.float32)
    data[:, 1] = x.astype(np.float32)
    if nan:
        data[100, 1] = np.nan
    np.save(path, data)


def _write_csv(path: Path, n: int = 65536) -> None:
    """Небольшая текстовая запись для проверок «файл ещё пишется»."""
    t0 = -1e-5
    t = t0 + np.arange(n) / FS
    x = 0.1 * np.cos(2 * np.pi * FC * t)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("LECROYWR640Zi,60762,Waveform\n")
        fh.write(f"Segments,1,SegmentSize,{n}\n")
        fh.write("Segment,TrigTime,TimeSinceSegment1\n")
        fh.write("#1,03-Dec-2026 16:46:11,0\n")
        fh.write("Time,Ampl\n")
        for tt, xx in zip(t, x):
            fh.write(f"{tt:.10g},{xx:.9g}\n")


def _make_dataset(root: Path, count: int = 3, nan_last: bool = False) -> tuple[Path, Path, list]:
    data_dir = root / "Data"
    cache_dir = root / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        channel = "C1" if i % 2 == 0 else "C3"
        _write_npy(data_dir / f"{channel}_shot{i}.npy", seed=i,
                   nan=nan_last and i == count - 1)
    records = rawdata.scan_folder(data_dir, cache_dir)
    return data_dir, cache_dir, records


PARAMS = config.DemodParams(band=20_000.0, low=10.0, order=4,
                            oversample=8.0, fc_mode="manual", fc=FC)


def _echo_task(item):
    import time as _time

    _time.sleep(0.05)
    return {"ok": True, "value": item}


def _crash_task(item):
    if item == 2:
        import os

        os._exit(1)          # имитация segfault/убийства дочернего процесса
    return {"ok": True, "value": item}


def _crash_after_task(item):
    """Падение item=2, когда остальные уже успели досчитать."""
    import os
    import time as _time

    if item == 2:
        _time.sleep(0.25)
        os._exit(1)
    _time.sleep(0.02)
    return {"ok": True, "value": item}


class BatchCrashTest(unittest.TestCase):
    def test_child_crash_does_not_raise(self):
        """Падение дочернего процесса превращается в ошибку, пакет жив."""
        result = batch.run_tasks(_crash_task, [0, 1, 2, 3], workers=2)
        self.assertFalse(result.cancelled)
        self.assertGreaterEqual(
            len([r for r in result.results if r.error is not None]), 1)
        for item in result.results:
            self.assertTrue(item.error is not None or item.value is not None)

    def test_child_crash_keeps_finished_results(self):
        """Успешно досчитанные результаты не теряются из-за аварии соседа."""
        result = batch.run_tasks(_crash_after_task, list(range(6)), workers=2)
        self.assertFalse(result.cancelled)
        self.assertIsNotNone(result.results[2].error)
        for index in (0, 1, 3, 4, 5):
            self.assertIsNone(result.results[index].error,
                              f"результат {index} потерян: {result.results[index].error}")
            self.assertEqual(result.results[index].value["value"], index)


class BatchCancelTest(unittest.TestCase):
    def test_cancel_does_not_restart_pool(self):
        """Отмена не должна перезапускать пул ради оставшейся очереди."""
        started = time.perf_counter()
        result = batch.run_tasks(_echo_task, list(range(20)), workers=2,
                                 stop=lambda: True)
        elapsed = time.perf_counter() - started
        self.assertTrue(result.cancelled)
        self.assertLess(elapsed, 30.0)
        # в пул успевают уйти только задачи из стартового окна
        self.assertLessEqual(len([r for r in result.results if r.value is not None]), 4)
        for index in range(4, 20):
            self.assertIsNone(result.results[index].value)


class BatchPlanTest(unittest.TestCase):
    def test_auto_workers_is_sane(self):
        workers = batch.auto_workers()
        self.assertGreaterEqual(workers, 1)
        self.assertLessEqual(workers, batch.max_workers())
        self.assertGreaterEqual(batch.safe_workers(1000, 10 ** 12), 1)
        self.assertGreaterEqual(batch.available_ram_gb() or 1.0, 0.0)

    def test_plan_workers_limits_by_memory(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, records = _make_dataset(Path(td), count=2)
            self.assertEqual(tasks.plan_workers(records, 1), 1)
            workers = tasks.plan_workers(records, 8)
            self.assertGreaterEqual(workers, 1)
            self.assertLessEqual(workers, 8)

    def test_worker_stop_is_none_outside_process(self):
        self.assertIsNone(batch.worker_stop())


class ParallelPrepareTest(unittest.TestCase):
    def test_prepare_all_parallel(self):
        with tempfile.TemporaryDirectory() as td:
            _, cache_dir, records = _make_dataset(Path(td), count=4)
            self.assertEqual(len(records), 4)
            result = tasks.prepare_all(records, cache_dir, None, workers=2)
            self.assertEqual(result["errors"], [])
            self.assertEqual(len(result["records"]), 4)
            for info in result["records"]:
                self.assertTrue(info.cached)
                self.assertFalse(info.writing)
                self.assertTrue(Path(info.cache_npy).exists())
                self.assertEqual(info.n, N)

    def test_prepare_serial_equals_parallel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, cache_dir, records = _make_dataset(root, count=3)
            serial = tasks.prepare_all(records, cache_dir, None, workers=1)
            self.assertEqual(serial["errors"], [])
            # второй раз кэш уже есть — параллельный путь просто вернёт карточки
            parallel = tasks.prepare_all(records, cache_dir, None, workers=2)
            self.assertEqual(parallel["errors"], [])
            key = lambda r: (r.path, r.n, r.fs)  # noqa: E731
            self.assertEqual([key(r) for r in serial["records"]],
                             [key(r) for r in parallel["records"]])


class ParallelDemodTest(unittest.TestCase):
    def _prepare(self, data_dir: Path, cache_dir: Path):
        records = rawdata.scan_folder(data_dir, cache_dir)
        prepared = tasks.prepare_all(records, cache_dir, None, workers=1)
        self.assertEqual(prepared["errors"], [])
        return prepared["records"]

    def test_parallel_equals_serial(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, cache_dir, _ = _make_dataset(root, count=3)
            records = self._prepare(data_dir, cache_dir)

            st_par = store.ResultsStore(root / "Results_par")
            par = tasks.demod_many(records, PARAMS, cache_dir, st_par, workers=2)
            self.assertEqual(par["errors"], [])
            self.assertEqual(len(par["outcomes"]), 3)
            self.assertEqual(len(st_par.load()), 3)
            ids = [o["entry"]["id"] for o in par["outcomes"]]
            self.assertEqual(len(set(ids)), 3)

            st_ser = store.ResultsStore(root / "Results_ser")
            ser = tasks.demod_many(records, PARAMS, cache_dir, st_ser, workers=1)
            self.assertEqual(ser["errors"], [])
            self.assertEqual(len(ser["outcomes"]), 3)

            by_source = {o["entry"]["source"]: o["entry"] for o in ser["outcomes"]}
            for outcome in par["outcomes"]:
                entry = outcome["entry"]
                self.assertIn(entry["source"], by_source)
                expected = st_ser.load_phase(by_source[entry["source"]])
                actual = st_par.load_phase(entry)
                np.testing.assert_allclose(actual["t"], expected["t"])
                np.testing.assert_allclose(actual["phase"], expected["phase"])
                np.testing.assert_allclose(actual["amp"], expected["amp"])
                self.assertEqual(actual["fs"], expected["fs"])

    def test_broken_record_does_not_break_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, cache_dir, records = _make_dataset(root, count=3, nan_last=True)
            st = store.ResultsStore(root / "Results")
            result = tasks.demod_many(records, PARAMS, cache_dir, st, workers=2)
            self.assertEqual(len(result["outcomes"]), 2)
            self.assertEqual(len(result["errors"]), 1)
            self.assertIn("NaN", result["errors"][0][1])
            # карточки лёгших записей всё равно в индексе
            self.assertEqual(len(st.load()), 2)

    def test_cancel_raises_cancelled(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, cache_dir, records = _make_dataset(root, count=2)
            st = store.ResultsStore(root / "Results")
            with self.assertRaises(Cancelled):
                tasks.demod_many(records, PARAMS, cache_dir, st, workers=2,
                                 stop=lambda: True)

    def test_only_new_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, cache_dir, records = _make_dataset(root, count=2)
            st = store.ResultsStore(root / "Results")
            fresh = tasks.select_new_records(records, st)
            self.assertEqual(len(fresh), 2)
            tasks.demod_many(records, PARAMS, cache_dir, st, workers=2)
            self.assertEqual(tasks.select_new_records(records, st), [])
            _write_npy(data_dir / "C3_shot_new.npy", seed=42)
            rescan = rawdata.scan_folder(data_dir, cache_dir)
            only_new = tasks.select_new_records(rescan, st)
            self.assertEqual([r.stem for r in only_new], ["C3_shot_new"])


class NewFilesTest(unittest.TestCase):
    def test_old_empty_file_is_error(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "Data"
            cache_dir = Path(td) / "cache"
            data_dir.mkdir()
            old = data_dir / "C1_empty.csv"
            old.write_text("", encoding="utf-8")
            stamp = time.time() - 120
            os.utime(old, (stamp, stamp))
            info = rawdata.probe(old, cache_dir)
            self.assertEqual(info.error, "пустой файл (0 байт)")
            self.assertFalse(info.writing)
            fresh = data_dir / "C3_fresh.csv"
            fresh.write_text("", encoding="utf-8")
            fresh_info = rawdata.probe(fresh, cache_dir)
            self.assertTrue(fresh_info.writing)
            self.assertIsNone(fresh_info.error)

    def test_probe_marks_writing_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "Data"
            cache_dir = root / "cache"
            data_dir.mkdir()
            path = data_dir / "C1_rec.csv"
            _write_csv(path)
            original = rawdata.scan_header

            def scan_and_append(target, *args, **kwargs):
                result = original(target, *args, **kwargs)
                with target.open("a", encoding="utf-8") as fh:
                    fh.write("0.5,0.5\n")
                return result

            with mock.patch.object(rawdata, "scan_header", side_effect=scan_and_append):
                info = rawdata.probe(path, cache_dir)
            self.assertTrue(info.writing)

    def test_prepare_rejects_changing_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "Data"
            cache_dir = root / "cache"
            data_dir.mkdir()
            path = data_dir / "C1_rec.csv"
            _write_csv(path)
            original = rawdata._read_text

            def read_and_append(target, *args, **kwargs):
                result = original(target, *args, **kwargs)
                with target.open("a", encoding="utf-8") as fh:
                    fh.write("0.5,0.5\n")
                return result

            with mock.patch.object(rawdata, "_read_text", side_effect=read_and_append):
                with self.assertRaises(ValueError):
                    rawdata.prepare(path, None, cache_dir)
            self.assertFalse(rawdata.probe(path, cache_dir).cached)


class StoreConcurrencyTest(unittest.TestCase):
    def test_begin_run_unique_ids_under_threads(self):
        with tempfile.TemporaryDirectory() as td:
            st = store.ResultsStore(Path(td) / "Results")
            ids: list[str] = []
            errors: list[BaseException] = []
            lock = threading.Lock()

            def worker():
                try:
                    writer = st.begin_run(
                        kind="demod", label="C1", params={}, source="x",
                        channels=["C1"], shot="s", channel="C1")
                    with lock:
                        ids.append(writer.run_id)
                except BaseException as exc:  # noqa: BLE001
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(ids), 6)
            self.assertEqual(len(set(ids)), 6)
            self.assertEqual(len(list((Path(td) / "Results").iterdir())), 6)


class CliTest(unittest.TestCase):
    def test_jobs_option_before_and_after_subcommand(self):
        from run_pipeline import build_parser

        parser = build_parser()
        self.assertEqual(parser.parse_args(["--jobs", "4", "prepare"]).jobs, 4)
        self.assertEqual(parser.parse_args(["prepare", "--jobs", "4"]).jobs, 4)
        self.assertEqual(parser.parse_args(["prepare"]).jobs, 0)
        self.assertEqual(parser.parse_args(["demod", "--jobs", "2"]).jobs, 2)


if __name__ == "__main__":
    unittest.main()
