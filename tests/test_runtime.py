import json
import os
import struct
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from vap.analysis import gap, run_facts, runtime
from vap.remote import driver

METRICS = """# HELP vllm:num_requests_running Number of requests
vllm:num_requests_running{engine="0",model_name="a b"} 51.0
vllm:num_requests_running{engine="1",model_name="a b"} 6.0
vllm:num_requests_waiting{engine="0"} 7.0
vllm:num_requests_waiting_by_reason{reason="capacity"} 7.0
vllm:kv_cache_usage_perc{engine="0"} 0.98
vllm:kv_cache_usage_perc{engine="1"} 0.5
vllm:num_preemptions_total{engine="0"} 2.0
vllm:generation_tokens_total 1.5e+06
vllm:inter_token_latency_seconds_bucket{le="0.1"} 9.0
vllm:inter_token_latency_seconds_sum{engine="0"} 3.0
vllm:inter_token_latency_seconds_count{engine="0"} 60.0
vllm:iteration_tokens_total_bucket{engine="0",le="8.0"} 3.0
vllm:iteration_tokens_total_sum{engine="0"} 900.0
vllm:iteration_tokens_total_count{engine="0"} 30.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 5.0
vllm:request_success_total{engine="1",finished_reason="length",model_name="m"} 6.0
vllm:request_success_created{engine="0",finished_reason="length"} 1.79e+09
vllm:cudagraph_step_tokens_count{batch="decode",engine="0",runtime_mode="FULL"} 9.0
"""
LOG = (
    "(APIServer pid=8) INFO 12-23 03:{} [loggers.py:335] Engine 000: Avg prompt "
    "throughput: 0.0 tokens/s, Running: {} reqs, Waiting: {} reqs, "
    "GPU KV cache usage: {}%\n"
)


class SamplingTests(unittest.TestCase):
    def test_metrics_of_all_engines_are_combined(self):
        self.assertEqual(
            driver.read_metrics(METRICS),
            {
                "running": 57.0,
                "waiting": 7.0,
                "kv": 0.98,
                "preemptions": 2.0,
                "generation_tokens": 1.5e6,
                "itl_sum": 3.0,
                "itl_count": 60.0,
                "waiting_capacity": 7.0,
                "step_tokens_sum": 900.0,
                "step_tokens_count": 30.0,
                "ended_length": 11.0,
                "graph_decode_full": 9.0,
            },
        )

    def test_one_line_per_sample_even_without_an_answer(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(METRICS.encode())

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(driver, "OUT", folder):
            timeline = driver.Timeline(server.server_port)
            self.assertFalse(timeline.sample())
            server.shutdown()
            server.socket.close()
            timeline.load = "profiled"
            timeline.sample()
        rows = [json.loads(x) for x in (folder / runtime.FILE).read_text().splitlines()]
        self.assertEqual([row["load"] for row in rows], ["timed", "profiled"])
        self.assertEqual(rows[0]["running"], 57.0)
        self.assertNotIn("running", rows[1])

    @unittest.skipIf(os.name == "nt", "the driver only runs inside Linux containers")
    def test_temperature_and_memory_of_each_card(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        card, dev = folder / "0000:23:00.0", folder / "dev"
        sensors = card / "hwmon" / "hwmon3"
        sensors.mkdir(parents=True)
        dev.mkdir()
        (dev / "renderD131").touch()
        (folder / "drm" / "renderD131").mkdir(parents=True)
        (folder / "drm" / "renderD131" / "device").symlink_to(card)
        (card / "mem_info_vram_used").write_text(f"{3 * 2**30}\n")
        (sensors / "temp2_label").write_text("junction\n")
        (sensors / "temp2_input").write_text("71000\n")
        (sensors / "power1_average").write_text("180000000\n")
        cards = driver.Cards(folder / "drm", dev)
        cards.sample()
        self.assertEqual(
            cards.last,
            {"renderD131": {"power_w": 180, "vram_gib": 3, "junction_c": 71}},
        )

    def test_state_the_driver_keeps_in_one_table(self):
        card = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cards = driver.Cards(card, card)
        (card / "gpu_busy_percent").write_text("7\n")
        self.assertEqual(cards.gauges(card), {"busy": 7, "mem_busy": None})
        data = bytearray(struct.pack("<HBB", 120, 1, 3) + bytes(116))
        struct.pack_into("<HH", data, 0x10, 98, 0xFFFF)
        struct.pack_into("<H", data, 0x3A, 1258)
        struct.pack_into("<Q", data, 0x70, 1 << 4 | 1 << 36)
        (card / "gpu_metrics").write_bytes(data)
        self.assertEqual(
            cards.gauges(card), {"busy": 98, "mem_mhz": 1258, "throttle": 0b101}
        )

    def test_link_errors_of_this_run_only(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        card = folder / "renderD128" / "device"
        card.mkdir(parents=True)
        (folder / "dev").mkdir()
        (folder / "dev" / "renderD128").touch()
        (card / "aer_dev_correctable").write_text("RxErr 4\nTOTAL_ERR_COR 4\n")
        (card / "aer_dev_nonfatal").write_text("TOTAL_ERR_NONFATAL 1\n")
        cards = driver.Cards(folder, folder / "dev")
        self.assertEqual(cards.summary()[0]["link_errors"], 0)
        (card / "aer_dev_correctable").write_text("RxErr 9\nTOTAL_ERR_COR 9\n")
        self.assertEqual(cards.summary()[0]["link_errors"], 5)

    def test_host_load_between_two_samples(self):
        proc = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (proc / "meminfo").write_text("MemAvailable:   10485760 kB\n")

        def stat(*busy):
            lines = [
                f"cpu{'' if i == 0 else i - 1} {b} 0 0 {1000 - b} 0 0 0 0 0 0"
                for i, b in enumerate(busy)
            ]
            (proc / "stat").write_text("\n".join(lines) + "\nintr 5\n")

        host = driver.Host(proc, proc / "nobody")
        stat(0, 0, 0)
        self.assertEqual(host.sample(), {"free_gib": 10.0})
        lines = [
            "cpu 100 0 0 1900 0 0 0 0",
            "cpu0 95 0 0 1005 0 0 0 0",
            "cpu1 5 0 0 1095 0 0 0 0",
        ]
        (proc / "stat").write_text("\n".join(lines))
        self.assertEqual(
            host.sample(), {"cpu": 10.0, "cpu_max": 95.0, "free_gib": 10.0}
        )


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def log(self, *lines):
        bench = {"date": "20261223-033400", "duration": 100.0}
        (self.folder / "vllm_bench.json").write_text(json.dumps(bench))
        (self.folder / "vllm_deploy.log").write_text(
            "".join(LOG.format(*line) for line in lines)
        )

    def test_old_runs_use_the_log_during_the_timed_benchmark_only(self):
        self.log(
            ("30:00", 1, 0, 1.0),
            ("32:30", 0, 0, 0.0),
            ("32:40", 64, 0, 90.0),
            ("32:50", 51, 13, 99.1),
            ("36:00", 9, 9, 99.0),
        )
        found = runtime.summary(self.folder)
        self.assertEqual((found["source"], found["samples"]), ("log", 2))
        self.assertAlmostEqual(found["running"], 57.5)
        self.assertAlmostEqual(found["kv_blocked"], 0.5)
        self.assertIsNone(found["preemptions"])
        self.assertEqual(run_facts.read(self.folder)["runtime"], found)

    def test_samples_are_preferred_and_the_profiled_load_is_left_out(self):
        self.log(("32:40", 64, 0, 90.0))
        rows = [
            {"t": 10, "load": "timed", "cards": {}},
            {"t": 11, "load": "timed", "running": 4, "waiting": 0, "preemptions": 1},
            {"t": 12, "load": "timed", "running": 2, "waiting": 0, "preemptions": 3},
            {"t": 13, "load": "timed", "running": 0, "waiting": 0, "preemptions": 3},
            {"t": 14, "load": "profiled", "running": 9, "waiting": 9},
        ]
        text = "\n".join(map(json.dumps, rows)) + '\n{"t": 15, "lo'
        (self.folder / runtime.FILE).write_text(text)
        self.assertEqual(
            [row["s"] for row in runtime.series(self.folder)["rows"]], [0, 1]
        )
        found = runtime.summary(self.folder)
        self.assertEqual((found["source"], found["running"]), ("metrics", 3))
        self.assertEqual(found["preemptions"], 2)

    def rows(self, *rows, hardware=()):
        text = "\n".join(json.dumps({"load": "timed", "waiting": 0} | r) for r in rows)
        (self.folder / runtime.FILE).write_text(text)
        (self.folder / "hardware.json").write_text(json.dumps(list(hardware)))
        return runtime.series(self.folder)

    def test_counters_become_speeds_and_times(self):
        first = {"t": 10, "running": 4, "generation_tokens": 100, "prompt_tokens": 5}
        first |= {
            "itl_sum": 1.0,
            "itl_count": 100,
            "cache_hits": 0,
            "cache_queries": 10,
        }
        second = first | {"t": 12, "generation_tokens": 2100}
        second |= {"itl_sum": 101.0, "itl_count": 2100, "cache_hits": 5}
        second |= {"cache_queries": 20}
        found = self.rows(first, second, second | {"t": 13})
        last = found["rows"][1]
        self.assertEqual((last["out_tok_s"], last["itl_ms"]), (1000.0, 50.0))
        self.assertNotIn("generation_tokens", last)
        self.assertNotIn("itl_ms", found["rows"][2])
        self.assertEqual(found["rows"][2]["out_tok_s"], 0)
        self.assertEqual(found["load"]["prefix_hit"], 0.5)

    def test_steps_requests_and_energy(self):
        cards = {"renderD128": {"power_w": 200.0}, "renderD129": {"power_w": 100.0}}
        start = {"t": 9, "running": 0, "generation_tokens": 50, "e2e_sum": 1.0}
        start |= {
            "e2e_count": 1,
            "queue_sum": 0.0,
            "prefill_sum": 0.5,
            "decode_sum": 0.5,
        }
        start |= {"step_tokens_sum": 10, "step_tokens_count": 10, "ended_length": 1}
        start |= {"draft_tokens": 0, "drafts": 0, "accepted_tokens": 0}
        first = start | {
            "t": 10,
            "running": 2,
            "cards": cards,
            "host": {"gpu_users": 2},
        }
        second = first | {"t": 12, "step_tokens_sum": 510, "step_tokens_count": 60}
        second |= {"read_bytes": 4e12, "host": {"gpu_users": 3}}
        second["generation_tokens"] = 250
        end = second | {"t": 13, "running": 0, "e2e_sum": 21.0, "e2e_count": 3}
        end |= {"queue_sum": 2.0, "prefill_sum": 2.5, "decode_sum": 16.5}
        end |= {"ended_length": 2, "ended_abort": 1, "drafts": 100, "draft_tokens": 200}
        end |= {
            "accepted_tokens": 150,
            "graph_decode_full": 75,
            "graph_decode_none": 25,
        }
        end |= {
            "graph_padding_decode": 10,
            "graph_tokens_decode": 90,
            "generation_tokens": 350,
        }
        first["read_bytes"] = 3e12
        found = self.rows(start, first, second, end)
        row = found["rows"][1]
        self.assertEqual((row["step_ms"], row["step_tokens"]), (40.0, 10.0))
        self.assertEqual(row["read_gb_s"], 500.0)
        self.assertFalse(
            [k for k in row if k.startswith(("ended", "graph", "draft", "e2e"))]
        )
        load = found["load"]
        self.assertEqual(load["joules_per_token"], 2.0)
        requests = load["requests"]
        times = {"queue": 1.0, "prefill": 1.0, "decode": 8.0, "e2e": 10.0}
        self.assertEqual(requests["seconds"], times)
        self.assertEqual(requests["ended"], {"length": 1, "abort": 1})
        self.assertEqual(
            (requests["draft_accepted"], requests["tokens_per_draft"]), (0.75, 2.5)
        )
        self.assertEqual(
            (requests["graphs"], requests["padding"]),
            ({"full": 0.75, "none": 0.25}, 0.1),
        )
        text = "\n".join(found["notes"])
        for words in ("1 个请求没有正常完成", "25% 的 decode 步", "2 到 3 之间"):
            self.assertIn(words, text)

    def test_every_card_is_listed_and_the_different_one_is_pointed_out(self):
        usual = {"power_w": 299.0, "mhz": 2100.0, "junction_c": 80.0, "busy": 99}
        # Heat is reported on cold cards as well, which means nothing.
        usual["throttle"] = 5
        hot = usual | {"mhz": 1700.0, "junction_c": 105.0, "throttle": 5}
        cards = {"renderD128": usual, "renderD129": usual, "renderD130": hot}
        idle = {name: card | {"busy": 0, "throttle": 2} for name, card in cards.items()}
        rows = [{"t": i, "running": 1, "cards": cards} for i in range(3)]
        rows.append({"t": 3, "running": 1, "cards": idle})
        limits = {"junction": 110.0}
        hardware = [
            {"node": name, "power_cap_w": 300.0, "limits_c": limits} for name in cards
        ]
        for card, speed in zip(hardware, (32.0, 32.0, 16.0)):
            card.update(link_gt_s=speed, link_width=16)
        found = self.rows(*rows, hardware=hardware)
        self.assertEqual(len(found["cards"]), 3)
        self.assertEqual([c["odd"] for c in found["cards"][:2]], [[], []])
        last = found["cards"][2]
        self.assertEqual(last["odd"], ["mhz", "junction_c", "link"])
        self.assertEqual(last["throttle"], {"power": 1, "current": 0, "heat": 1})
        self.assertEqual(found["cards"][0]["throttle"]["heat"], 0)
        self.assertEqual((last["at_cap"], last["mhz"]["min"]), (1, 1700.0))
        text = "\n".join(found["notes"])
        self.assertIn("renderD130 有 100% 的时间因温度降频", text)
        self.assertIn("功耗上限", text)
        self.assertNotIn("renderD128 ", text)

    def test_long_runs_are_thinned_but_keep_their_extremes(self):
        cards = [
            {"renderD128": {"junction_c": 99.0 if i == 7 else 50.0}}
            for i in range(1500)
        ]
        rows = [{"t": i, "running": 1, "cards": c} for i, c in enumerate(cards)]
        found = self.rows(*rows)
        self.assertEqual(len(found["rows"]), 500)
        self.assertEqual(found["cards"][0]["junction_c"]["max"], 99.0)

    def test_no_history(self):
        self.assertIsNone(runtime.series(self.folder))
        self.assertIsNone(runtime.summary(self.folder))

    def test_differences(self):
        full = {"kv_tokens": 230368, "runtime": {"kv_blocked": 0.69}}
        free = {"kv_tokens": 337113, "runtime": {"kv_blocked": 0.0}}
        self.assertEqual(runtime.differences(full, free), ["kv_tokens", "kv_blocked"])
        self.assertEqual(runtime.differences(free, free | {"kv_tokens": 330000}), [])
        self.assertEqual(runtime.differences({}, {}), [])

    def test_bill_warns_but_not_about_the_size_of_another_layout(self):
        bench = dict(output_tok_s=100.0, ttft_ms_mean=1.0, tpot_ms_mean=2.0)
        bench.update(itl_ms_median=2.0, requests=1, generated=11)
        side = dict(bench=bench, concurrency=1, parallel="TP4", gpus=4)
        decode = {"round": {s: {c: 1.0 for _, m in gap.LINES for c in m} for s in "ab"}}
        small, large = ({"facts": {"kv_tokens": n}} for n in (100, 200))
        bill = gap.build(side | small, side | large, decode)
        self.assertEqual(bill["load"], ["kv_tokens"])
        self.assertIn("KV cache sizes differ", "\n".join(gap.markdown(bill)))
        other = side | large | {"parallel": "TP8", "gpus": 8}
        self.assertEqual(gap.build(side | small, other, decode)["load"], [])


if __name__ == "__main__":
    unittest.main()
