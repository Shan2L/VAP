import unittest

from vap.analysis import gap, hardware

MIB = 1024**2
NODES = [f"renderD{n}" for n in range(128, 132)]


def profile(slow=None, pair=None, **card):
    """Four healthy cards; `slow` has a half-width link, `pair` one slow path."""
    count = len(NODES)
    compute = [
        dict(gemm_tflops=88.0, memory_gb_s=720.0, host_to_card_gb_s=27.0)
        | dict(check=dict(runs=500, wrong=0, digest="x", memory_errors=0))
        for _ in range(count)
    ]
    cards = [
        dict(node=node, pci=f"0000:{i}3", link_gt_s=16.0, link_width=16)
        for i, node in enumerate(NODES)
    ]
    rows = []
    for i, j in ((i, j) for j in range(count) for i in range(j)):
        speed = 12.0 if slow in (i, j) or pair == (i, j) else 24.0
        rows.append([i, j, 16 * MIB / speed / 1e3])
    if slow is not None:
        cards[slow]["link_width"] = 8
        compute[slow]["host_to_card_gb_s"] = 14.0
    for key, value in card.items():
        compute[1][key] = value
    return dict(
        measured="now",
        order=[card["pci"] for card in cards],
        cards=cards,
        compute=compute,
        pairs={"4096": [[i, j, 12.0] for i, j, _ in rows], str(16 * MIB): rows},
    )


def kinds(data):
    return [(row["kind"], row["nodes"]) for row in hardware.faults(data)]


class FaultTests(unittest.TestCase):
    def test_healthy_machine_has_no_fault(self):
        self.assertEqual(kinds(profile()), [])

    def test_a_degraded_link_and_slow_memory(self):
        self.assertEqual(kinds(profile(slow=2)), [("link", ["renderD130"])])
        self.assertEqual(
            kinds(profile(memory_gb_s=500.0)), [("memory", ["renderD129"])]
        )

    def test_results_of_an_image_never_make_the_hardware_faulty(self):
        self.assertEqual(kinds(profile(pair=(0, 3), gemm_tflops=20.0)), [])

    def test_wrong_results(self):
        good = dict(runs=500, wrong=0, digest="x", memory_errors=0)
        for change, kind in (
            (dict(wrong=2), "wrong_results"),
            (dict(digest="y"), "wrong_results"),
            (dict(memory_errors=1), "memory_errors"),
        ):
            found = kinds(profile(check=good | change))
            self.assertEqual(found, [(kind, ["renderD129"])])

    def test_every_kind_has_a_name(self):
        for data in (profile(slow=2), profile(memory_gb_s=1.0)):
            for row in hardware.faults(data):
                self.assertIn(row["nodes"][0], row["text"])

    def test_old_measurements_without_the_checks_still_work(self):
        data = profile()
        del data["pairs"]
        for card in data["compute"]:
            del card["check"]
        self.assertEqual(kinds(data), [])


def found(image, tested):
    rows = hardware.image_findings(image, tested)
    return [(row["kind"], row["nodes"], row["cause"]) for row in rows]


def tested(slow=None, cards=4):
    """The same machine without any image; copies are faster than RCCL."""
    data = profile(slow=slow)
    del data["pairs"]
    places = [f"G{i}" for i in range(cards)]
    speed = lambda a, b: 20.0 if f"G{slow}" in (a, b) else 40.0  # noqa: E731
    table = {a: {b: speed(a, b) for b in places if a != b} for a in places}
    data["bench"] = {"transfers": {"places": places, "gb_s": table}}
    for key in ("order", "cards", "compute"):
        data[key] = data[key][:cards]
    return data


class ImageTests(unittest.TestCase):
    def test_a_slow_card_is_the_image_when_the_hardware_test_is_clean(self):
        rows = found(profile(gemm_tflops=60.0), tested())
        self.assertIn(("compute", ["renderD129"], "image"), rows)

    def test_a_slow_link_found_without_the_image_is_the_hardware(self):
        rows = found(profile(slow=2), tested(slow=2))
        self.assertEqual(rows, [("peer_bandwidth", ["renderD130"], "hardware")])

    def test_nothing_is_blamed_without_a_hardware_test_of_that_card(self):
        for hardware_test in (None, tested(cards=2)):
            rows = found(profile(slow=2), hardware_test)
            self.assertEqual(rows[0], ("peer_bandwidth", ["renderD130"], "unknown"))

    def test_smaller_messages_that_take_longer_are_a_fault_of_rccl(self):
        points = [[65536, 60.0], [262144, 210.0], [1048576, 101.0], [4194304, 300.0]]
        data = profile() | {"collectives": {"all_reduce": {"4": points}}}
        (row,) = hardware.image_findings(data, tested())
        self.assertEqual((row["kind"], row["cause"]), ("rccl_step", "image"))
        self.assertIn("256 KiB 要 210 us", row["text"])
        self.assertIn("不是链路", row["text"])

    def test_rccl_far_below_the_measured_link(self):
        slow = profile()
        for rows in slow["pairs"].values():
            for row in rows:
                row[2] *= 3
        self.assertEqual(found(slow, tested()), [("rccl_share", [], "image")])
        self.assertEqual(found(slow, None), [])


class CostTests(unittest.TestCase):
    def test_links_measured_without_rccl_give_a_ring_too(self):
        self.assertAlmostEqual(hardware.ring_gb_s(tested(slow=2), NODES), 20.0)

    def test_a_ring_is_as_fast_as_its_slowest_card(self):
        data = profile(slow=2)
        self.assertAlmostEqual(hardware.ring_gb_s(data, NODES), 12.0)
        self.assertAlmostEqual(hardware.ring_gb_s(data, NODES[:2]), 24.0)
        self.assertIsNone(hardware.ring_gb_s(data, ["renderD200", "renderD128"]))

    def test_a_ring_avoids_one_slow_path(self):
        self.assertAlmostEqual(hardware.ring_gb_s(profile(pair=(0, 3)), NODES), 24.0)

    def test_slow_link_cost_per_token(self):
        state = hardware.of_run(profile(slow=2), NODES, 262144, 80)
        # 1.5 x 256 KiB at 12 instead of 24 GB/s.
        expected = 80 * 1.5 * 262144 * (1 / 12 - 1 / 24) / 1e6
        self.assertAlmostEqual(state["slow_link_ms"], expected)
        self.assertEqual(
            hardware.of_run(profile(), NODES, 262144, 80)["slow_link_ms"], 0
        )
        both = tested(slow=2) | {"rccl": profile(slow=2)}
        cost = hardware.of_run(both, NODES, 262144, 80)["slow_link_ms"]
        self.assertAlmostEqual(cost, expected)

    def test_faults_of_unused_cards_are_not_reported(self):
        state = hardware.of_run(profile(slow=2), NODES[:2], None, 0)
        self.assertEqual((state["faults"], state["slow_link_ms"]), ([], None))

    def test_groups_with_different_links_are_not_comparable(self):
        self.assertFalse(hardware.same_links(profile(slow=2), 2, 4))
        self.assertTrue(hardware.same_links(profile(), 2, 4))

    def test_bill_names_the_state_of_both_sides(self):
        bench = dict(output_tok_s=100.0, ttft_ms_mean=1.0, tpot_ms_mean=2.0)
        bench.update(itl_ms_median=2.0, requests=1, generated=11)
        side = dict(bench=bench, concurrency=1, parallel="TP4", gpus=4)
        decode = {"round": {s: {c: 1.0 for _, m in gap.LINES for c in m} for s in "ab"}}
        state = {"a": None, "b": hardware.of_run(profile(slow=2), NODES, 262144, 80)}
        text = "\n".join(gap.markdown(gap.build(side, side, decode, state)))
        self.assertIn("Cards of A: not measured", text)
        self.assertIn("renderD130 link", text)
        self.assertIn("slow links cost about", text)


if __name__ == "__main__":
    unittest.main()
