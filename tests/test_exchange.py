import unittest
from pathlib import Path

from vap.analysis import attribution as ta
from vap.analysis.parallel import exchange

DECODE = "execute_context_0(0)_generation_4(4)"
PREFILL = "execute_context_1(9)_generation_0(0)"


def step(count, name=DECODE, slow=()):
    kernels = [
        ta.Kernel(
            10.0 * i, 10.0 * i + (6 if i in slow else 2), "comm", "ncclDevKernel", i
        )
        for i in range(count)
    ]
    return ta.Step(name, 0.0, 10.0 * count, True, kernels)


def ranks(count, *steps):
    return [
        ta.RankTrace(r, Path("x"), None, [], [s() for s in steps], 0)
        for r in range(count)
    ]


class ExchangeTests(unittest.TestCase):
    def named(
        self, topology, count, layers=(2,), manager=exchange.GATHER_SCATTER, **more
    ):
        found = ranks(topology.tp * topology.pp, *[lambda: step(count, **more)] * 3)
        result = exchange.name(found, topology, layers, manager)
        return result, [(k.dim, k.op) for k in found[0].steps[0].comms]

    def test_replicas_gather_and_scatter_between_two_reductions(self) -> None:
        result, calls = self.named(ta.Topology(2, 1, 2), 1 + 2 * 4)
        self.assertEqual(result["way"], "gather_scatter")
        self.assertEqual(
            calls[1:5],
            [
                ("tp", "all_reduce"),
                ("dp", "all_gather"),
                ("dp", "reduce_scatter"),
                ("tp", "all_reduce"),
            ],
        )

    def test_expert_parallelism_also_splits_attention_unless_there_is_a_pipeline(
        self,
    ) -> None:
        result, calls = self.named(ta.Topology(2, 1, 2, 4), 1 + 2 * 4 + 1)
        self.assertEqual(result["way"], "split_all")
        self.assertEqual((calls[1], calls[-1]), (("tp", "all_gather"),) * 2)
        self.assertEqual(calls[3], ("ep", "all_gather"))
        result, _ = self.named(ta.Topology(2, 2, 2, 4), 1 + 1 * 4, layers=(1, 1))
        self.assertEqual(result["way"], None)  # The last stage has no embedding.

    def test_nothing_is_guessed(self) -> None:
        for count, manager in (
            (10, exchange.GATHER_SCATTER),
            (9, "DeepEPHTAll2AllManager"),
        ):
            with self.subTest(manager):
                result, calls = self.named(ta.Topology(2, 1, 2), count, manager=manager)
                self.assertIsNone(result["way"])
                self.assertEqual({dim for dim, _ in calls}, {exchange.UNKNOWN})

    def test_without_replicas_only_all_reduces_are_possible(self) -> None:
        result, calls = self.named(ta.Topology(4), 1 + 2 * 2, manager=None)
        self.assertEqual(result["way"], "all_reduce")
        self.assertEqual({op for _, op in calls}, {"all_reduce"})

    def test_an_uneven_step_stays_unknown(self) -> None:
        found = ranks(1, *[lambda: step(4)] * 3, lambda: step(7, PREFILL))
        exchange.name(found, ta.Topology(1, 1, 2), (2,), exchange.GATHER_SCATTER)
        self.assertEqual(found[0].steps[0].comms[0].dim, "dp")
        self.assertEqual(found[0].steps[-1].comms[0].dim, exchange.UNKNOWN)

    def test_what_is_slower_than_the_fastest_exchange_is_waiting(self) -> None:
        topology = ta.Topology(1, 1, 2)
        found = ranks(1, *[lambda: step(4, slow=(2,))] * 3)
        exchange.name(found, topology, (2,), exchange.GATHER_SCATTER)
        group = [found[0].steps[0]]
        waits, records, _ = ta.match_collectives(group, found, topology)
        self.assertEqual([waits[id(k)] for k in group[0].comms], [0, 0, 4, 0])
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
