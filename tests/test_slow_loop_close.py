import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from src.simulated_web_agent.agent.memory import Thought
from src.simulated_web_agent.main.model import AgentPolicy
from src.simulated_web_agent.main.experiment import _resolve_headless
from omegaconf import OmegaConf
from src.simulated_web_agent.agent.agent import Agent, LogApiCall
from src.simulated_web_agent.agent import context
from src.simulated_web_agent.main.survey import _safe_json_loads
from src.simulated_web_agent.main.persona import sample_from_cumulative
import random


class _Memory:
    timestamp = 0

    def __init__(self):
        self.memories = []
        self.last_child_task = None
        self.update_started = asyncio.Event()

    async def update(self):
        child = asyncio.create_task(asyncio.sleep(60))
        self.last_child_task = child
        self.update_started.set()
        await child


class _Agent:
    def __init__(self):
        self.memory = _Memory()

    async def reflect(self):
        await asyncio.sleep(0)

    async def wonder(self):
        await asyncio.sleep(0)


class SlowLoopCloseTests(unittest.IsolatedAsyncioTestCase):
    async def test_close_cancels_waits_and_is_idempotent(self):
        policy = AgentPolicy.__new__(AgentPolicy)
        policy.agent = _Agent()
        policy.slow_loop_task = asyncio.create_task(policy.slow_loop())
        policy._close_lock = asyncio.Lock()

        await asyncio.sleep(0)
        slow_loop_task = policy.slow_loop_task
        await policy.close()

        await policy.close()

        self.assertIsNone(policy.slow_loop_task)
        self.assertTrue(slow_loop_task.done())
        self.assertTrue(slow_loop_task.cancelled())

    async def test_close_cancels_memory_update_child_task(self):
        policy = AgentPolicy.__new__(AgentPolicy)
        policy.agent = _Agent()
        policy.slow_loop_task = asyncio.create_task(policy.slow_loop())
        policy._close_lock = asyncio.Lock()

        await asyncio.wait_for(policy.agent.memory.update_started.wait(), timeout=1)
        slow_loop_task = policy.slow_loop_task
        await policy.close()

        self.assertTrue(slow_loop_task.done())
        self.assertTrue(slow_loop_task.cancelled())
        self.assertIsNotNone(policy.agent.memory.last_child_task)
        self.assertTrue(policy.agent.memory.last_child_task.done())
        self.assertTrue(policy.agent.memory.last_child_task.cancelled())

    def test_memory_piece_json_shape(self):
        memory_piece = Thought("final memory", memory=None)
        memory_piece.timestamp = 3

        self.assertEqual(
            memory_piece.__json__(),
            {
                "kind": "thought",
                "content": "final memory",
                "timestamp": 3,
                "importance": -1,
            },
        )


class HeadlessResolutionTests(unittest.TestCase):
    def test_explicit_headless_override_is_used(self):
        cfg = OmegaConf.create(
            {"environment": {"browser": {"launch_options": {"headless": False}}}}
        )

        self.assertTrue(_resolve_headless(cfg, True))
        self.assertFalse(_resolve_headless(cfg, False))

    def test_config_fallback_is_used_without_override(self):
        cfg = OmegaConf.create(
            {"environment": {"browser": {"launch_options": {"headless": True}}}}
        )

        self.assertTrue(_resolve_headless(cfg, None))


class ApiCallTracingTests(unittest.TestCase):
    def test_agents_have_independent_call_counters(self):
        first = Agent("first persona", "first intent")
        second = Agent("second persona", "second intent")

        with LogApiCall(first):
            pass
        with LogApiCall(first):
            pass
        with LogApiCall(second):
            pass

        self.assertEqual(first.api_call_count, 2)
        self.assertEqual(second.api_call_count, 1)

    def test_trace_uses_local_call_number(self):
        agent = Agent("persona", "intent")

        with tempfile.TemporaryDirectory() as temp_dir:
            run_path = Path(temp_dir)
            (run_path / "api_trace").mkdir()
            token = context.run_path.set(run_path)
            try:
                with LogApiCall(agent):
                    pass
                with LogApiCall(agent):
                    pass
            finally:
                context.run_path.reset(token)

            traces = sorted((run_path / "api_trace").glob("api_trace_*.json"))
            self.assertEqual(
                [trace.name for trace in traces],
                ["api_trace_1.json", "api_trace_2.json"],
            )
            for trace in traces:
                json.loads(trace.read_text(encoding="utf-8"))


class SurveyParsingTests(unittest.TestCase):
    def test_accepts_json_string(self):
        self.assertEqual(
            _safe_json_loads('{"answers": [{"value": "4"}]}'),
            {"answers": [{"value": "4"}]},
        )

    def test_accepts_dictionary_result(self):
        value = {"answers": [{"value": "3"}]}
        self.assertIs(_safe_json_loads(value), value)

    def test_invalid_string_returns_raw_payload(self):
        self.assertEqual(_safe_json_loads("not json"), {"raw": "not json"})


class PersonaSamplingTests(unittest.TestCase):
    def test_seeded_sampling_is_reproducible(self):
        cumulative = [(0.25, "A"), (0.75, "B"), (1.0, "C")]

        first = [
            sample_from_cumulative(cumulative, random.Random(42))
            for _ in range(10)
        ]
        second = [
            sample_from_cumulative(cumulative, random.Random(42))
            for _ in range(10)
        ]

        self.assertEqual(first, second)
