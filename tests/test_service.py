"""The service wrapper on the fake world. Needs viam-sdk; skipped without it:

    uv run --with pytest --with viam-sdk==0.86.0 --with typing-extensions pytest -q tests/
"""

import asyncio
import os
import sys

import pytest

pytest.importorskip("viam")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import models.simjam_test as st  # noqa: E402
from kazam.fakeworld import FakeSim  # noqa: E402


def service(sim=None):
    svc = st.SimJamTest.__new__(st.SimJamTest)
    svc.lock = asyncio.Lock()
    svc.cfg = {**st.DEFAULTS, "vla": dict(st.DEFAULT_VLA)}
    svc.sim = sim or FakeSim(has_arm=True, has_tool=True)
    svc.vla = st.VlaRunner(svc.cfg["vla"], {})
    svc.needs_reset, svc.mission, svc.last_result, svc.last_reset = True, None, None, None
    svc.background, svc.starting = None, False
    return svc


def go(coro):
    return asyncio.run(coro)


def test_reset_run_status_shapes():
    async def main():
        svc = service()
        assert (await svc.do_command({"command": "status"}))["summary"] == "no run yet"
        r = await svc.do_command({"command": "reset"})
        assert r["reset"] is True and r["seed"] == 1 and len(r["debris"]) == 2
        r = await svc.do_command({"command": "run"})
        assert r["passed"] is True and "run_time_s" in r["metrics"]
        assert (await svc.do_command({"command": "status"})) == r
    go(main())


def test_strings_a_person_might_type_are_understood():
    async def main():
        svc = service()
        r = await svc.do_command({"command": "run", "perception": "false", "seed": "2"})
        assert r["passed"] is False and r["metrics"]["perception"] is False and r["metrics"]["seed"] == 2
        r = await svc.do_command({"command": "run", "sensor_range_m": "1.0"})
        assert r["passed"] is False and r["metrics"]["sensor_range_m"] == 1.0
    go(main())


def test_bad_options_fail_cleanly_and_do_not_move_anything():
    async def main():
        sim = FakeSim(has_arm=True, has_tool=True)
        svc = service(sim)
        r = await svc.do_command({"command": "run", "seed": "abc"})
        assert r["passed"] is False and "seed" in r["summary"]
        r = await svc.do_command({"command": "run", "mow_mps": "fast"})
        assert r["passed"] is False and "mow_mps" in r["summary"]
        assert sim.calls.get("drive", 0) == 0
        # with wait false the failure is not lost: status has it
        assert (await svc.do_command({"command": "run", "wait": False, "seed": "abc"}))["started"] is True
        await svc.background
        assert "seed" in (await svc.do_command({"command": "status"}))["summary"]
    go(main())


def test_a_client_that_gives_up_does_not_cut_the_run_short():
    async def main():
        sim = FakeSim(has_arm=True, has_tool=True)
        svc = service(sim)
        call = asyncio.ensure_future(svc.do_command({"command": "run"}))
        await asyncio.sleep(0.05)
        call.cancel()                                   # what the RPC layer does when the client's deadline passes
        with pytest.raises(asyncio.CancelledError):
            await call
        assert (await svc.do_command({"command": "status"})).get("running") is True
        assert (await svc.do_command({"command": "run"}))["running"] is True      # refused, not queued
        result = await svc.background                   # the mission carries on to its verdict
        assert result["passed"] is True
        assert (await svc.do_command({"command": "status"})) == result
        assert sim.cmd == (0.0, 0.0)                     # and the mower is standing still
    go(main())


def test_wait_false_and_stop():
    async def main():
        svc = service()
        assert (await svc.do_command({"command": "run", "wait": "false"}))["started"] is True
        await asyncio.sleep(0.02)
        assert (await svc.do_command({"command": "reset"}))["running"] is True
        assert (await svc.do_command({"command": "stop"}))["stopping"] is True
        r = await svc.background
        assert r["passed"] is False and r["summary"].startswith("FAIL: stopped by the operator")
        assert (await svc.do_command({"command": "stop"}))["stopping"] is False
    go(main())


def test_vla_status_does_not_echo_secrets():
    runner = st.VlaRunner({"mode": "shadow", "url": "https://user:key@example.com:8443/act?token=abc"}, {})
    assert runner.status()["url"] == "https://example.com:8443/act"
