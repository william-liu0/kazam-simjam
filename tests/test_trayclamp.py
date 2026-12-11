import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kazam.fakeworld import FakeSim  # noqa: E402
from kazam.mission import Mission, reset_scene  # noqa: E402
from kazam.trayclamp import ClampedSim  # noqa: E402


class Pad:
    """A roof pad: closes only when something lies on it."""

    def __init__(self, occupied=lambda: True, broken: bool = False):
        self.occupied, self.broken = occupied, broken
        self.closed = False
        self.log = []

    async def grab(self) -> bool:
        if self.broken:
            raise RuntimeError("no vacuum")
        self.closed = bool(self.occupied())
        self.log.append("grab")
        return self.closed

    async def open(self) -> None:
        self.closed = False
        self.log.append("open")


class Arm:
    """The least a Sim needs for the wrapper: a tool that grabs when told it can, and a clock."""
    has_arm = has_tool = True

    def __init__(self, grab_works: bool = True):
        self.grab_works, self.held, self.resets = grab_works, False, 0

    async def grab(self) -> bool:
        self.held = self.grab_works
        return self.held

    async def release(self) -> None:
        self.held = False

    async def sleep(self, s: float) -> None:
        pass

    async def world_reset(self) -> None:
        self.resets += 1


def test_pads_close_when_the_tool_lets_go_and_open_when_it_grabs():
    async def go():
        full, empty = Pad(), Pad(occupied=lambda: False)
        c = ClampedSim(Arm(), [full, empty], settle_s=0.1)
        assert c.has_arm and c.has_tool                     # everything else passes through
        assert await c.grab() is True
        assert not full.closed and not empty.closed
        await c.release()
        assert full.closed and not empty.closed and c.pads_closed == [True, False]
        await c.release()                                   # a closed pad is left alone, the empty one tries again
        assert full.log == ["grab"] and empty.log == ["grab", "grab"]
        assert await c.grab() is True                       # the arm takes a piece: every pad lets go
        assert not full.closed and c.pads_closed == [False, False]
        await c.release()
        await c.world_reset()
        assert not full.closed and c.resets == 1
    asyncio.run(go())


def test_a_failed_grab_leaves_the_pads_closed():
    async def go():
        pad = Pad()
        c = ClampedSim(Arm(grab_works=False), [pad], settle_s=0.0)
        await c.release()
        assert pad.closed
        assert await c.grab() is False
        assert pad.closed
    asyncio.run(go())


def test_a_broken_pad_is_reported_not_raised():
    async def go():
        notes = []
        c = ClampedSim(Arm(), [Pad(broken=True)], settle_s=0.0, log=notes.append)
        await c.release()
        assert c.clamp_error and "no vacuum" in c.clamp_error and notes
    asyncio.run(go())


def test_a_whole_mission_runs_through_the_wrapper():
    async def go():
        sim = ClampedSim(FakeSim(has_arm=True, has_tool=True), [Pad(), Pad(), Pad()], settle_s=0.1)
        scene = await reset_scene(sim, 1, {})
        return await Mission(sim, {}, scene).run()
    r = asyncio.run(go())
    assert r["passed"], r["summary"]


class Locating(Arm):
    """An arm that can say where its tool tip is (world metres) on a mower standing at (5, 2) facing +y."""

    def __init__(self, tip=None):
        super().__init__()
        self.tip = tip

    async def tool_xy(self):
        return self.tip

    async def read_pose(self):
        return 5.0, 2.0, 1.5707963267948966, 0.0


def test_a_grab_opens_only_the_pads_near_the_tool():
    async def go():
        slots = [(0.05, 0.0), (0.05, 0.24), (0.05, -0.24)]
        # facing +y: base x is world +y, base y is world -x; the tip over slot 2 (base 0.05, 0.24)
        arm = Locating(tip=(5.0 - 0.24, 2.0 + 0.05))
        pads = [Pad(), Pad(), Pad()]
        c = ClampedSim(arm, pads, settle_s=0.0, slots=slots)
        await c.release()
        assert c.pads_closed == [True, True, True]
        assert await c.grab() is True
        assert c.pads_closed == [True, False, True]           # only the pad under the tool lets go
        await c.release()
        arm.tip = (5.0 + 1.36, 2.0 + 0.9)                     # a grab off the lawn beside the mower (the ball)
        assert await c.grab() is True
        assert c.pads_closed == [True, True, True]            # the tray stays clamped
        await c.release()
        arm.tip = None                                        # the tip is unknown: every pad opens, as before
        assert await c.grab() is True
        assert c.pads_closed == [False, False, False]
    asyncio.run(go())


def test_the_slots_default_to_the_estate_tray():
    from kazam import trayclamp as T
    c = ClampedSim(Arm(), [Pad()])
    if T._TRAY_SLOTS is not None:
        assert c._slots == [(float(x), float(y)) for x, y in T._TRAY_SLOTS]
