"""Vacuum pads in the roof tray.

Loose pieces on the mower's roof creep a few centimetres with every start, stop and spin, and over a whole
mission they end up back on the lawn (measured on the live machine: 5 cm after one 4 m drive, 15 cm after one
more spin). So each tray slot has a pad set into the roof: a suction gripper component on the mower's base_link
that welds whatever lies on its slot.

ClampedSim wraps the mission's Sim and works the pads by one rule, which needs nothing from the mission:

    the arm's tool is empty  ->  the pads are closed (the mower may be driving)
    the arm's tool holds something  ->  the pads are open (the mower stands still while the arm works)

So after every `release()` the pads close on what lies on their slots, and after every successful `grab()` they
open, which also frees a piece the arm has just taken from the tray. A pad with nothing on it simply stays open.
"""

from typing import List, Optional, Sequence


class ClampedSim:
    def __init__(self, sim, clamps: Sequence, settle_s: float = 0.5, log=None):
        self._sim = sim
        self._clamps = list(clamps)
        self._closed: List[bool] = [False] * len(self._clamps)
        self.settle_s = settle_s
        self._log = log
        self.clamp_error: Optional[str] = None

    def __getattr__(self, name):                    # everything else is the wrapped Sim's
        return getattr(self._sim, name)

    @property
    def pads_closed(self) -> List[bool]:
        return list(self._closed)

    def _note(self, what: str, e: Exception) -> None:
        self.clamp_error = f"{what}: {type(e).__name__}: {e}"
        if self._log is not None:
            try:
                self._log(self.clamp_error)
            except Exception:
                pass

    async def _open_pads(self) -> None:
        for i, c in enumerate(self._clamps):
            if not self._closed[i]:
                continue
            try:
                await c.open()
            except Exception as e:
                self._note("tray pad would not open", e)
            self._closed[i] = False

    async def _close_pads(self) -> None:
        for i, c in enumerate(self._clamps):
            if self._closed[i]:
                continue
            try:
                self._closed[i] = bool(await c.grab())
            except Exception as e:
                self._note("tray pad would not close", e)

    async def grab(self) -> bool:
        ok = bool(await self._sim.grab())
        if ok:                                      # the arm has it: no pad may pull against the arm
            await self._open_pads()
        return ok

    async def release(self) -> None:
        await self._sim.release()
        await self._sim.sleep(self.settle_s)        # let the piece come to rest on its slot first
        await self._close_pads()

    async def world_reset(self) -> None:
        await self._open_pads()                     # nothing rides on the roof into a fresh scene
        await self._sim.world_reset()
