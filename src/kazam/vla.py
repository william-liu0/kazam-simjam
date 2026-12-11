"""A model-agnostic VLA hook in shadow mode: it observes and logs proposed actions, it never drives."""

import asyncio
import base64
import json
import math
import time
import urllib.parse
import urllib.request
from collections import deque
from typing import Any, Dict, Mapping, Optional, Protocol

DEFAULT_VLA = {"mode": "off", "url": "", "cameras": ["eye-left", "eye-right"], "rate_hz": 1,
               "instruction": "Mow the lawn. Stop for people and animals."}


def build_observation(cameras: Mapping[str, Optional[bytes]], state: Mapping[str, Any], instruction: str = "",
                      include_images: bool = False) -> dict:
    """cameras: name -> jpeg bytes (or None). state: the mission state dict."""
    cams = []
    for name, data in cameras.items():
        entry: Dict[str, Any] = {"name": name, "bytes": len(data) if data else 0}
        if include_images and data:
            entry["jpeg_b64"] = base64.b64encode(data).decode("ascii")
        cams.append(entry)
    vec = [float(state.get(k, 0.0)) for k in ("x", "y", "yaw", "speed", "yaw_rate")]
    vec.append(1.0 if state.get("blades_on") else 0.0)
    return {"instruction": instruction, "phase": str(state.get("phase", "")), "state_vector": vec,
            "state_names": ["x", "y", "yaw", "speed", "yaw_rate", "blades_on"], "cameras": cams, "t": time.time()}


class Policy(Protocol):
    async def propose(self, observation: dict) -> Optional[dict]: ...


class NullPolicy:
    async def propose(self, observation: dict) -> Optional[dict]:
        return None


class HttpPolicy:
    """POSTs the observation as JSON; expects {"base": {"forward_mps": float, "yaw_radps": float}}."""

    max_reply_bytes = 65536

    def __init__(self, url: str, timeout_s: float = 2.0):
        self.url, self.timeout_s = url, timeout_s

    def _post(self, observation: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(observation).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read(self.max_reply_bytes).decode())      # a huge reply is cut short and fails to parse

    async def propose(self, observation: dict) -> Optional[dict]:
        # the socket timeout is per read, so a trickling server also needs an overall deadline
        reply = await asyncio.wait_for(asyncio.to_thread(self._post, observation), timeout=2 * self.timeout_s)
        base = reply.get("base", {})
        out = {"forward_mps": float(base["forward_mps"]), "yaw_radps": float(base["yaw_radps"])}
        if not all(math.isfinite(v) for v in out.values()):
            raise ValueError("the policy proposed a value that is not a finite number")
        return out


class ShadowLog:
    def __init__(self, size: int = 200):
        self.entries: deque = deque(maxlen=size)
        self.queries = 0
        self.errors = 0
        self.last_error: Optional[str] = None

    def add(self, state: Mapping, proposed: Optional[dict]) -> None:
        actual = {"forward_mps": round(float(state.get("speed", 0.0)), 3),
                  "yaw_radps": round(float(state.get("yaw_rate", 0.0)), 3)}
        self.entries.append({"t": round(float(state.get("t", 0.0)), 2), "phase": state.get("phase"),
                             "proposed": proposed, "actual": actual})

    def summary(self) -> dict:
        diffs = [(abs(e["proposed"]["forward_mps"] - e["actual"]["forward_mps"]),
                  abs(e["proposed"]["yaw_radps"] - e["actual"]["yaw_radps"]))
                 for e in self.entries if e["proposed"]]
        out = {"queries": self.queries, "errors": self.errors, "last_error": self.last_error,
               "logged": len(self.entries), "last": self.entries[-1] if self.entries else None}
        if diffs:
            out["mean_abs_diff"] = {"forward_mps": round(sum(d[0] for d in diffs) / len(diffs), 3),
                                    "yaw_radps": round(sum(d[1] for d in diffs) / len(diffs), 3)}
        return out


async def capture(cameras: Mapping[str, Any]) -> Dict[str, Optional[bytes]]:
    """name -> first image's bytes from cam.get_images(); None on any error."""
    out: Dict[str, Optional[bytes]] = {}
    for name, cam in cameras.items():
        try:
            res = await cam.get_images()
            images = res[0] if isinstance(res, tuple) else res
            out[name] = bytes(images[0].data) if images else None
        except Exception:
            out[name] = None
    return out


class VlaRunner:
    """Called from the control loop with the state; queries at most rate_hz, fire-and-forget."""

    def __init__(self, cfg: Optional[Mapping] = None, cameras: Optional[Mapping[str, Any]] = None):
        self.cfg = {**DEFAULT_VLA, **(cfg or {})}
        self.cameras = dict(cameras or {})
        url = str(self.cfg.get("url") or "")
        self.policy: Policy = HttpPolicy(url) if url else NullPolicy()
        self.log = ShadowLog()
        self._last = 0.0
        self._task: Optional[asyncio.Task] = None

    @property
    def mode(self) -> str:
        return str(self.cfg.get("mode", "off"))

    def tick(self, state: Mapping) -> None:
        if self.mode != "shadow":
            return
        now = time.monotonic()
        rate = max(float(self.cfg.get("rate_hz", 1) or 1), 0.01)
        if now - self._last < 1.0 / rate or (self._task is not None and not self._task.done()):
            return
        self._last = now
        self._task = asyncio.get_event_loop().create_task(self._query(dict(state)))

    async def _query(self, state: dict) -> None:
        try:
            images = await capture(self.cameras)
            obs = build_observation(images, state, str(self.cfg.get("instruction", "")), include_images=True)
            self.log.queries += 1
            proposed = await self.policy.propose(obs)
            self.log.add(state, proposed)
        except Exception as e:
            self.log.errors += 1
            self.log.last_error = f"{type(e).__name__}: {e}"

    async def observe(self, state: Mapping, images: bool = False) -> dict:
        caps = await capture(self.cameras)
        return build_observation(caps, state, str(self.cfg.get("instruction", "")), include_images=images)

    def _shown_url(self) -> str:
        """The policy URL without anything that could be a secret: no user:password, no query string."""
        url = str(self.cfg.get("url") or "")
        if not url:
            return ""
        try:
            parts = urllib.parse.urlsplit(url)
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            return f"{parts.scheme}://{host}{port}{parts.path}"
        except ValueError:
            return "(unreadable url)"

    def status(self) -> dict:
        return {"mode": self.mode, "url": self._shown_url(), "cameras": list(self.cameras),
                "policy": type(self.policy).__name__, **self.log.summary()}
