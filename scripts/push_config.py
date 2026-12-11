#!/usr/bin/env python3
"""Save a JSON file as a Viam machine part's config. The viam CLI has no command for that.

    uv run --with viam-sdk python scripts/push_config.py <part id> machine-configs/isaac.json [--dry-run]

It uses the login that `viam login` cached for the CLI (run any viam command first, so the token is fresh) and
only ever talks to the Viam app. The old config is saved next to the new one's name in a temporary folder
before anything is written, and the script refuses a config that would drop the part's fragments.

After saving a config that changes the world's props, restart the simulator:

    viam module restart --part-id <part id> --id viam-labs:isaac-sim

Get the part id with `viam machines part list --machine=<machine id>`.
"""
import asyncio
import json
import os
import sys
import tempfile
import time

from google.protobuf.json_format import MessageToDict
from google.protobuf.struct_pb2 import Struct
from grpclib.client import Channel
from viam.proto.app import AppServiceStub, GetRobotPartRequest, UpdateRobotPartRequest

CLI_LOGIN = os.path.expanduser("~/.viam/cached_cli_config.json")


def _count(config: dict):
    comps = config.get("components", [])
    world = next((c for c in comps if c.get("model", "").endswith(":world")), {})
    return len(comps), len(world.get("attributes", {}).get("props", []))


async def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    part_id, path = args
    dry = "--dry-run" in sys.argv
    new = json.load(open(path))
    if not os.path.exists(CLI_LOGIN):
        print("no viam CLI login found: run `viam login` first")
        return 2
    cached = json.load(open(CLI_LOGIN))
    token = cached["auth"]["access_token"]
    host = cached.get("base_url", "https://app.viam.com").replace("https://", "").split(":")[0]
    md = {"authorization": f"Bearer {token}"}
    channel = Channel(host, 443, ssl=True)
    try:
        app = AppServiceStub(channel)
        part = (await app.GetRobotPart(GetRobotPartRequest(id=part_id), metadata=md)).part
        old = MessageToDict(part.robot_config)
        print(f"part {part.name}: components/props now {_count(old)}, in the file {_count(new)}")
        backup = os.path.join(tempfile.mkdtemp(prefix="kazam-config-"), time.strftime("%H%M%S") + ".json")
        json.dump(old, open(backup, "w"), indent=1)
        print("the config it has now was saved to", backup)
        if old.get("fragments") and not new.get("fragments"):
            print("refusing: the file would drop the part's fragments", old.get("fragments"))
            return 2
        if dry:
            print("dry run: nothing written")
            return 0
        body = Struct()
        body.update(new)
        await app.UpdateRobotPart(UpdateRobotPartRequest(id=part_id, name=part.name, robot_config=body), metadata=md)
        back = MessageToDict((await app.GetRobotPart(GetRobotPartRequest(id=part_id), metadata=md)).part.robot_config)
        print("saved; read back equal to the file:", back == json.loads(json.dumps(new)))
        return 0
    finally:
        channel.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
