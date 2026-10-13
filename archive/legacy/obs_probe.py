import asyncio
import json
import websockets


async def request(ws, kind, data=None):
    await ws.send(json.dumps({"op": 6, "d": {"requestType": kind, "requestId": kind,
                                                "requestData": data or {}}}))
    return json.loads(await ws.recv())


async def main():
    async with websockets.connect("ws://127.0.0.1:4455") as ws:
        await ws.recv()
        await ws.send(json.dumps({"op": 1, "d": {"rpcVersion": 1, "eventSubscriptions": 0}}))
        await ws.recv()
        scenes = await request(ws, "GetSceneList")
        scene = scenes["d"]["responseData"]["currentProgramSceneName"]
        window = "Ruffle - bird_external_planner_wrap.swf:Window Class:ruffle.exe"
        inputs = (await request(ws, "GetInputList"))["d"]["responseData"]["inputs"]
        for input_ in inputs:
            if input_["inputName"] != "Ruffle Audio":
                print(await request(ws, "SetInputMute", {"inputName": input_["inputName"], "inputMuted": True}))
        print(json.dumps(await request(ws, "GetRecordStatus"), ensure_ascii=False, indent=2))
        print(json.dumps(await request(ws, "StartRecord"), ensure_ascii=False, indent=2))
        await asyncio.sleep(2)
        print(json.dumps(await request(ws, "GetRecordStatus"), ensure_ascii=False, indent=2))
        print(json.dumps(await request(ws, "StopRecord"), ensure_ascii=False, indent=2))


asyncio.run(main())
