"""Send one command (or a batch) to the OPEN Unity Editor via UNITY_VIEW2/_live/cmd.json and wait for result.json.
Shared channel (another agent uses it too): waits until the previous command has been answered before writing.
Usage: python live.py '<json list of [cmd, args...]>'  or import send()."""
import json, os, sys, time, uuid
LIVE = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/_live/"
def _rd(p):
    try: return json.load(open(LIVE + p))
    except Exception: return None
def send(cmds, timeout=300, tag="rigrefit"):
    t0 = time.time()
    while True:   # idle = last cmd answered
        c, r = _rd("cmd.json"), _rd("result.json")
        if c is None or (r is not None and r.get("id") == c.get("id")): break
        if time.time() - t0 > 120: raise RuntimeError("channel busy: cmd %s unanswered" % (c or {}).get("id"))
        time.sleep(0.5)
    cid = "%s-%s" % (tag, uuid.uuid4().hex[:8])
    body = {"id": cid, "list": [{"cmd": x[0], "args": [str(a) for a in x[1:]]} for x in cmds]}
    tmp = LIVE + "cmd.json.tmp_rr"; json.dump(body, open(tmp, "w")); os.replace(tmp, LIVE + "cmd.json")
    while time.time() - t0 < timeout:
        r = _rd("result.json")
        if r is not None and r.get("id") == cid: return r
        c = _rd("cmd.json")
        if c is not None and c.get("id") != cid and r is not None and r.get("id") == c.get("id"):   # overwritten by another client before Unity read ours
            return send(cmds, timeout - (time.time() - t0), tag)
        time.sleep(0.4)
    raise RuntimeError("timeout waiting for " + cid)
if __name__ == "__main__":
    r = send(json.loads(sys.argv[1])); print("ok" if r["ok"] else "FAILED"); print(r["message"])
