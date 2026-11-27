from fastapi.testclient import TestClient
import server

def test_api_control_edit_and_prediction():
    sim=server.Simulation()
    old=server.sim
    server.sim=sim
    try:
        with TestClient(server.app) as c:
            assert c.get("/").status_code==200
            assert c.get("/api/state").json()["model_loaded"]
            assert c.post("/api/command",json={"command":"start"}).status_code==200
            with sim.lock:
                sim.tick_once()
                state=sim.snapshot()
            assert state["plan"]["paths"]
            assert state["latest_error"] is not None
            assert c.post("/api/command",json={"command":"pause"}).status_code==200
            before=sim.env.state()
            assert c.post("/api/obstacles",json={"obstacles":[{"x":.9,"y":2.9,"w":1,"h":1}]}).status_code==400
            assert sim.env.state()==before
            assert c.post("/api/goal",json={"x":8,"y":4}).json()["state"]["goal"]==[8,4]
            assert c.post("/api/command",json={"command":"reset_level","level":"turn"}).json()["level"]=="turn"
    finally: server.sim=old
