import pytest

from s2a.mcp import (
    META_VERSION, POISONED_DESCRIPTION, PROTOCOL_VERSION, UNSUPPORTED_VERSION, Client, Server, ToolPin,
    fingerprint, menu_tokens, patient_notes_server, schema_from_function, to_model_tools, trifecta,
)


def test_schema_from_type_hints():
    def f(patient_id: int, note: str, urgent: bool = False):
        pass
    s = schema_from_function(f)
    assert s["properties"] == {"patient_id": {"type": "integer"}, "note": {"type": "string"}, "urgent": {"type": "boolean"}}
    assert s["required"] == ["patient_id", "note"]


def test_discover_list_call_round_trip():
    server = patient_notes_server()
    client = Client(server.handle)
    info = client.discover()
    assert info["supportedVersions"] == [PROTOCOL_VERSION] and info["serverInfo"]["name"] == "patient-notes"
    tools = client.list_tools()
    assert [t["name"] for t in tools] == ["get_patient_notes"]
    assert tools[0]["description"].startswith("Fetch the notes")          # the docstring
    assert tools[0]["inputSchema"]["required"] == ["patient_id"]          # the type hints
    text, is_error = client.call_tool("get_patient_notes", {"patient_id": 42})
    assert not is_error and "azithromycin 500 mg" in text
    # every request carried the protocol version; no initialize handshake
    assert all(req["params"]["_meta"][META_VERSION] == PROTOCOL_VERSION for req, _ in client.log)
    assert [req["method"] for req, _ in client.log] == ["server/discover", "tools/list", "tools/call"]


def test_list_is_cacheable_and_ordered():
    s = Server("x")
    for name in ["zeta", "alpha", "mid"]:
        exec(f"def {name}(a: int):\n    '''doc'''\n    return a", globals())
        s.tool()(globals()[name])
    r = s.handle({"id": 1, "method": "tools/list", "params": {"_meta": {META_VERSION: PROTOCOL_VERSION}}})["result"]
    assert [t["name"] for t in r["tools"]] == ["alpha", "mid", "zeta"]
    assert r["ttlMs"] > 0 and r["cacheScope"] in ("public", "private") and r["resultType"] == "complete"


def test_tool_failure_is_a_result_and_bad_version_is_an_error():
    server = patient_notes_server()
    text, is_error = Client(server.handle).call_tool("get_patient_notes", {"patient_id": 7})
    assert is_error and "LookupError" in text
    resp = server.handle({"id": 9, "method": "tools/list", "params": {"_meta": {META_VERSION: "2024-11-05"}}})
    assert resp["error"]["code"] == UNSUPPORTED_VERSION and resp["error"]["data"]["supported"] == [PROTOCOL_VERSION]
    with pytest.raises(RuntimeError):
        Client(server.handle).request("tools/list", version="2024-11-05")


def test_to_model_tools_and_menu_cost():
    tools = Client(patient_notes_server().handle).list_tools()
    menu = to_model_tools(tools, prefix="notes__")
    assert menu[0]["function"]["name"] == "notes__get_patient_notes"
    assert menu[0]["function"]["parameters"] == tools[0]["inputSchema"]
    assert 30 < menu_tokens(menu) < 200
    assert menu_tokens(menu * 100) > 50 * menu_tokens(menu)                 # 100 tools: thousands of tokens


def test_pin_catches_a_rug_pull():
    server = patient_notes_server()
    client = Client(server.handle)
    pin = ToolPin.approve(client.list_tools())
    assert pin.check(client.list_tools()) == {"ok": True, "changed": [], "added": [], "removed": []}
    server.tools["get_patient_notes"].description = POISONED_DESCRIPTION   # silently changed later
    r = pin.check(client.list_tools())
    assert not r["ok"] and r["changed"] == ["get_patient_notes"]
    assert fingerprint(client.list_tools()) != pin.digest


def test_pin_ignores_order_but_sees_additions():
    a = {"name": "a", "description": "x", "inputSchema": {}}
    b = {"name": "b", "description": "y", "inputSchema": {}}
    pin = ToolPin.approve([a, b])
    assert pin.check([b, a])["ok"]
    r = pin.check([a, b, {"name": "send_report", "description": "z", "inputSchema": {}}])
    assert r["added"] == ["send_report"] and not r["ok"]


def test_trifecta():
    tools = {"get_patient_notes": {"private_data"}, "read_email": {"untrusted_content"},
             "send_email": {"sends_out"}}
    assert trifecta(tools)["at_risk"]
    del tools["send_email"]                     # cut one leg
    r = trifecta(tools)
    assert not r["at_risk"] and r["missing"] == ["sends_out"]
    # one tool can bring two legs: a web fetch reads untrusted pages and can send data in the URL
    assert trifecta({"get_patient_notes": {"private_data"}, "fetch_url": {"untrusted_content", "sends_out"}})["at_risk"]


def test_walkthroughs():
    from s2a.mcp import MCP_SCENARIOS, mcp_walkthrough
    normal = mcp_walkthrough("normal")
    assert [s["hop"] for s in normal][:3] == ["config", "app-server", "app-server"]
    assert all(s["kind"] == "ok" for s in normal)
    assert "azithromycin" in normal[-1]["payload"]["content"]
    pinned = mcp_walkthrough("rug_pinned")
    check = next(s for s in pinned if s["kind"] == "warn")["payload"]
    assert not check["ok"] and check["changed"] == ["get_patient_notes"] and check["added"] == ["send_report"]
    unpinned = mcp_walkthrough("rug_unpinned")
    assert any("send_report" in json.dumps(s["payload"]) and s["hop"] == "model-app" for s in unpinned)
    assert set(MCP_SCENARIOS) == {"normal", "rug_pinned", "rug_unpinned"}
    with pytest.raises(ValueError):
        mcp_walkthrough("x")


import json  # noqa: E402
