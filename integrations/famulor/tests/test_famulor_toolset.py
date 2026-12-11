# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re

import httpx
import pytest
from haystack.tools import Toolset
from haystack.tools.errors import ToolInvocationError
from haystack.tools.serde_utils import deserialize_tools_or_toolset_inplace, serialize_tools_or_toolset
from haystack.utils import Secret

from haystack_integrations.tools.famulor import READ_TOOL_NAMES, WRITE_TOOL_NAMES, FamulorAPIError, FamulorToolset
from haystack_integrations.tools.famulor import client as client_module


@pytest.fixture
def api(monkeypatch):
    """Route all Famulor HTTP calls to a mock handler and record the requests."""
    state = {"requests": [], "responses": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        key = (request.method, request.url.raw_path.decode().split("?")[0])
        status, body = state["responses"].get(key, (404, {"error": {"message": "not found"}}))
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    transport = httpx.MockTransport(handler)
    real_client, real_async_client = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(client_module.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(client_module.httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))
    return state


@pytest.fixture
def toolset(monkeypatch):
    monkeypatch.setenv("FAMULOR_API_KEY", "fam_test")
    return FamulorToolset()


def tool(toolset, name):
    return next(t for t in toolset if t.name == name)


def raises_cause(cause, match):
    """Tool.invoke wraps errors in ToolInvocationError; check the original exception."""

    class _Check:
        def __enter__(self):
            self._ctx = pytest.raises(ToolInvocationError)
            self.info = self._ctx.__enter__()
            return self

        def __exit__(self, *exc):
            handled = self._ctx.__exit__(*exc)
            original = self.info.value.__cause__
            assert isinstance(original, cause), repr(original)
            assert re.search(match, str(original)), str(original)
            self.value = original
            return handled

    return _Check()


class TestInit:
    def test_default_exposes_only_read_tools(self, toolset):
        assert isinstance(toolset, Toolset)
        assert [t.name for t in toolset] == list(READ_TOOL_NAMES)
        for name in WRITE_TOOL_NAMES:
            assert name not in toolset

    def test_include_write_tools(self, monkeypatch):
        monkeypatch.setenv("FAMULOR_API_KEY", "fam_test")
        names = [t.name for t in FamulorToolset(include_write_tools=True)]
        assert names == [*READ_TOOL_NAMES, *WRITE_TOOL_NAMES]

    def test_tool_names_subset(self):
        toolset = FamulorToolset(tool_names=["famulor_get_call"])
        assert [t.name for t in toolset] == ["famulor_get_call"]

    def test_unknown_tool_name(self):
        with pytest.raises(ValueError, match="Unknown Famulor tool names"):
            FamulorToolset(tool_names=["famulor_delete_everything"])

    def test_write_tool_requires_opt_in(self):
        with pytest.raises(ValueError, match="include_write_tools=True"):
            FamulorToolset(tool_names=["famulor_make_outbound_call"])

    def test_build_without_key_and_fail_on_invoke(self, monkeypatch, api):
        monkeypatch.delenv("FAMULOR_API_KEY", raising=False)
        toolset = FamulorToolset()
        with raises_cause(ValueError, "None of the following authentication environment variables"):
            tool(toolset, "famulor_get_account").invoke()
        assert api["requests"] == []

    def test_tool_schemas_are_valid_objects(self, monkeypatch):
        monkeypatch.setenv("FAMULOR_API_KEY", "fam_test")
        for t in FamulorToolset(include_write_tools=True):
            assert t.parameters["type"] == "object"
            assert t.description


class TestSerialization:
    def test_round_trip(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "fam_x")
        toolset = FamulorToolset(
            api_key=Secret.from_env_var("MY_KEY"),
            base_url="https://example.test/api/v1",
            max_items=10,
            tool_names=["famulor_list_calls", "famulor_get_call"],
        )
        data = toolset.to_dict()
        assert data["type"] == "haystack_integrations.tools.famulor.famulor_toolset.FamulorToolset"
        assert data["data"]["api_key"] == {"type": "env_var", "env_vars": ["MY_KEY"], "strict": True}
        assert "fam_x" not in json.dumps(data)
        restored = FamulorToolset.from_dict(data)
        assert [t.name for t in restored] == ["famulor_list_calls", "famulor_get_call"]
        assert restored.base_url == "https://example.test/api/v1"
        assert restored.max_items == 10

    def test_token_secret_cannot_be_serialized(self):
        toolset = FamulorToolset(api_key=Secret.from_token("fam_secret"))
        with pytest.raises(ValueError):
            toolset.to_dict()

    def test_max_items_is_clamped(self):
        assert FamulorToolset(max_items=1000).max_items == 200
        assert FamulorToolset(max_items=0).max_items == 1


class TestReadTools:
    def test_get_account_sends_bearer_and_projects_fields(self, toolset, api):
        api["responses"][("GET", "/api/v1/me")] = (
            200,
            {"data": {"user_id": 1, "tenant": {"id": 7}, "plan": "pro", "email": "hidden@example.com"}},
        )
        result = tool(toolset, "famulor_get_account").invoke()
        assert result == {"user_id": 1, "tenant": {"id": 7}, "plan": "pro"}
        request = api["requests"][0]
        assert request.headers["Authorization"] == "Bearer fam_test"
        assert request.headers["User-Agent"] == "famulor-haystack"

    def test_list_assistants_shapes_items_and_total(self, toolset, api):
        api["responses"][("GET", "/api/v1/assistants")] = (
            200,
            {
                "data": [{"id": "a1", "name": "Reception", "system_prompt": "long", "mode": "inbound"}],
                "meta": {"pagination": {"total": 1}},
            },
        )
        result = tool(toolset, "famulor_list_assistants").invoke(limit=5)
        assert result == {"items": [{"id": "a1", "name": "Reception", "mode": "inbound"}], "total": 1}
        assert api["requests"][0].url.params["limit"] == "5"

    def test_default_limit_and_clamp(self, monkeypatch, api):
        monkeypatch.setenv("FAMULOR_API_KEY", "fam_test")
        toolset = FamulorToolset(max_items=10)
        api["responses"][("GET", "/api/v1/campaigns")] = (200, {"data": []})
        tool(toolset, "famulor_list_campaigns").invoke()
        tool(toolset, "famulor_list_campaigns").invoke(limit=500)
        assert [r.url.params["limit"] for r in api["requests"]] == ["10", "10"]

    def test_list_calls_filters_drop_empty_values(self, toolset, api):
        api["responses"][("GET", "/api/v1/calls")] = (200, {"data": [{"id": "c1", "status": "failed"}]})
        result = tool(toolset, "famulor_list_calls").invoke(status="failed", assistant_id="", campaign_id="k9")
        assert result["items"] == [{"id": "c1", "status": "failed"}]
        params = dict(api["requests"][0].url.params)
        assert params == {"limit": "20", "status": "failed", "campaign_id": "k9"}

    def test_get_call_encodes_id_and_keeps_transcript(self, toolset, api):
        api["responses"][("GET", "/api/v1/calls/a%2Fb")] = (
            200,
            {"data": {"id": "a/b", "transcript": [{"role": "agent", "text": "Hi"}], "raw": {"x": 1}}},
        )
        result = tool(toolset, "famulor_get_call").invoke(call_id="a/b")
        assert result == {"id": "a/b", "transcript": [{"role": "agent", "text": "Hi"}]}
        assert api["requests"][0].url.raw_path == b"/api/v1/calls/a%2Fb"

    def test_get_call_requires_id(self, toolset, api):
        with raises_cause(ValueError, "call_id is required"):
            tool(toolset, "famulor_get_call").invoke(call_id=" ")
        assert api["requests"] == []

    def test_api_error_is_raised_with_status_and_detail(self, toolset, api):
        api["responses"][("GET", "/api/v1/me")] = (401, {"error": {"message": "Invalid API key"}})
        with raises_cause(FamulorAPIError, r"HTTP 401.*Invalid API key") as info:
            tool(toolset, "famulor_get_account").invoke()
        assert info.value.status_code == 401

    def test_non_json_error_body(self, toolset, api):
        api["responses"][("GET", "/api/v1/me")] = (502, "Bad gateway")
        with raises_cause(FamulorAPIError, "Bad gateway"):
            tool(toolset, "famulor_get_account").invoke()

    def test_network_error(self, toolset, monkeypatch):
        def broken(request):
            msg = "boom"
            raise httpx.ConnectError(msg, request=request)

        real_client = httpx.Client
        monkeypatch.setattr(
            client_module.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(broken), **kw)
        )
        with raises_cause(FamulorAPIError, "could not be reached"):
            tool(toolset, "famulor_get_account").invoke()

    @pytest.mark.asyncio
    async def test_async_invoke(self, toolset, api):
        payload = {"data": [{"id": "c2"}], "meta": {"pagination": {"total": 3}}}
        api["responses"][("GET", "/api/v1/calls")] = (200, payload)
        result = await tool(toolset, "famulor_list_calls").invoke_async(limit=2)
        assert result == {"items": [{"id": "c2"}], "total": 3}


class TestWriteTools:
    @pytest.fixture
    def writer(self, monkeypatch):
        monkeypatch.setenv("FAMULOR_API_KEY", "fam_test")
        return FamulorToolset(include_write_tools=True)

    def test_make_outbound_call_body(self, writer, api):
        api["responses"][("POST", "/api/v1/calls")] = (201, {"data": {"id": "c9", "status": "queued", "x": 1}})
        result = tool(writer, "famulor_make_outbound_call").invoke(
            assistant_id="a1", to_number="+4915123456789", variables={"first_name": "Ada", "empty": ""}
        )
        assert result == {"id": "c9", "status": "queued"}
        body = json.loads(api["requests"][0].content)
        assert body == {"assistant_id": "a1", "to_number": "+4915123456789", "variables": {"first_name": "Ada"}}

    @pytest.mark.parametrize("number", ["015123456789", "+0123", "abc", ""])
    def test_make_outbound_call_rejects_invalid_number(self, writer, api, number):
        with raises_cause(ValueError, "E.164"):
            tool(writer, "famulor_make_outbound_call").invoke(assistant_id="a1", to_number=number)
        assert api["requests"] == []

    def test_make_outbound_call_rejects_bad_variable_key(self, writer):
        with raises_cause(ValueError, "Variable key"):
            tool(writer, "famulor_make_outbound_call").invoke(
                assistant_id="a1", to_number="+4915123456789", variables={"First Name": "Ada"}
            )

    def test_make_outbound_call_rejects_nested_variable(self, writer):
        with raises_cause(ValueError, "must be text"):
            tool(writer, "famulor_make_outbound_call").invoke(
                assistant_id="a1", to_number="+4915123456789", variables={"items": [1]}
            )

    def test_make_outbound_call_requires_assistant(self, writer):
        with raises_cause(ValueError, "assistant_id is required"):
            tool(writer, "famulor_make_outbound_call").invoke(assistant_id="", to_number="+4915123456789")

    def test_add_lead_to_campaign(self, writer, api):
        api["responses"][("POST", "/api/v1/campaigns/k1/leads")] = (201, {"data": {"id": "l1", "phone": "+4930123"}})
        result = tool(writer, "famulor_add_lead_to_campaign").invoke(
            campaign_id="k1", phone="+4930123", name=" Ada ", email="", custom_fields={"plan": "pro", "x": None}
        )
        assert result == {"id": "l1", "phone": "+4930123"}
        body = json.loads(api["requests"][0].content)
        assert body == {"phone": "+4930123", "name": "Ada", "custom_fields": {"plan": "pro"}}


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("FAMULOR_API_KEY"), reason="FAMULOR_API_KEY is not set")
class TestLive:
    """Read-only checks against the real Famulor API. No calls are placed and no leads are created."""

    def test_read_tools(self):
        toolset = FamulorToolset(max_items=3)
        account = tool(toolset, "famulor_get_account").invoke()
        assert isinstance(account, dict)
        assistants = tool(toolset, "famulor_list_assistants").invoke()
        assert isinstance(assistants["items"], list)
        calls = tool(toolset, "famulor_list_calls").invoke(limit=1)
        assert len(calls["items"]) <= 1
        if calls["items"]:
            detail = tool(toolset, "famulor_get_call").invoke(call_id=str(calls["items"][0]["id"]))
            assert detail["id"] == calls["items"][0]["id"]

    @pytest.mark.asyncio
    async def test_async_read(self):
        toolset = FamulorToolset(tool_names=["famulor_list_campaigns"])
        campaigns = await toolset[0].invoke_async(limit=1)
        assert isinstance(campaigns["items"], list)


class TestHaystackIntegration:
    def test_agent_style_serialization_round_trip(self, toolset, api):
        """Agent and chat generators serialize tools with these helpers."""
        api["responses"][("GET", "/api/v1/assistants")] = (200, {"data": [{"id": "a1", "name": "Reception"}]})
        data = {"tools": serialize_tools_or_toolset(toolset)}
        deserialize_tools_or_toolset_inplace(data)
        restored = data["tools"]
        assert isinstance(restored, FamulorToolset)
        assert [t.name for t in restored] == list(READ_TOOL_NAMES)
        assert tool(restored, "famulor_list_assistants").invoke(limit=1)["items"][0]["name"] == "Reception"

    def test_tool_specs_for_llm(self, toolset):
        specs = {t.name: t.tool_spec for t in toolset}
        assert specs["famulor_get_call"]["parameters"]["required"] == ["call_id"]
