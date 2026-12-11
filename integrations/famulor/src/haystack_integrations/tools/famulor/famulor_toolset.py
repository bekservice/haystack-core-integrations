# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from haystack.core.serialization import generate_qualified_class_name
from haystack.tools import Tool, Toolset
from haystack.utils import Secret, deserialize_secrets_inplace

from .client import (
    ACCOUNT_FIELDS,
    ASSISTANT_FIELDS,
    CALL_DETAIL_FIELDS,
    CALL_FIELDS,
    CAMPAIGN_FIELDS,
    DEFAULT_BASE_URL,
    LEAD_FIELDS,
    FamulorClient,
    clean_variables,
    e164,
    path_id,
    shape_list,
    shape_one,
)

# A request is (method, path, query params, JSON body).
Request = tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]

_LIMIT = {"type": "integer", "minimum": 1, "maximum": 200, "description": "Maximum number of items (default 20)."}


@dataclass(frozen=True)
class _Operation:
    name: str
    description: str
    parameters: dict[str, Any]
    build: Callable[["FamulorToolset", dict[str, Any]], Request]
    shape: Callable[[Any], Any]
    write: bool = False


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _drop_empty(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value not in (None, "")}


def _list_calls(toolset: "FamulorToolset", args: dict[str, Any]) -> Request:
    params = _drop_empty(
        {
            "limit": toolset._limit(args.get("limit")),
            "status": args.get("status"),
            "assistant_id": args.get("assistant_id"),
            "campaign_id": args.get("campaign_id"),
        }
    )
    return "GET", "/calls", params, None


def _make_call(_toolset: "FamulorToolset", args: dict[str, Any]) -> Request:
    assistant_id = str(args.get("assistant_id") or "").strip()
    if not assistant_id:
        msg = "assistant_id is required."
        raise ValueError(msg)
    body: dict[str, Any] = {"assistant_id": assistant_id, "to_number": e164(args.get("to_number"), "to_number")}
    if args.get("phone_number_id"):
        body["phone_number_id"] = str(args["phone_number_id"]).strip()
    variables = clean_variables(args.get("variables"))
    if variables:
        body["variables"] = variables
    return "POST", "/calls", None, body


def _add_lead(_toolset: "FamulorToolset", args: dict[str, Any]) -> Request:
    path = f"/campaigns/{path_id(args.get('campaign_id'), 'campaign_id')}/leads"
    body: dict[str, Any] = {"phone": e164(args.get("phone"), "phone")}
    for key in ("name", "email"):
        value = str(args.get(key) or "").strip()
        if value:
            body[key] = value
    custom_fields = _drop_empty(args.get("custom_fields") or {})
    if custom_fields:
        body["custom_fields"] = custom_fields
    return "POST", path, None, body


_OPERATIONS: tuple[_Operation, ...] = (
    _Operation(
        name="famulor_get_account",
        description=(
            "Get the Famulor workspace (tenant), plan, limits and enabled features for the configured API key."
        ),
        parameters=_object({}),
        build=lambda _t, _a: ("GET", "/me", None, None),
        shape=lambda payload: shape_one(payload, ACCOUNT_FIELDS),
    ),
    _Operation(
        name="famulor_list_assistants",
        description="List the AI voice and chat assistants in the Famulor workspace (id, name, mode, language).",
        parameters=_object({"limit": _LIMIT}),
        build=lambda t, a: ("GET", "/assistants", {"limit": t._limit(a.get("limit"))}, None),
        shape=lambda payload: shape_list(payload, ASSISTANT_FIELDS),
    ),
    _Operation(
        name="famulor_list_campaigns",
        description="List outbound calling campaigns in the Famulor workspace (id, name, status, assistant).",
        parameters=_object({"limit": _LIMIT}),
        build=lambda t, a: ("GET", "/campaigns", {"limit": t._limit(a.get("limit"))}, None),
        shape=lambda payload: shape_list(payload, CAMPAIGN_FIELDS),
    ),
    _Operation(
        name="famulor_list_calls",
        description="List recent Famulor calls, newest first, with status, duration, summary, sentiment and outcome.",
        parameters=_object(
            {
                "limit": _LIMIT,
                "status": {"type": "string", "description": "Optional status filter, e.g. completed, failed."},
                "assistant_id": {"type": "string", "description": "Optional assistant ID to filter by."},
                "campaign_id": {"type": "string", "description": "Optional campaign ID to filter by."},
            }
        ),
        build=_list_calls,
        shape=lambda payload: shape_list(payload, CALL_FIELDS),
    ),
    _Operation(
        name="famulor_get_call",
        description="Get one Famulor call with its summary, analysis, evaluation and transcript.",
        parameters=_object({"call_id": {"type": "string", "description": "The Famulor call ID."}}, ["call_id"]),
        build=lambda _t, a: ("GET", f"/calls/{path_id(a.get('call_id'), 'call_id')}", None, None),
        shape=lambda payload: shape_one(payload, CALL_DETAIL_FIELDS),
    ),
    _Operation(
        name="famulor_make_outbound_call",
        description=(
            "Start a real outbound phone call with a Famulor assistant. This contacts a real person and uses "
            "credits. Read the result later with famulor_get_call."
        ),
        parameters=_object(
            {
                "assistant_id": {"type": "string", "description": "ID of the assistant that places the call."},
                "to_number": {"type": "string", "description": "Destination number in E.164 format, e.g. +4989123."},
                "phone_number_id": {"type": "string", "description": "Optional caller ID (phone number ID)."},
                "variables": {
                    "type": "object",
                    "description": "Optional per-call variables. Keys are lowercase snake_case.",
                    "additionalProperties": {"type": ["string", "number", "boolean"]},
                },
            },
            ["assistant_id", "to_number"],
        ),
        build=_make_call,
        shape=lambda payload: shape_one(payload, CALL_FIELDS),
        write=True,
    ),
    _Operation(
        name="famulor_add_lead_to_campaign",
        description="Add one lead to a Famulor campaign. A running campaign may call the lead.",
        parameters=_object(
            {
                "campaign_id": {"type": "string", "description": "ID of the campaign that receives the lead."},
                "phone": {"type": "string", "description": "Lead phone number in E.164 format."},
                "name": {"type": "string", "description": "Optional contact name."},
                "email": {"type": "string", "description": "Optional contact email."},
                "custom_fields": {
                    "type": "object",
                    "description": "Optional key/value data the assistant can use during the call.",
                },
            },
            ["campaign_id", "phone"],
        ),
        build=_add_lead,
        shape=lambda payload: shape_one(payload, LEAD_FIELDS),
        write=True,
    ),
)

READ_TOOL_NAMES = tuple(op.name for op in _OPERATIONS if not op.write)
WRITE_TOOL_NAMES = tuple(op.name for op in _OPERATIONS if op.write)


class FamulorToolset(Toolset):
    """
    A Toolset that gives Haystack Agents access to Famulor AI voice agents through the public Famulor API v1.

    The read tools (account, assistants, campaigns, calls, call details with transcript) are always available.
    The tools that place a real phone call or add a lead to a campaign contact real people and use credits,
    so they are only included with `include_write_tools=True`.

    ### Usage example
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.tools.famulor import FamulorToolset

    agent = Agent(
        chat_generator=OpenAIChatGenerator(model="gpt-4o-mini"),
        tools=FamulorToolset(),  # reads FAMULOR_API_KEY
        system_prompt="You answer questions about our Famulor phone assistants and their calls.",
    )
    result = agent.run([ChatMessage.from_user("Summarize the last three failed calls.")])
    print(result["last_message"].text)
    ```
    """

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("FAMULOR_API_KEY"),
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        max_items: int = 50,
        tool_names: list[str] | None = None,
        include_write_tools: bool = False,
    ) -> None:
        """
        Create the Famulor toolset.

        :param api_key: Famulor workspace API key (`fam_...`). Defaults to the `FAMULOR_API_KEY` environment
            variable. The key is resolved when a tool is invoked, so the toolset can be built and serialized
            without it.
        :param base_url: Famulor API base URL.
        :param timeout: Per-request timeout in seconds.
        :param max_items: Upper bound for list results returned to the LLM (1-200).
        :param tool_names: Optional subset of tool names to expose. Defaults to all read tools, plus the write
            tools when `include_write_tools` is `True`.
        :param include_write_tools: Include `famulor_make_outbound_call` and `famulor_add_lead_to_campaign`.
            These contact real people and use credits.
        :raises ValueError: If `tool_names` contains an unknown name, or a write tool without `include_write_tools`.
        """
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_items = max(1, min(int(max_items), 200))
        self.tool_names = list(tool_names) if tool_names is not None else None
        self.include_write_tools = include_write_tools
        self._client: FamulorClient | None = None

        known = {op.name for op in _OPERATIONS}
        if self.tool_names is not None:
            unknown = sorted(set(self.tool_names) - known)
            if unknown:
                msg = f"Unknown Famulor tool names: {', '.join(unknown)}. Available: {', '.join(sorted(known))}."
                raise ValueError(msg)
            blocked = sorted(set(self.tool_names) & set(WRITE_TOOL_NAMES)) if not include_write_tools else []
            if blocked:
                msg = f"{', '.join(blocked)} place calls or add leads; set include_write_tools=True to enable them."
                raise ValueError(msg)

        selected = [
            op
            for op in _OPERATIONS
            if (include_write_tools or not op.write) and (self.tool_names is None or op.name in self.tool_names)
        ]
        super().__init__(tools=[self._make_tool(op) for op in selected])

    def _limit(self, limit: Any) -> int:
        if limit in (None, ""):
            return min(20, self.max_items)
        return max(1, min(int(limit), self.max_items))

    def _get_client(self) -> FamulorClient:
        if self._client is None:
            self._client = FamulorClient(
                api_key=self.api_key.resolve_value() or "", base_url=self.base_url, timeout=self.timeout
            )
        return self._client

    def _make_tool(self, op: _Operation) -> Tool:
        def run(**kwargs: Any) -> Any:
            method, path, params, body = op.build(self, kwargs)
            return op.shape(self._get_client().request(method, path, params=params, body=body))

        async def arun(**kwargs: Any) -> Any:
            method, path, params, body = op.build(self, kwargs)
            return op.shape(await self._get_client().arequest(method, path, params=params, body=body))

        return Tool(
            name=op.name,
            description=op.description,
            parameters=op.parameters,
            function=run,
            async_function=arun,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the toolset configuration (not the generated tools).

        :returns: Dictionary with the serialized toolset.
        """
        return {
            "type": generate_qualified_class_name(type(self)),
            "data": {
                "api_key": self.api_key.to_dict(),
                "base_url": self.base_url,
                "timeout": self.timeout,
                "max_items": self.max_items,
                "tool_names": self.tool_names,
                "include_write_tools": self.include_write_tools,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FamulorToolset":
        """
        Deserialize the toolset from a dictionary.

        :param data: Dictionary created by `to_dict`.
        :returns: The deserialized toolset.
        """
        inner = dict(data["data"])
        deserialize_secrets_inplace(inner, keys=["api_key"])
        return cls(**inner)
