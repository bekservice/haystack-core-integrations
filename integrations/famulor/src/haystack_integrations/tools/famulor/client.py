# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "https://app.famulor.io/api/v1"

_E164 = re.compile(r"^\+[1-9]\d{1,14}$")
_VARIABLE_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

# Compact projections keep large Famulor objects (assistant prompts, raw provider data) out of the LLM context.
ACCOUNT_FIELDS = ("user_id", "tenant", "plan", "limits", "features", "display_currency")
ASSISTANT_FIELDS = (
    "id",
    "name",
    "is_active",
    "mode",
    "primary_language",
    "secondary_languages",
    "timezone",
    "tags",
    "outbound_phone_number_id",
    "created_at",
    "updated_at",
)
CAMPAIGN_FIELDS = ("id", "name", "status", "channel", "assistant_id", "started_at", "completed_at", "created_at")
CALL_FIELDS = (
    "id",
    "status",
    "direction",
    "assistant_id",
    "lead_id",
    "from_number",
    "to_number",
    "duration_sec",
    "started_at",
    "ended_at",
    "summary",
    "sentiment",
    "success",
    "engagement_outcome",
    "created_at",
)
CALL_DETAIL_FIELDS = (*CALL_FIELDS, "analysis", "evaluation", "transcript", "failure")
LEAD_FIELDS = ("id", "phone", "name", "email", "status")


class FamulorAPIError(Exception):
    """
    Raised when the Famulor API returns an error or cannot be reached.

    :param message: A short description of the failure.
    :param status_code: The HTTP status code, when the API answered.
    :param detail: The error detail returned by the API, when available.
    """

    def __init__(self, message: str, status_code: int | None = None, detail: Any = None) -> None:
        self.status_code = status_code
        self.detail = detail
        text = message if status_code is None else f"{message} (HTTP {status_code})"
        if detail:
            text = f"{text}: {detail}"
        super().__init__(text)


def pick(item: Any, fields: tuple[str, ...]) -> Any:
    """Keep only the given fields of an API object and drop empty values."""
    if not isinstance(item, dict):
        return item
    return {key: item[key] for key in fields if item.get(key) is not None}


def shape_list(payload: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    """Turn a paginated Famulor list response into `{"items": [...], "total": n}`."""
    items = payload.get("data") if isinstance(payload, dict) else None
    result: dict[str, Any] = {"items": [pick(item, fields) for item in (items or [])]}
    pagination = ((payload.get("meta") or {}).get("pagination") or {}) if isinstance(payload, dict) else {}
    if "total" in pagination:
        result["total"] = pagination["total"]
    return result


def shape_one(payload: Any, fields: tuple[str, ...]) -> Any:
    """Unwrap a single Famulor object from its `data` envelope and keep the given fields."""
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    return pick(data, fields)


def path_id(value: Any, label: str) -> str:
    """Validate and URL-encode an ID used in a request path."""
    cleaned = str(value or "").strip()
    if not cleaned:
        msg = f"{label} is required."
        raise ValueError(msg)
    return quote(cleaned, safe="")


def e164(value: Any, label: str) -> str:
    """Validate a phone number in E.164 format."""
    phone = str(value or "").strip()
    if not _E164.match(phone):
        msg = f"{label} must be an E.164 number, for example +4915123456789."
        raise ValueError(msg)
    return phone


def clean_variables(variables: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate per-call variables: lowercase snake_case keys and scalar values."""
    if not variables:
        return None
    cleaned: dict[str, Any] = {}
    for key, value in variables.items():
        if not _VARIABLE_KEY.match(str(key)):
            msg = (
                f"Variable key '{key}' must start with a lowercase letter and contain only lowercase letters, "
                "digits and underscores (max 64 characters)."
            )
            raise ValueError(msg)
        if value is None or value == "":
            continue
        if not isinstance(value, str | int | float | bool):
            msg = f"Variable '{key}' must be text, a number or true/false."
            raise ValueError(msg)
        cleaned[str(key)] = value
    return cleaned or None


def _error_detail(response: httpx.Response) -> Any:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return error.get("message") or error
        return error or body.get("message") or body
    return body


class FamulorClient:
    """
    Minimal HTTP client for the public Famulor API v1, used by the Famulor tools.

    :param api_key: Famulor workspace API key (`fam_...`), already resolved.
    :param base_url: API base URL.
    :param timeout: Per-request timeout in seconds.
    """

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 30.0) -> None:
        if not api_key:
            msg = "A Famulor API key is required. Set FAMULOR_API_KEY or pass api_key."
            raise ValueError(msg)
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "famulor-haystack",
        }

    @staticmethod
    def _handle(response: httpx.Response) -> Any:
        if response.status_code >= 400:  # noqa: PLR2004
            msg = "Famulor API request failed"
            raise FamulorAPIError(msg, response.status_code, _error_detail(response))
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as error:
            msg = "Famulor API returned a response that is not JSON"
            raise FamulorAPIError(msg, response.status_code) from error

    def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        """Send a request and return the decoded JSON body."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(
                    method, f"{self.base_url}{path}", headers=self._headers(), params=params, json=body
                )
        except httpx.RequestError as error:
            msg = "Famulor API could not be reached"
            raise FamulorAPIError(msg, detail=str(error)) from error
        return self._handle(response)

    async def arequest(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        """Send a request asynchronously and return the decoded JSON body."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.request(
                    method, f"{self.base_url}{path}", headers=self._headers(), params=params, json=body
                )
        except httpx.RequestError as error:
            msg = "Famulor API could not be reached"
            raise FamulorAPIError(msg, detail=str(error)) from error
        return self._handle(response)
