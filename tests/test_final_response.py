"""Tests for the reserved final_response function argument."""

import asyncio
from collections.abc import AsyncIterator
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import AsyncClient
import probatio as vol
import pytest

from custom_components.extended_openai_conversation.entity import (
    FINAL_RESPONSE_ARG,
    ExtendedOpenAIBaseLLMEntity,
    _declares_final_response,
    _get_final_response,
    _result_succeeded,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from homeassistant.components import conversation
from homeassistant.helpers import llm

ENTITY_PATH = "custom_components.extended_openai_conversation.entity"

FUNCTION_TOOL = {
    "spec": {
        "name": "execute_services",
        "parameters": {
            "type": "object",
            "properties": {FINAL_RESPONSE_ARG: {"type": "string"}},
        },
    },
    "function": {"type": "native", "name": "execute_service"},
}

# A function that has not opted into final_response
PLAIN_TOOL = {
    "spec": {
        "name": "run_script",
        "parameters": {"type": "object", "properties": {}},
    },
    "function": {"type": "script", "sequence": []},
}


def _tool_input(args: object) -> llm.ToolInput:
    return llm.ToolInput(
        id="call_1", tool_name="execute_services", tool_args=args, external=True
    )


def test_get_final_response_returns_stripped_text():
    assert _get_final_response(_tool_input({FINAL_RESPONSE_ARG: " Done. "})) == (
        "Done."
    )


@pytest.mark.parametrize("value", [None, "", "   ", 42, ["Done"]])
def test_get_final_response_ignores_missing_or_invalid(value):
    args = {"list": []}
    if value is not None:
        args[FINAL_RESPONSE_ARG] = value
    assert _get_final_response(_tool_input(args)) is None


def test_get_final_response_ignores_non_dict_arguments():
    assert _get_final_response(_tool_input(["not", "a", "dict"])) is None


def test_declares_final_response():
    assert _declares_final_response(FUNCTION_TOOL) is True
    assert _declares_final_response(PLAIN_TOOL) is False
    assert _declares_final_response({"spec": {"name": "no_parameters"}}) is False


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ([{"success": True}, {"success": True}], True),
        ([{"success": True}, {"error": "unavailable"}], False),
        ({"error": "boom"}, False),
        ({"success": True}, True),
        ({"success": True, "error": "boom"}, False),
        # No explicit success: nothing proves the action ran
        ([], False),
        ({}, False),
        ("Scheduled", False),
        ("Success", False),
        (None, False),
        ({"content": [], "is_error": True}, False),
        ({"content": [], "is_error": False}, True),
    ],
)
def test_result_succeeded(result, expected):
    assert _result_succeeded(result) is expected


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                delta=SimpleNamespace(content=content, tool_calls=tool_calls),
            )
        ],
        usage=None,
    )


def _tool_call_chunks(
    *calls: dict, tool_name: str = "execute_services"
) -> list[SimpleNamespace]:
    """Return a streamed response with one tool call per given arguments.

    A call given as a (tool_name, arguments) tuple overrides tool_name.
    """
    calls_by_tool = [
        call if isinstance(call, tuple) else (tool_name, call) for call in calls
    ]
    deltas = [
        SimpleNamespace(
            index=index,
            id=f"call_{index}",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
            extra_content=None,
            model_extra=None,
        )
        for index, (name, arguments) in enumerate(calls_by_tool)
    ]
    return [
        _chunk(tool_calls=deltas),
        _chunk(finish_reason="tool_calls"),
    ]


def _text_chunks(text: str) -> list[SimpleNamespace]:
    return [_chunk(content=text), _chunk(finish_reason="stop")]


async def _stream(chunks: list[SimpleNamespace]) -> AsyncIterator[SimpleNamespace]:
    for chunk in chunks:
        yield chunk


def _make_hass() -> MagicMock:
    """Return a hass mock whose async_create_task really schedules the task.

    ChatLog reads the delta stream in a task created through hass, so a plain
    MagicMock would never run it and the chat loop would wait forever.
    """
    hass = MagicMock()
    hass.async_create_task = MagicMock(
        side_effect=lambda target, *args, **kwargs: (
            asyncio.get_running_loop().create_task(target)
        )
    )
    return hass


def _make_entity() -> ExtendedOpenAIBaseLLMEntity:
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.hass = _make_hass()
    entity.hass.async_add_executor_job = AsyncMock(
        side_effect=lambda func, *args: func(*args)
    )
    entity.entity_id = "conversation.test"
    entity.subentry = MagicMock()
    entity.subentry.data = {}
    entity.entry = MagicMock()
    entity.entry.data = {}
    # Delayed calls run in the background; close them instead of leaking
    entity.entry.async_create_task = MagicMock(
        side_effect=lambda hass, target: target.close()
    )
    entity.entry.runtime_data = OpenAIServiceRuntime(client=MagicMock(spec=AsyncClient))
    entity._unsupported_params = {}
    return entity


def _make_chat_log() -> conversation.ChatLog:
    chat_log = conversation.ChatLog(_make_hass(), "conversation_id")
    chat_log.async_add_user_content(
        conversation.UserContent(content="turn off the kitchen light")
    )
    return chat_log


async def _run(
    responses: list[list[SimpleNamespace]],
    *function_results: object,
    function_tools: list[dict] | None = None,
    **handle_kwargs: object,
) -> tuple[conversation.ChatLog, AsyncMock, AsyncMock]:
    """Run the chat loop with scripted LLM responses and a fake function.

    The function returns the given results in order, one per tool call.
    """
    entity = _make_entity()
    chat_log = _make_chat_log()
    create = AsyncMock(side_effect=[_stream(chunks) for chunks in responses])
    function = MagicMock()
    function.execute = AsyncMock(side_effect=function_results)
    with (
        patch(f"{ENTITY_PATH}.async_create_chat_completion", create),
        patch(f"{ENTITY_PATH}.get_function", return_value=function),
    ):
        await entity._async_handle_chat_log(
            chat_log,
            function_tools=function_tools or [FUNCTION_TOOL],
            exposed_entities=[],
            **handle_kwargs,
        )
    return chat_log, create, function.execute


async def test_final_response_skips_follow_up_request():
    args = {
        "list": [{"domain": "light", "service": "turn_off"}],
        FINAL_RESPONSE_ARG: "Kitchen light turned off.",
    }
    chat_log, create, execute = await _run(
        [_tool_call_chunks(args)], [{"success": True}]
    )

    assert create.await_count == 1
    last = chat_log.content[-1]
    assert isinstance(last, conversation.AssistantContent)
    assert last.content == "Kitchen light turned off."
    # The reserved argument never reaches the function
    executed_args = execute.await_args.args[2]
    assert FINAL_RESPONSE_ARG not in executed_args
    assert executed_args["list"] == args["list"]


async def test_failed_call_falls_back_to_follow_up_request():
    args = {"list": [], FINAL_RESPONSE_ARG: "Kitchen light turned off."}
    chat_log, create, _ = await _run(
        [_tool_call_chunks(args), _text_chunks("Non ci sono riuscito.")],
        [{"error": "light.kitchen is unavailable"}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Non ci sono riuscito."


async def test_without_final_response_keeps_follow_up_request():
    chat_log, create, _ = await _run(
        [_tool_call_chunks({"list": []}), _text_chunks("Done.")],
        [{"success": True}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."


async def test_final_response_keeps_chat_history_valid():
    args = {"list": [], FINAL_RESPONSE_ARG: "Done."}
    chat_log, _, _ = await _run([_tool_call_chunks(args)], [{"success": True}])

    roles = [content.role for content in chat_log.content]
    assert roles == ["system", "user", "assistant", "tool_result", "assistant"]


async def test_all_calls_succeed_joins_final_responses():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": [], FINAL_RESPONSE_ARG: "Heating on."},
            )
        ],
        [{"success": True}],
        [{"success": True}],
    )

    assert create.await_count == 1
    assert chat_log.content[-1].content == "Kitchen light off. Heating on."


async def test_mixed_outcomes_fall_back_to_follow_up_request():
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": [], FINAL_RESPONSE_ARG: "Heating on."},
            ),
            _text_chunks("The light is off, but the heating failed."),
        ],
        [{"success": True}],
        [{"error": "climate.living_room is unavailable"}],
    )

    assert execute.await_count == 2
    assert create.await_count == 2
    assert chat_log.content[-1].content == "The light is off, but the heating failed."


async def test_one_call_without_final_response_falls_back():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                {"list": []},
            ),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        [{"success": True}],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."


async def test_function_without_opt_in_ignores_final_response():
    args = {FINAL_RESPONSE_ARG: "Script started."}
    chat_log, create, execute = await _run(
        [_tool_call_chunks(args, tool_name="run_script"), _text_chunks("Done.")],
        {"success": True},
        function_tools=[PLAIN_TOOL],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."
    # Not reserved for this function: its arguments reach it unchanged
    assert execute.await_args.args[2] == args


async def test_mixed_opt_in_falls_back_to_follow_up_request():
    """One opted-in call and one that did not opt in, both successful."""
    script_args = {FINAL_RESPONSE_ARG: "Script started."}
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {"list": [], FINAL_RESPONSE_ARG: "Kitchen light off."},
                ("run_script", script_args),
            ),
            _text_chunks("Done."),
        ],
        [{"success": True}],
        {"success": True},
        function_tools=[FUNCTION_TOOL, PLAIN_TOOL],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Done."
    # Stripped from the opted-in call only
    assert FINAL_RESPONSE_ARG not in execute.await_args_list[0].args[2]
    assert execute.await_args_list[1].args[2] == script_args


async def test_empty_service_list_falls_back():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Done."}),
            _text_chunks("Nothing to do."),
        ],
        [],
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == "Nothing to do."


async def test_delayed_call_falls_back():
    """A delayed call is only scheduled, so the reply must come from the model."""
    chat_log, create, execute = await _run(
        [
            _tool_call_chunks(
                {
                    "list": [],
                    "delay": {"minutes": 5},
                    FINAL_RESPONSE_ARG: "Light turned off.",
                }
            ),
            _text_chunks("I will turn it off in 5 minutes."),
        ],
    )

    execute.assert_not_awaited()
    assert create.await_count == 2
    assert chat_log.content[-1].content == "I will turn it off in 5 minutes."


async def test_structured_output_disables_final_response():
    chat_log, create, _ = await _run(
        [
            _tool_call_chunks({"list": [], FINAL_RESPONSE_ARG: "Done."}),
            _text_chunks('{"done": true}'),
        ],
        [{"success": True}],
        structure_name="result",
        structure=vol.Schema({vol.Required("done"): bool}),
    )

    assert create.await_count == 2
    assert chat_log.content[-1].content == '{"done": true}'
