import asyncio
from unittest.mock import patch

from mcp import Client

from src import mcp_server


def test_tool_list_and_calls():
    async def run():
        with (
            patch.object(
                mcp_server.blend_service,
                "get_history",
                return_value=[{"グアテマラ": 1.0, "美味しさ": 8.0}],
            ),
            patch.object(
                mcp_server.blend_service,
                "suggest_blends",
                return_value=[
                    {
                        "ratios": {
                            "グアテマラ": 0.25,
                            "マンデリン": 0.25,
                            "ブラジル": 0.25,
                            "タンザニア": 0.25,
                        },
                        "prediction": 7.5,
                        "std": 0.5,
                    }
                ],
            ),
            patch.object(
                mcp_server.blend_service,
                "predict_blend",
                return_value={"prediction": 7.5, "std": 0.5},
            ),
        ):
            async with Client(mcp_server.mcp) as client:
                tools = await client.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "get_history",
                    "suggest_blends",
                    "predict_blend",
                    "record_rating",
                }

                history = await client.call_tool("get_history")
                assert history.is_error is False
                assert history.structured_content["result"][0]["美味しさ"] == 8.0

                suggestions = await client.call_tool(
                    "suggest_blends",
                    {"num_candidates": 1},
                )
                assert suggestions.is_error is False
                assert suggestions.structured_content["result"][0]["prediction"] == 7.5

                prediction = await client.call_tool(
                    "predict_blend",
                    {"ratios": {"グアテマラ": 1.0}},
                )
                assert prediction.is_error is False
                assert prediction.structured_content["prediction"] == 7.5

                with patch.object(
                    mcp_server.blend_service,
                    "record_rating",
                    return_value=None,
                ) as record:
                    saved = await client.call_tool(
                        "record_rating",
                        {
                            "ratios": {"グアテマラ": 1.0},
                            "rating": 8.0,
                        },
                    )
                    assert saved.is_error is False
                    assert saved.structured_content["result"] == "評価を保存しました。"
                    record.assert_called_once_with(
                        {"グアテマラ": 1.0},
                        8.0,
                    )

    asyncio.run(run())


def test_record_rating_input_error_is_tool_error():
    async def run():
        with patch.object(
            mcp_server.blend_service,
            "record_rating",
            side_effect=ValueError("評価は1〜10で指定してください。"),
        ):
            async with Client(mcp_server.mcp) as client:
                result = await client.call_tool(
                    "record_rating",
                    {
                        "ratios": {"グアテマラ": 1.0},
                        "rating": 11.0,
                    },
                )
                assert result.is_error is True
                assert "評価は1〜10で指定してください。" in result.content[0].text

    asyncio.run(run())


def test_input_error_is_tool_error():
    async def run():
        with patch.object(
            mcp_server.blend_service,
            "suggest_blends",
            side_effect=ValueError("候補数は1〜10で指定してください。"),
        ):
            async with Client(mcp_server.mcp) as client:
                result = await client.call_tool(
                    "suggest_blends",
                    {"num_candidates": 11},
                )
                assert result.is_error is True
                assert "候補数は1〜10で指定してください。" in result.content[0].text

    asyncio.run(run())
