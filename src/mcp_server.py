from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from src.services import blend_service


mcp = MCPServer(
    name="tailored-taste-tuner",
    description="TailoredTasteTunerの配合履歴・提案・予測を提供するMCPサーバー",
)


def _tool_error(exc: ValueError) -> ToolError:
    return ToolError(str(exc))


@mcp.tool(
    name="get_history",
    description="過去の配合と評価の履歴を返す。履歴が0件なら空リストを返す。",
)
def get_history() -> list[dict[str, Any]]:
    try:
        return blend_service.get_history()
    except ValueError as exc:
        raise _tool_error(exc) from exc


@mcp.tool(
    name="suggest_blends",
    description="未試行の配合を提案する。候補数は1〜10。",
)
def suggest_blends(num_candidates: int = 3) -> list[dict[str, Any]]:
    try:
        return blend_service.suggest_blends(num_candidates)
    except ValueError as exc:
        raise _tool_error(exc) from exc


@mcp.tool(
    name="predict_blend",
    description="指定した配合の予測値と標準偏差を返す。割合の合計は1。",
)
def predict_blend(ratios: dict[str, float]) -> dict[str, float]:
    try:
        return blend_service.predict_blend(ratios)
    except ValueError as exc:
        raise _tool_error(exc) from exc


@mcp.tool(
    name="record_rating",
    description=(
        "配合と評価値を保存する。ユーザーが評価値をはっきり伝えた場合だけ呼ぶ。"
        "推測で評価値を入れない。"
    ),
)
def record_rating(ratios: dict[str, float], rating: float) -> dict[str, str]:
    try:
        blend_service.record_rating(ratios, rating)
        return {"result": "評価を保存しました。"}
    except ValueError as exc:
        raise _tool_error(exc) from exc


if __name__ == "__main__":
    mcp.run()
