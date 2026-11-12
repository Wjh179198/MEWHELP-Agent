import asyncio
import json
import logging
import time
from dataclasses import dataclass

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from langchain_core.messages import ToolMessage

from app.config import settings
from app.db import repository
from app.tools.registry import ToolSpec

logger = logging.getLogger(__name__)

# 暂时性故障(值得重试):超时、网络抖动。业务异常/ToolException 不在列——重试不解决问题。
_TRANSIENT = (asyncio.TimeoutError, TimeoutError, ConnectionError, httpx.TransportError)
_SUMMARY_LIMIT = 500

@dataclass
class ToolRun:
    tool_call_id: str
    name: str
    ok: bool
    tool_message: ToolMessage
    status: str               # 成功 / 失败 / 超时 / 校验拦下 / 权限拒绝
    retry_count: int = 0
    duration_ms: int = 0

def validate_args(spec: ToolSpec, args: dict) -> str | None:
    """按 JSON Schema 校验模型给的参数;返回人类可读错误(None=通过)。agent_tools 复用它
    判「create_ticket 参数齐不齐、要不要弹确认卡」。"""
    err = best_match(Draft202012Validator(spec.json_schema).iter_errors(args))
    if err is None:
        return None
    where = f"(字段 {err.json_path})" if err.json_path != "$" else ""
    return f"{err.message}{where}"

def _timeout_of(spec: ToolSpec) -> float:
    if spec.timeout is not None:
        return spec.timeout
    return settings.mcp_tool_timeout if spec.source == "mcp" else settings.tool_default_timeout

async def _audit(conversation_id, tool_call_id, name, spec: ToolSpec | None, args,
                 result_summary, status, error_message, retry_count, duration_ms) -> None:
    # ch08 验收可观测(照 ch07 model_ctx 惯例):每次工具调用一行 tool_run,来源/Server/结局
    # tail -f log/app.log 直接看——"这次真走了 MCP"不用翻库
    logger.info("tool_run conv=%s tool=%s source=%s server=%s status=%s retry=%s duration_ms=%s%s",
                conversation_id or "-", name,
                spec.source if spec else "unknown",
                (spec.mcp_server if spec else None) or "-",
                status, retry_count, duration_ms,
                f" err={error_message[:80]!r}" if error_message else "")
    try:
        await repository.insert_tool_audit(
            conversation_id=conversation_id or None, tool_call_id=(tool_call_id or None) and tool_call_id[:64],
            tool_name=name[:128],                               # 名字由模型给出,按列宽收口
            tool_source=(spec.source if spec else "builtin"),   # 未知工具无来源,按缺省 builtin 落
            mcp_server=(spec.mcp_server if spec else None),
            arguments=args or None, result_summary=result_summary, status=status,
            error_message=error_message and error_message[:500],  # VARCHAR(512):校验错误可能内嵌超长参数值
            retry_count=retry_count, duration_ms=duration_ms,
        )
    except Exception:  # noqa: BLE001 —— 审计失败不许反拦工具执行
        logger.exception("审计写入失败(不影响工具执行) tool=%s status=%s", name, status)

def _format_content(spec: ToolSpec, result) -> str:
    """结果格式化:MCP 工具(adapters)返回内容块列表 [{"type":"text","text":...}],先拆出文本;
    JSON 文本解回 dict;format_result 钩子挑字段/枚举翻人话;统一 ensure_ascii=False(中文不转义)。"""
    if isinstance(result, list) and result and all(isinstance(b, dict) for b in result):
        texts = [b.get("text", "") for b in result if b.get("type") == "text"]
        if texts:
            result = "\n".join(texts)
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (json.JSONDecodeError, ValueError):
            return result                      # 纯文本结果原样回灌
    if spec.format_result is not None and isinstance(result, dict):
        try:
            result = spec.format_result(result)
        except Exception:  # noqa: BLE001 格式化钩子是扩展点:钩子炸了降级透传,别把成功结果报成失败
            logger.exception("结果格式化钩子异常,降级透传原始结果 tool=%s", spec.name)
    return json.dumps(result, ensure_ascii=False, default=str)


async def execute_tool_call(
    tool_call: dict, conversation_id: int, specs: dict[str, ToolSpec],
    *, confirmed: bool = False, deny_note: str | None = None, user_id: str = "",
) -> ToolRun:
    """统一入口(never-raises 契约):无论校验拦下、权限拒绝还是真故障,一律回 ToolRun,
    坏消息包成 ToolMessage 回灌模型。confirmed 是写操作确认令牌,只能由 agent_tools 在
    interrupt 确认后传入——模型自己无法绕过权限门。"""
    tool_call_name = tool_call.get("name") or ""
    tool_call_id = tool_call.get("id") or ""
    args = dict(tool_call.get("args", {}))
    started = time.monotonic()

    def _run(ok: bool, content: str, status: str, retry_count: int=0) -> ToolRun:
        return ToolRun(tool_call_id=tool_call_id, name=tool_call_name, ok=ok, status=status, retry_count=retry_count,
                       duration_ms=int(time.monotonic() - started),
                       tool_message=ToolMessage(content=content, tool_call_id=tool_call_id,
                                                name=tool_call_name or "unknown", stats="success" if ok else "error"))
    spec = specs.get(tool_call_name)

    if spec is None:
        run = _run(ok=False, content=f"工具执行失败: 未知工具{tool_call_name}", status="失败", retry_count=0)
        await _audit(conversation_id=conversation_id, tool_call_id=tool_call_id, name=tool_call_name or "unknown",
                     spec=None, args=args, result_summary=None, status="失败", error_message=f"未知工具{tool_call_name}",
                     retry_count=0, duration_ms=run.duration_ms)
        return run

    # json校验
    try:
        verr = validate_args(spec, args)
    except Exception as e:
        logger.exception(f"参数校验器异常(多为外部server给的畸形schema) tool=%s", tool_call_name)
        run = _run(ok=False, content=f"工具暂时不可用:参数定义异常({type(e).__name__}), 请如实告知用户", status="失败",)
        await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None, "失败",
                     f"schema 异常 {type(e).__name__}: {e}"[:500], 0, run.duration_ms)
        return run
    if verr is not None:
        run = _run(ok=False, content=f"参数检验未通过:{verr} 请修正参数重新调用工具 缺少的信息请先向用户追问,不要编造", status="校验拦下")
        await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None, "校验拦下", verr, 0, run.duration_ms)
        return run

    # ③ 权限门:写操作必须带确认令牌(interrupt 确认后由 agent_tools 传入),模型绕不过
    if spec.permission == "write" and not confirmed:
        note = deny_note or "该写操作需要用户确认,未确认前拒绝执行。请勿再次发起,除非用户明确要求。"
        run = _run(False, f"{tool_call_name} 未执行:{note}", "权限拒绝")
        await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None, "权限拒绝",
                    note[:500], 0, run.duration_ms)
        return run

    if spec.inject_conversation:
        args["conversation_id"] = conversation_id
    if spec.inject_user_id:
        args["user_id"] = user_id
    if spec.permission == "write":
        retries = 0
    else:
        retries = settings.tool_max_retries if spec.max_retries is None else spec.max_retries

    tool_timeout = _timeout_of(spec)
    attempt = 0
    while True:
        try:
            result = await asyncio.wait_for(spec.tool.ainvoke(args), timeout=tool_timeout)
            content = _format_content(result)
            run = _run(ok=True, content=content, status="成功", retry_count=attempt)
            await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None,"成功", None, attempt, run.duration_ms)
            return run
        except _TRANSIENT as e:
            if attempt< retries:
                attempt += 1
                logger.warning(f"工具暂时执行失败, 第{attempt}次尝试 name={tool_call_name}, err={type(e).__name__}")
                await asyncio.sleep(0.2 * attempt)
                continue
            is_timeout = isinstance(e, (asyncio.TimeoutError, TimeoutError))
            status = "超时" if is_timeout else "失败"
            run = _run(False, f"工具暂时不可用:{"执行超时" if is_timeout else type(e).__name__}",status , retry_count=attempt)
            await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None, status, type(e).__name__, attempt, run.duration_ms)
            return run
        except Exception as e:
            logger.exception("工具执行失败 name=%s", tool_call_name)
            run = _run(False, f"工具暂时不可用:{type(e).__name__}。请如实告知用户,不要编造结果。",
                       "失败", attempt)
            await _audit(conversation_id, tool_call_id, tool_call_name, spec, args, None, "失败",
                         f"{type(e).__name__}: {e}"[:500], attempt, run.duration_ms)
            return run

