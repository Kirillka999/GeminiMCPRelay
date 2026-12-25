import asyncio
import inspect
import logging
from google.genai import types
from google.genai._extra_utils import (
    convert_argument_from_function,
    convert_number_values_for_function_call_args,
)

logger = logging.getLogger(__name__)


def _is_part_meaningful(part) -> bool:
    """Return True if a Gemini response Part contains non-whitespace text or non-text payload."""
    text = getattr(part, "text", None)
    if isinstance(text, str) and text.strip():
        return True
    for attr in (
        "inline_data",
        "file_data",
        "executable_code",
        "code_execution_result",
        "function_call",
        "function_response",
    ):
        if getattr(part, attr, None) is not None:
            return True
    return False


async def execute_single_tool(
    fc: types.FunctionCall,
    adapters_map: dict,
    local_tools: dict,
    interceptor = None
) -> types.Part:
    """
    Executes a single tool (MCP or local) with interceptor hooks, and returns a types.Part.
    """
    real_call_skipped = False
    response_dict = None

    if interceptor:
        try:
            intercept_result = await interceptor.before_tool_call(fc)
            if isinstance(intercept_result, dict):
                response_dict = intercept_result
                real_call_skipped = True
            elif isinstance(intercept_result, types.FunctionCall):
                fc = intercept_result
        except Exception as e:
            logger.error(f"Error in interceptor before_tool_call for '{fc.name}': {e}", exc_info=True)
            response_dict = {"error": f"Interceptor error: {str(e)}"}
            real_call_skipped = True

    if not real_call_skipped:
        adapter = adapters_map.get(fc.name)
        if adapter:
            try:
                _, response_dict = await adapter.call_tool_raw(fc)
            except Exception as e:
                logger.error(f"Error calling MCP tool '{fc.name}': {e}", exc_info=True)
                response_dict = {"error": f"MCP tool execution failed: {str(e)}"}
        elif fc.name in local_tools:
            func = local_tools[fc.name]
            args = convert_number_values_for_function_call_args(fc.args) if fc.args else {}
            try:
                args = convert_argument_from_function(args, func)
                
                if inspect.iscoroutinefunction(func):
                    res = await func(**args)
                else:
                    res = await asyncio.to_thread(func, **args)
                
                response_dict = res if isinstance(res, dict) else {"result": res}
            except Exception as e:
                logger.error(f"Error calling local tool '{fc.name}': {e}", exc_info=True)
                response_dict = {"error": str(e)}
        else:
            logger.warning(f"Tool '{fc.name}' not found in provided MCP adapters or local tools.")
            response_dict = {"error": "Tool not found"}

    if interceptor:
        try:
            response_dict = await interceptor.after_tool_call(fc, response_dict)
        except Exception as e:
            logger.error(f"Error in interceptor after_tool_call for '{fc.name}': {e}", exc_info=True)
            response_dict = {"error": f"Interceptor post-processing error: {str(e)}"}

    part = types.Part.from_function_response(
        name=fc.name,
        response=response_dict
    )
    part.function_response.id = fc.id
    return part


async def generate_content_loop(
    client, 
    model_name: str, 
    contents, 
    config: types.GenerateContentConfig, 
    adapters_map: dict,
    fix_gemini_empty_response: bool = True,
    interceptor = None
) -> types.GenerateContentResponse:
    """
    Executes the sync function calling loop.
    Communicates with Google API, executes tools via MCP adapters, and squashes the results.
    """
    if not isinstance(contents, list):
        current_contents = [contents]
    else:
        current_contents = list(contents)
        
    local_tools = {}
    if config and getattr(config, "tools", None):
        for tool in config.tools:
            if callable(tool):
                local_tools[tool.__name__] = tool

    accumulated_parts = []
    retry_count = 0
    max_retries = 5
    
    while True:
        try:
            response = await client.aio.models.generate_content(
                model=model_name,
                contents=current_contents,
                config=config
            )
        except Exception as e:
            logger.error(f"Error calling Gemini generate_content: {e}", exc_info=True)
            accumulated_parts.append(types.Part.from_text(text=f"\n\n⚠️ **Error generating response:** {str(e)}"))
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        index=0,
                        finish_reason=types.FinishReason.STOP,
                        content=types.Content(
                            role="model",
                            parts=accumulated_parts
                        )
                    )
                ]
            )
        
        # Workaround for Gemini empty response bug (0 parts, empty text, whitespace-only text, etc.)
        is_empty_response = False
        parts = (
            response.candidates[0].content.parts
            if response.candidates and response.candidates[0].content and response.candidates[0].content.parts
            else []
        )
        has_meaningful_output = bool(response.function_calls) or any(_is_part_meaningful(p) for p in parts)
        if fix_gemini_empty_response and not has_meaningful_output:
            if retry_count < max_retries:
                retry_count += 1
                is_empty_response = True
                logger.warning(f"Empty response received from Gemini API (parts={len(parts)}). Retrying ({retry_count}/{max_retries})...")
            else:
                logger.error("Max retries reached for empty response workaround.")
                accumulated_parts.append(
                    types.Part.from_text(
                        text=f"\n\n⚠️ **Error generating response:** Upstream model returned an empty response after {max_retries} retries."
                    )
                )
                return types.GenerateContentResponse(
                    candidates=[
                        types.Candidate(
                            index=0,
                            finish_reason=types.FinishReason.STOP,
                            content=types.Content(
                                role="model",
                                parts=accumulated_parts
                            )
                        )
                    ]
                )

        if is_empty_response:
            continue

        retry_count = 0

        if response.candidates and response.candidates[0].content:
            model_content = response.candidates[0].content
            current_contents.append(model_content)
            if model_content.parts:
                accumulated_parts.extend(model_content.parts)
        
        if not response.function_calls:
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        index=0,
                        finish_reason=types.FinishReason.STOP,
                        content=types.Content(
                            role="model",
                            parts=accumulated_parts
                        )
                    )
                ]
            )
            
        if response.function_calls:
            response_parts = list(await asyncio.gather(*(
                execute_single_tool(fc, adapters_map, local_tools, interceptor)
                for fc in response.function_calls
            )))
        else:
            response_parts = []
                
        current_contents.append(types.Content(role="user", parts=response_parts))
        accumulated_parts.extend(response_parts)


async def _anext_or_stop(aiter, stop_event: asyncio.Event | None):
    """
    Await the next item from an async iterator, returning (True, item), (False, None)
    if exhausted, or (False, None) if stop_event fires before the next item arrives.
    """
    if stop_event is None:
        try:
            return True, await aiter.__anext__()
        except StopAsyncIteration:
            return False, None

    if stop_event.is_set():
        return False, None

    next_task = asyncio.create_task(aiter.__anext__())
    stop_task = asyncio.create_task(stop_event.wait())
    current_task = asyncio.current_task()
    try:
        done, pending = await asyncio.wait(
            {next_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            try:
                await task
            except StopAsyncIteration:
                pass
            except asyncio.CancelledError:
                if current_task is not None and hasattr(current_task, "cancelling") and current_task.cancelling():
                    raise
        if stop_task in done and next_task not in done:
            return False, None
        try:
            return True, next_task.result()
        except StopAsyncIteration:
            return False, None
    except BaseException:
        for task in (next_task, stop_task):
            if not task.done():
                task.cancel()
        raise


async def stream_generate_content_loop(
    client,
    model_name: str,
    contents,
    config: types.GenerateContentConfig,
    adapters_map: dict,
    fix_gemini_empty_response: bool = True,
    interceptor = None,
    stop_event: asyncio.Event | None = None,
):
    """
    Executes the streaming function calling loop.
    Yields GenerateContentResponse objects, while managing tool execution behind the scenes.
    When `stop_event` is set, stops reading text immediately (or waits for already-started
    tool calls in the current turn to complete and yield their results), then exits before
    making another model call.
    """
    if not isinstance(contents, list):
        current_contents = [contents]
    else:
        current_contents = list(contents)

    local_tools = {}
    if config and getattr(config, "tools", None):
        for tool in config.tools:
            if callable(tool):
                local_tools[tool.__name__] = tool

    retry_count = 0
    max_retries = 5

    while True:
        if stop_event and stop_event.is_set():
            return

        try:
            response_stream = await client.aio.models.generate_content_stream(
                model=model_name,
                contents=current_contents,
                config=config
            )

            function_calls_to_process = []
            model_parts_this_turn = []
            chunk_count = 0
            # Chunks go to the client as they arrive, except for:
            # - leading empty ones: an empty turn is retried, so nothing of it may be sent yet;
            # - everything from the first function call on: tools run only after the turn ends, and
            #   if it fails midway the client must not be left with a call that has no response.
            held_chunks = []
            has_meaningful_output = False
            stream_iter = response_stream.__aiter__()
            try:
                while True:
                    # Once a function call has started arriving in this turn, keep reading
                    # the rest of the turn so its arguments aren't truncated mid-stream.
                    effective_stop = None if function_calls_to_process else stop_event
                    has_item, chunk = await _anext_or_stop(stream_iter, effective_stop)
                    if not has_item:
                        break
                    chunk_count += 1
                    chunk_parts = []
                    if chunk.candidates and chunk.candidates[0].content and chunk.candidates[0].content.parts:
                        chunk_parts = chunk.candidates[0].content.parts
                        model_parts_this_turn.extend(chunk_parts)

                    if chunk.function_calls:
                        function_calls_to_process.extend(chunk.function_calls)

                    if not has_meaningful_output:
                        has_meaningful_output = any(_is_part_meaningful(p) for p in chunk_parts)

                    held_chunks.append(chunk)
                    can_send = has_meaningful_output or not fix_gemini_empty_response
                    if can_send and not function_calls_to_process:
                        for held_chunk in held_chunks:
                            yield held_chunk
                        held_chunks.clear()

                    if stop_event and stop_event.is_set() and not function_calls_to_process:
                        break
            finally:
                if hasattr(response_stream, "aclose"):
                    try:
                        await response_stream.aclose()
                    except Exception:
                        pass
        except Exception as e:
            if stop_event and stop_event.is_set():
                logger.info(f"Gemini stream stopped gracefully on steer request: {e}")
                return
            logger.error(f"Error calling Gemini generate_content_stream: {e}", exc_info=True)
            error_chunk = types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        index=0,
                        finish_reason=types.FinishReason.STOP,
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=f"\n\n⚠️ **Error generating response:** {str(e)}")]
                        )
                    )
                ]
            )
            yield error_chunk
            return

        # Workaround for Gemini empty response bug (0 chunks, empty parts, empty/whitespace text, etc.)
        is_empty_response = False
        if not has_meaningful_output and stop_event and stop_event.is_set():
            return
        if fix_gemini_empty_response and not has_meaningful_output:
            if retry_count < max_retries:
                retry_count += 1
                is_empty_response = True
                logger.warning(
                    f"Empty response received from Gemini API in stream (chunks={chunk_count}, parts={len(model_parts_this_turn)}). "
                    f"Retrying ({retry_count}/{max_retries})..."
                )
            else:
                logger.error("Max retries reached for empty response workaround in stream.")
                yield types.GenerateContentResponse(
                    candidates=[
                        types.Candidate(
                            index=0,
                            finish_reason=types.FinishReason.STOP,
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part.from_text(
                                        text=f"\n\n⚠️ **Error generating response:** Upstream model returned an empty response after {max_retries} retries."
                                    )
                                ],
                            ),
                        )
                    ]
                )
                return

        if is_empty_response:
            continue

        retry_count = 0

        for held_chunk in held_chunks:
            yield held_chunk

        if not function_calls_to_process:
            break

        current_contents.append(types.Content(role="model", parts=model_parts_this_turn))

        # Execute tools in parallel and stream results immediately as each one completes (asyncio.as_completed)
        response_parts = []
        if function_calls_to_process:
            tasks = [
                asyncio.create_task(execute_single_tool(fc, adapters_map, local_tools, interceptor))
                for fc in function_calls_to_process
            ]
            try:
                for fut in asyncio.as_completed(tasks):
                    single_part = await fut
                    response_parts.append(single_part)
                    # Yield synthetic chunk immediately with this individual tool result
                    yield types.GenerateContentResponse(
                        candidates=[
                            types.Candidate(
                                index=0,
                                content=types.Content(
                                    role="model",
                                    parts=[single_part]
                                )
                            )
                        ]
                    )
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        if stop_event and stop_event.is_set():
            break

        current_contents.append(types.Content(role="user", parts=response_parts))
