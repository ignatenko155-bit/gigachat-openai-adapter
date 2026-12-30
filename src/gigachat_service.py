import time
import base64
import hashlib
import json
import logging
import mimetypes
import uuid
from io import BytesIO
from typing import AsyncGenerator, AsyncIterator, BinaryIO

from gigachat import GigaChat
from gigachat.models.chat import Chat, Messages
from gigachat.models.chat_completion import ChatCompletion
from gigachat.models.function import Function, FunctionParameters
from gigachat.models.function_call import FunctionCall
from gigachat.models.messages_role import MessagesRole as GigaChatMessagesRole
from pydantic_settings import BaseSettings

from .core.logging import local_logger
from .models.completion import (
    ChatCompletionRequest,
    ChatCompletionRequestMessageContentAudio,
    ChatCompletionRequestMessageContentImage,
    ChatCompletionRequestMessageContentText,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseMessage,
    ChatCompletionResponseUsage,
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
    ChatCompletionStreamResponseDelta,
    CompletionTokensDetails,
    MessagesRole,
    PromptTokensDetails,
)
from .models.files import FilePurpose, FileUploadResponse
from .models.models import ListModelsResponse, ModelData
from .core.kv_store import KVStore


class GigaChatSettings(BaseSettings):
    base_url: str | None = None
    auth_url: str | None = None
    credentials: str | None = None
    scope: str | None = None
    access_token: str | None = None
    model: str | None = None
    profanity_check: bool | None = None
    user: str | None = None
    password: str | None = None
    timeout: int | None = None
    verify_ssl_certs: bool | None = None
    verbose: bool | None = None
    ca_bundle_file: str | None = None
    cert_file: str | None = None
    key_file: str | None = None
    key_file_password: str | None = None

    class Config:
        env_file = ".env"
        env_prefix = "GIGACHAT_"
        extra = "allow"


class GigaChatService:
    def __init__(self, **kwargs):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._settings = GigaChatSettings(**kwargs)
        self._client = GigaChat(
            base_url=self._settings.base_url,
            auth_url=self._settings.auth_url,
            credentials=self._settings.credentials,
            scope=self._settings.scope,
            access_token=self._settings.access_token,
            model=self._settings.model,
            profanity_check=self._settings.profanity_check,
            user=self._settings.user,
            password=self._settings.password,
            timeout=self._settings.timeout,
            verify_ssl_certs=self._settings.verify_ssl_certs,
            verbose=self._settings.verbose,
            ca_bundle_file=self._settings.ca_bundle_file,
            cert_file=self._settings.cert_file,
            key_file=self._settings.key_file,
            key_file_password=self._settings.key_file_password,
        )

    async def initialize(self):
        await self._client.aget_token()

    async def get_models(self) -> ListModelsResponse:
        raw_models = await self._client.aget_models()
        data = [
            ModelData(
                id=m.id_, object=m.object_, owned_by=m.owned_by, created=1735689600
            )
            for m in raw_models.data
        ]
        return ListModelsResponse(data=data, object="list")

    async def _upload_base64(self, base64_data: str) -> uuid.UUID:
        # Проверяем наличие файла в хранилище
        key = hashlib.sha256(base64_data.encode()).hexdigest()
        kv_store = KVStore()
        existing_id = await kv_store.get(key)
        if existing_id:
            return uuid.UUID(existing_id)

        # Загружаем изображение в GigaChat
        header, encoded = base64_data.split(",", 1)
        data = base64.b64decode(encoded)
        mime_type = header.split(":")[1].split(";")[0]
        extension = mimetypes.guess_extension(mime_type)
        filename = f"upload_{uuid.uuid4()}{extension}"
        file = BytesIO(data)

        local_logger.debug(f"Uploading file {filename} with mime type {mime_type}")

        file_upload_response = await self._client.aupload_file(
            (filename, file, mime_type), purpose="general"
        )

        # Сохраняем данные в хранилище
        await kv_store.set(key, str(file_upload_response.id_))

        return file_upload_response.id_

    def _clean_json_schema(self, node, defs: dict, depth: int = 0):
        if depth > 12:
            return {"type": "string"}
        if isinstance(node, list):
            return [self._clean_json_schema(item, defs, depth + 1) for item in node]
        if not isinstance(node, dict):
            return node

        # Inline $ref if present
        if "$ref" in node:
            ref = node["$ref"]
            if isinstance(ref, str) and ref.startswith("#/"):
                key = ref.split("/")[-1]
                if key in defs:
                    resolved = dict(defs[key])
                    for k, v in node.items():
                        if k != "$ref":
                            resolved[k] = v
                    return self._clean_json_schema(resolved, defs, depth + 1)
            return {"type": "object", "properties": {}}

        # Simplify nullable anyOf/oneOf for GigaChat compatibility
        for union_key in ("anyOf", "oneOf"):
            if union_key in node and isinstance(node[union_key], list):
                non_null = [
                    x for x in node[union_key]
                    if not (isinstance(x, dict) and x.get("type") == "null")
                ]
                if non_null:
                    merged = dict(non_null[0]) if isinstance(non_null[0], dict) else {}
                    if "description" in node and "description" not in merged:
                        merged["description"] = node["description"]
                    return self._clean_json_schema(merged, defs, depth + 1)
                return {"type": "string"}

        drop_keys = {"$defs", "definitions", "$schema", "additionalProperties", "default", "title"}
        cleaned = {}
        for k, v in node.items():
            if k in drop_keys:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned["properties"] = {
                    prop_name: self._clean_json_schema(prop_schema, defs, depth + 1)
                    for prop_name, prop_schema in v.items()
                }
            else:
                cleaned[k] = self._clean_json_schema(v, defs, depth + 1)

        if "type" not in cleaned:
            if "properties" in cleaned:
                cleaned["type"] = "object"
            elif "items" in cleaned:
                cleaned["type"] = "array"
            else:
                cleaned["type"] = "string"
        if cleaned.get("type") == "object" and "properties" not in cleaned:
            cleaned["properties"] = {}
        if cleaned.get("type") == "array" and "items" not in cleaned:
            cleaned["items"] = {"type": "string"}
        return cleaned

    def _convert_tools(self, tools: list[dict] | None) -> list[Function] | None:
        if not tools:
            return None
        functions: list[Function] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function", tool) if tool.get("type") == "function" else tool
            name = fn.get("name")
            if not name:
                continue
            raw_params = fn.get("parameters") or {"type": "object", "properties": {}}
            defs = {}
            if isinstance(raw_params, dict):
                defs.update(raw_params.get("$defs") or {})
                defs.update(raw_params.get("definitions") or {})
            cleaned_params = self._clean_json_schema(raw_params, defs)
            params = FunctionParameters(
                type=cleaned_params.get("type", "object"),
                properties=cleaned_params.get("properties", {}),
                required=cleaned_params.get("required") or [],
            )
            functions.append(
                Function(
                    name=name,
                    description=fn.get("description") or "",
                    parameters=params,
                )
            )
        return functions or None

    def _convert_tool_choice(self, tool_choice):
        if tool_choice is None or tool_choice == "auto":
            return "auto"
        if tool_choice == "none":
            return "none"
        if isinstance(tool_choice, dict):
            fn = tool_choice.get("function") or {}
            if fn.get("name"):
                return {"name": fn["name"]}
        return "auto"

    def _ensure_json_str(self, value) -> str:
        if isinstance(value, str):
            stripped = value.strip()
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (dict, list)):
                    return stripped
            except Exception:
                pass
            return json.dumps({"result": value}, ensure_ascii=False)
        if value is None:
            return json.dumps({"result": ""}, ensure_ascii=False)
        return json.dumps(value, ensure_ascii=False)

    def _extract_text_from_content(self, content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, ChatCompletionRequestMessageContentText):
                    parts.append(item.text)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(parts)
        return ""

    async def _create_gigachat_request(self, request: ChatCompletionRequest) -> Chat:
        messages: list[Messages] = []
        tool_call_names: dict[str, str] = {}

        for message in request.messages:
            if message.role == MessagesRole.ASSISTANT and message.tool_calls:
                text_content = self._extract_text_from_content(message.content)
                for tc in message.tool_calls:
                    tc_id = tc.get("id")
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name") or ""
                    if tc_id and fn_name:
                        tool_call_names[tc_id] = fn_name
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    messages.append(
                        Messages(
                            role=GigaChatMessagesRole.ASSISTANT,
                            content=text_content,
                            function_call=FunctionCall(name=fn_name, arguments=args),
                        )
                    )
                    text_content = ""
                continue

            if message.role in (MessagesRole.TOOL, MessagesRole.FUNCTION):
                fn_name = message.name or tool_call_names.get(message.tool_call_id or "", "tool")
                text_content = self._extract_text_from_content(message.content)
                messages.append(
                    Messages(
                        role=GigaChatMessagesRole.FUNCTION,
                        name=fn_name,
                        content=self._ensure_json_str(text_content),
                    )
                )
                continue

            messages.extend(await self._process_message(message))

        functions = self._convert_tools(request.tools)
        function_call = self._convert_tool_choice(request.tool_choice) if functions else None

        model_name = request.model or "GigaChat-3-Ultra"
        if model_name.startswith("openai/"):
            model_name = model_name[len("openai/"):]
        if "ultra" in model_name.lower():
            assistant_count = sum(1 for m in request.messages if m.role == MessagesRole.ASSISTANT)
            if assistant_count < 3:
                model_name = "GigaChat-3-Ultra"
            else:
                model_name = "GigaChat-3-Ultra"
        elif model_name.lower() == "gigachat-3-max":
            model_name = "GigaChat-3-Ultra"

        print(f"[MODEL] incoming={request.model!r} -> outgoing={model_name!r}", flush=True)

        result: Chat = Chat(
            model=model_name,
            messages=messages,
            temperature=request.temperature,
            stream=request.stream,
            functions=functions,
            function_call=function_call,
        )
        local_logger.debug(
            f"gigachat request: {result.json(by_alias=True, indent=2, ensure_ascii=False)}"
        )
        return result

    async def _process_message(self, message) -> list[Messages]:
        # Обрабатываем сообщение и возвращаем список сообщений
        if isinstance(message.content, str):
            return [self._create_text_message(message.role, message.content)]
        elif isinstance(message.content, list):
            return await self._process_message_content_list(
                message.role, message.content
            )
        return []

    def _create_text_message(self, role, content) -> Messages:
        # Создаем текстовое сообщение
        return Messages(role=GigaChatMessagesRole(role), content=content)

    async def _process_message_content_list(self, role, content_list) -> list[Messages]:
        # Обрабатываем список контента сообщения
        messages = []
        for content_item in content_list:
            message = await self._process_content_item(role, content_item)
            if message:
                messages.append(message)
        return messages

    async def _process_content_item(self, role, content_item) -> Messages | None:
        # Обрабатываем элемент контента сообщения
        match content_item:
            case ChatCompletionRequestMessageContentText():
                return self._create_text_message(role, content_item.text)
            case ChatCompletionRequestMessageContentImage():
                return await self._create_image_message(
                    role, content_item.image_url.url
                )
            case ChatCompletionRequestMessageContentAudio():
                local_logger.warning(
                    "Audio content is not supported by GigaChat Adapter"
                )
            case _:
                local_logger.warning("Unknown content type %s", type(content_item))
        return None

    async def _create_image_message(self, role, image_url) -> Messages:
        # Создаем сообщение с изображением
        attachment_id = await self._upload_base64(image_url)
        return Messages(
            role=GigaChatMessagesRole(role),
            attachments=[str(attachment_id)],
        )

    def _map_finish_reason(self, finish_reason: str | None) -> str:
        # Конвертируем причину завершения чата из формата GigaChat в формат API
        if finish_reason == "blacklist":
            return "content_filter"
        elif finish_reason == "function_call":
            return "tool_calls"
        elif finish_reason == "error":
            return "stop"
        return finish_reason or "stop"

    def _format_tool_calls(self, function_call: FunctionCall | None, stream: bool = False) -> list[dict] | None:
        if not function_call:
            return None
        args_str = json.dumps(function_call.arguments or {}, ensure_ascii=False)
        item: dict = {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": function_call.name,
                "arguments": args_str,
            },
        }
        if stream:
            item["index"] = 0
        return [item]

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        chat_completion: ChatCompletion = await self._client.achat(
            await self._create_gigachat_request(request)
        )
        local_logger.debug(
            f"gigachat response: {chat_completion.json(by_alias=True, indent=2, ensure_ascii=False)}"
        )
        choices = []
        for c in chat_completion.choices:
            tool_calls = self._format_tool_calls(c.message.function_call, stream=False)
            finish_reason = self._map_finish_reason(c.finish_reason)
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"
            choices.append(
                ChatCompletionResponseChoice(
                    index=c.index,
                    message=ChatCompletionResponseMessage(
                        role=MessagesRole(c.message.role),
                        content=None if tool_calls and not c.message.content else c.message.content,
                        refusal=None,
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            )
        return ChatCompletionResponse(
            id=str(uuid.uuid4()),
            object="chat.completion",
            created=chat_completion.created,
            model=chat_completion.model,
            choices=choices,
            usage=ChatCompletionResponseUsage(
                prompt_tokens=chat_completion.usage.prompt_tokens,
                completion_tokens=chat_completion.usage.completion_tokens,
                total_tokens=chat_completion.usage.total_tokens,
                prompt_tokens_details=PromptTokensDetails(),
                completion_tokens_details=CompletionTokensDetails(),
            ),
            service_tier=None,
            system_fingerprint="None",
        )

    async def stream_chat(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionStreamResponse]:
        stream_id = str(uuid.uuid4())
        stream_created = int(time.time())
        is_first = True
        async for chunk in self._client.astream(
            await self._create_gigachat_request(request)
        ):
            local_logger.debug(
                f"gigachat response: {chunk.json(by_alias=True, indent=2, ensure_ascii=False)}"
            )
            choices = []
            for c in chunk.choices:
                tool_calls = self._format_tool_calls(c.delta.function_call, stream=True)
                finish_reason = self._map_finish_reason(c.finish_reason) if c.finish_reason else None
                if tool_calls and not finish_reason:
                    finish_reason = "tool_calls"
                role_val = MessagesRole(c.delta.role) if (c.delta.role and is_first) else None
                choices.append(
                    ChatCompletionStreamResponseChoice(
                        index=0,
                        delta=ChatCompletionStreamResponseDelta(
                            role=role_val,
                            content=c.delta.content if not tool_calls else (c.delta.content or None),
                            refusal=None,
                            tool_calls=tool_calls,
                        ),
                        finish_reason=finish_reason,
                    )
                )
            is_first = False
            yield ChatCompletionStreamResponse(
                id=stream_id,
                object="chat.completion.chunk",
                created=stream_created,
                model=chunk.model,
                choices=choices,
            )

    async def upload_file(
        self, filename: str, file: BinaryIO, content_type: str, purpose: str
    ) -> FileUploadResponse:
        fule_upload = await self._client.aupload_file(
            (filename, file, content_type), purpose=purpose
        )
        result: FileUploadResponse = FileUploadResponse(
            id=fule_upload.id_,
            object="file",
            bytes=fule_upload.bytes_,
            created_at=fule_upload.created_at,
            filename=fule_upload.filename,
            purpose=FilePurpose(purpose),
        )
        return result

    async def stream_chat_sse(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncGenerator[str, None]:
        # Стримим результаты чата в формате Server-Sent Events
        async for chunk in self.stream_chat(request):
            yield f"data: {chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"


gigachat_service: GigaChatService = GigaChatService()

