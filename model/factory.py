import os
from abc import ABC, abstractmethod
from typing import Optional

# LangSmith 的环境变量必须尽早设置；放在 LangChain import 之前。
from utils.observability import configure_langsmith

configure_langsmith()

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_huggingface import HuggingFaceEmbeddings

from utils.config_handler import rag_conf, model_conf
from utils.logger_handler import logger


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "no", "off"}
    return bool(value)


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def resolve_deepseek_config() -> dict:
    """解析 DeepSeek 配置。

    优先读取 config/model.yml 的 deepseek 段；api_key 为空时回退到
    环境变量 DEEPSEEK_API_KEY。
    """
    deepseek_conf = model_conf.get("deepseek", {}) if isinstance(model_conf, dict) else {}
    if not isinstance(deepseek_conf, dict):
        deepseek_conf = {}

    config_api_key = deepseek_conf.get("api_key")
    api_key = str(config_api_key).strip() if config_api_key is not None else ""
    key_source = "config/model.yml"
    if not api_key:
        env_api_key = os.getenv("DEEPSEEK_API_KEY")
        api_key = env_api_key.strip() if env_api_key else None
        key_source = "DEEPSEEK_API_KEY 环境变量"

    config_base_url = deepseek_conf.get("base_url")
    base_url = str(config_base_url).strip() if config_base_url else None

    config_model_name = deepseek_conf.get("chat_model_name")
    model_name = (
        str(config_model_name).strip()
        if config_model_name
        else rag_conf["chat_model_name"]
    )

    streaming = _as_bool(deepseek_conf.get("streaming"), True)
    stream_usage = _as_bool(deepseek_conf.get("stream_usage"), True)
    timeout_seconds = _as_float(deepseek_conf.get("timeout_seconds"), 60.0)
    if timeout_seconds <= 0:
        timeout_seconds = 60.0
    max_retries = _as_int(deepseek_conf.get("max_retries"), 1)
    if max_retries < 0:
        max_retries = 1

    if api_key:
        logger.info(
            f"DeepSeek API Key 来源：{key_source}；模型：{model_name}；"
            f"streaming={streaming}；stream_usage={stream_usage}；"
            f"timeout={timeout_seconds:g}s；max_retries={max_retries}"
        )

    return {
        "model_name": model_name,
        "api_key": api_key,
        "base_url": base_url,
        "streaming": streaming,
        "stream_usage": stream_usage,
        "timeout_seconds": timeout_seconds,
        "max_retries": max_retries,
    }


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        config = resolve_deepseek_config()
        if not config["api_key"]:
            raise RuntimeError(
                "未配置 DeepSeek API Key：请在 config/model.yml 的 deepseek.api_key 中填写，"
                "或设置环境变量 DEEPSEEK_API_KEY。可参考 config/model.example.yml。"
            )

        kwargs = {
            "model": config["model_name"],
            "api_key": config["api_key"],
            "streaming": config["streaming"],
            "stream_usage": config["stream_usage"],
            "timeout": config["timeout_seconds"],
            "max_retries": config["max_retries"],
            "temperature": 0,
            # 关键：关闭思考模式
            # DeepSeek 默认开启 thinking，带 tools 多轮调用时必须回传
            # reasoning_content，而 LangChain 不会回传，会触发 400
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        if config["base_url"]:
            kwargs["api_base"] = config["base_url"]

        return ChatDeepSeek(**kwargs)


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        model_name = rag_conf["embedding_model_name"]
        try:
            # 优先读本地缓存，避免 HF Hub 元数据请求被限流（429）拖慢启动。
            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={
                    "device": "cpu",
                    "local_files_only": True,
                },
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "嵌入模型本地缓存不可用，回退在线加载："
                f"{type(exc).__name__}: {exc}"
            )

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()