"""
yml
k : V

"""



import os

import yaml
from utils.path_tool import get_abs_path


def load_rag_config(config_path: str = get_abs_path("config/rag.yml"), encoding: str = "utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_chroma_config(config_path: str = get_abs_path("config/chroma.yml"), encoding: str = "utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_prompts_config(config_path: str = get_abs_path("config/prompts.yml"), encoding: str = "utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_agent_config(config_path: str = get_abs_path("config/agent.yml"), encoding: str = "utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_model_config(config_path: str = get_abs_path("config/model.yml"), encoding: str = "utf-8"):
    """加载本地模型凭据；文件不存在时返回空配置，回退到环境变量。"""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_observability_config(
    config_path: str = get_abs_path("config/observability.yml"),
    encoding: str = "utf-8",
):
    """加载可观测性配置；文件不存在或为空时返回空配置。"""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.safe_load(f) or {}


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
agent_conf = load_agent_config()
prompts_conf = load_prompts_config()
model_conf = load_model_config()
observability_conf = load_observability_config()

if __name__ == '__main__':
    print(rag_conf["chat_model_name"])  # 输出对应配置
