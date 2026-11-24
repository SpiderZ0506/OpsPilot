from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def _load_prompt(config_key: str, label: str) -> str:
    try:
        prompt_path = get_abs_path(prompts_conf[config_key])
    except KeyError as e:
        logger.error(f"[prompt_loader] 配置项缺少 {config_key}")
        raise e

    try:
        with open(prompt_path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as e:
        logger.error(f"[prompt_loader] 解析{label}出错，{str(e)}")
        raise e


def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}")
        raise e


def load_rag_prompts():
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e

    try:
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析RAG提示词出错，{str(e)}")
        raise e


def load_report_prompts():
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e

    try:
        return open(report_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_report_prompts]解析报告生成提示词出错，{str(e)}")
        raise e

def load_router_prompts() -> str:
    return _load_prompt("router_prompt_path", "Router 提示词")


def load_knowledge_qa_prompts() -> str:
    return _load_prompt("knowledge_qa_prompt_path", "知识问答提示词")


def load_incident_prompts() -> str:
    return _load_prompt("incident_prompt_path", "异常分析提示词")


def load_topology_prompts() -> str:
    return _load_prompt("topology_prompt_path", "拓扑分析提示词")


def load_report_router_prompts() -> str:
    return _load_prompt("report_router_prompt_path", "报告 Router 提示词")


def load_context_summary_prompt() -> str:
    return _load_prompt("context_summary_prompt_path", "上下文摘要提示词")


def load_query_rewrite_prompt() -> str:
    return _load_prompt("query_rewrite_prompt_path", "查询改写提示词")


if __name__=='__main__':
    print(load_report_prompts())

    