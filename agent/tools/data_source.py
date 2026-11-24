"""遥测数据源工厂。

config/agent.yml:
    data_source:
      mode: auto            # auto | replay | live | fixture
      replay_dir: data/incidents
      replay_incident: ""   # 为空时选 window_end 最新的一条
      timezone: Asia/Shanghai
      live: { ... }

auto: 有录制数据就用 replay，否则回退 fixture。
live 失败时不会回退 fixture，避免在生产排查中把假数据当真数据。
"""

from __future__ import annotations

import os

from agent.tools.sources.fixture import FixtureProvider
from agent.tools.sources.live import LiveProvider
from agent.tools.sources.replay import ReplayProvider
from agent.tools.telemetry import AIOpsDataSource
from utils.config_handler import agent_conf
from utils.logger_handler import logger


def _fixture_provider(fixture_data: dict | None) -> FixtureProvider:
    data = fixture_data or {}
    return FixtureProvider(
        alert_data=data.get("alerts") or {},
        metric_data=data.get("metrics") or {},
        log_data=data.get("logs") or {},
        topology_data=data.get("topology") or {},
        change_data=data.get("changes") or {},
    )


def build_data_source(
    fixture_data: dict | None = None,
    fallback_topology: dict | None = None,
) -> AIOpsDataSource:
    conf = agent_conf.get("data_source") or {}
    if not isinstance(conf, dict):
        conf = {}

    # 环境变量优先，便于评测/CLI 在不改 YAML 的情况下切换 fixture/replay/live。
    mode = (
        os.getenv("AIOPS_DATA_SOURCE_MODE", "").strip().lower()
        or str(conf.get("mode") or "auto").strip().lower()
    )
    timezone_name = str(conf.get("timezone") or "Asia/Shanghai")
    replay_dir = (
        os.getenv("AIOPS_REPLAY_DIR", "").strip()
        or str(conf.get("replay_dir") or "data/incidents")
    )
    replay_incident = (
        os.getenv("AIOPS_REPLAY_INCIDENT", "").strip()
        or str(conf.get("replay_incident") or "").strip()
        or None
    )

    if mode == "fixture":
        logger.info("[data_source] 使用 fixture 数据源")
        return _fixture_provider(fixture_data)

    if mode == "live":
        live_conf = conf.get("live") or {}
        if not isinstance(live_conf, dict):
            live_conf = {}
        logger.info(
            "[data_source] 使用 live 数据源："
            f"prometheus={bool(live_conf.get('prometheus_url'))} "
            f"alertmanager={bool(live_conf.get('alertmanager_url'))} "
            f"loki={bool(live_conf.get('loki_url'))}"
        )
        return LiveProvider(
            live_conf,
            timezone_name=timezone_name,
            fallback_topology=fallback_topology,
        )

    replay = ReplayProvider(
        replay_dir,
        incident_id=replay_incident,
        timezone_name=timezone_name,
    )
    if replay.available:
        logger.info(
            f"[data_source] 使用 replay 数据源：{replay_dir}"
            f"（incident_id={replay_incident or 'latest'}）"
        )
        return replay

    if mode == "replay":
        logger.warning(
            f"[data_source] mode=replay 但 {replay_dir} 没有可用录制数据，"
            "临时回退 fixture；请检查目录或 mode 配置"
        )
    else:
        logger.info(
            f"[data_source] {replay_dir} 没有录制数据，使用 fixture 数据源"
        )
    return _fixture_provider(fixture_data)
