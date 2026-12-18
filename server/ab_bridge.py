"""Thin HTTP bridge to the local Agent-Bridge daemon (identity & status)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from .config import SETTINGS

logger = logging.getLogger("xiaoshu.ab_bridge")


@dataclass(frozen=True)
class AbStatus:
    reachable: bool
    resident_name: str
    node_id: str = ""
    detail: str = ""


class AgentBridgeAdapter:
    """Keeps Xiaoshu Companion decoupled from AB internals via daemon-http (:7878)."""

    def __init__(self, base_url: str = SETTINGS.ab_http_url) -> None:
        self.base_url = base_url.rstrip("/")

    async def get_status(self) -> AbStatus:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                health = await client.get(f"{self.base_url}/healthz")
                if health.status_code != 200:
                    return AbStatus(
                        reachable=False,
                        resident_name="小树",
                        detail=f"healthz status={health.status_code}",
                    )
                ident_resp = await client.get(f"{self.base_url}/identity")
                node_id = ""
                if ident_resp.status_code == 200:
                    data = ident_resp.json()
                    node_id = str(data.get("node_id") or data.get("host_id") or "")
                return AbStatus(
                    reachable=True,
                    resident_name="小树",
                    node_id=node_id,
                    detail="connected",
                )
        except Exception as exc:
            logger.debug("AB daemon-http not reachable: %s", exc)
            return AbStatus(
                reachable=False,
                resident_name="小树",
                detail=str(exc),
            )
