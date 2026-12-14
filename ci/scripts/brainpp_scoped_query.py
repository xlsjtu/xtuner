"""Bound clusterx's legacy replica lookup to the exact CI RJob.

Older clusterx versions list every replica in the namespace before filtering
locally. Large namespaces exceed the scheduler's response limit. This adapter
only changes that query; it does not modify the shared clusterx installation,
job submission parameters, status conversion, or test selection.
"""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import urlsplit


RJOB_LABEL = "rjob.brainpp.cn/rjob-name"


class _ScopedAPI:
    def __init__(self, api: Any, job_id: str):
        if not re.fullmatch(r"[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?", job_id):
            raise ValueError("invalid RJob metadata name for replica lookup")
        self._api = api
        self._job_id = job_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._api, name)

    def list_namespaced_custom_object(self, *args: Any, **kwargs: Any) -> Any:
        plural = kwargs.get("plural", args[3] if len(args) >= 4 else None)
        if plural != "replicas":
            return self._api.list_namespaced_custom_object(*args, **kwargs)
        query = dict(kwargs)
        required = f"{RJOB_LABEL}={self._job_id}"
        previous = query.get("label_selector")
        query["label_selector"] = f"{previous},{required}" if previous else required
        query["limit"] = min(query.get("limit") or 100, 100)
        query.setdefault("resource_version", "0")
        query.setdefault("_request_timeout", 20)
        result = None
        seen = set()
        while True:
            page = self._api.list_namespaced_custom_object(*args, **query)
            items = page.get("items", [])
            if any(item.get("metadata", {}).get("labels", {}).get(RJOB_LABEL) != self._job_id for item in items):
                raise RuntimeError("scheduler returned a replica belonging to another RJob")
            if result is None:
                result = {**page, "items": list(items), "metadata": dict(page.get("metadata", {}))}
            else:
                result["items"].extend(items)
            continuation = page.get("metadata", {}).get("continue")
            if not continuation:
                result["metadata"].pop("continue", None)
                return result
            if continuation in seen:
                raise RuntimeError("scheduler repeated the replica continuation token")
            seen.add(continuation)
            query["_continue"] = continuation


class _ScopedClient:
    def __init__(self, client: Any, job_id: str):
        self._client = client
        self.api = _ScopedAPI(client.api, job_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def export_cleanup_target(client: Any, job_id: str) -> None:
    """Record the actual submitted namespace/backend before status polling can fail."""
    output = os.environ.get("GITHUB_OUTPUT")
    if not output:
        return
    namespace = client.namespace
    endpoint = client.cluster_entry
    if not re.fullmatch(r"[a-z0-9][-a-z0-9]*", namespace):
        raise ValueError("invalid cleanup namespace")
    parsed = urlsplit(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or any(c in endpoint for c in "\r\n"):
        raise ValueError("invalid cleanup endpoint")
    if parsed.username or parsed.password:
        raise ValueError("credentials must not be exported")
    with open(output, "a", encoding="utf-8") as handle:
        handle.write(f"rjob_id={job_id}\nrjob_namespace={namespace}\nrjob_endpoint={endpoint}\n")


def scope_brainpp_replica_queries(cluster_type: type) -> type:
    """Retain clusterx's status mapping while narrowing its SDK query."""
    if not hasattr(cluster_type, "_get_job_info_with_client"):
        return cluster_type

    class ScopedCluster(cluster_type):
        def _get_job_info_with_client(self, client: Any, job_id: str, *args: Any, **kwargs: Any) -> Any:
            scoped = _ScopedClient(client, job_id)
            export_cleanup_target(client, job_id)
            return super()._get_job_info_with_client(scoped, job_id, *args, **kwargs)

    return ScopedCluster
