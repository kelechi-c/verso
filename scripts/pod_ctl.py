#!/usr/bin/env python3
"""runpod pod controller for verso (baseline eval, data curation, and sft).

provisions a single 24-48gb gpu pod with hard rate/dollar/wall-clock fuses, tracks only
verso's own pod id (never touches other active pods), and verifies teardown to a ledger.
"""

from __future__ import annotations

import json
import os
import pathlib as pl
import re
import time
import urllib.request
from typing import Any, NamedTuple

import click

GRAPHQL_URL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"


class GpuCandidate(NamedTuple):
    name: str
    gpu_id: str
    cloud: str
    rate_cap: float
    max_wall_s: float


CANDIDATES: tuple[GpuCandidate, ...] = (
    GpuCandidate("verso-l40s-comm", "NVIDIA L40S", "COMMUNITY", 0.95, 3.0 * 3600),
    GpuCandidate("verso-l40s-sec", "NVIDIA L40S", "SECURE", 1.19, 2.5 * 3600),
    GpuCandidate("verso-4090-comm", "NVIDIA GeForce RTX 4090", "COMMUNITY", 0.45, 4.0 * 3600),
    GpuCandidate("verso-a40-sec", "NVIDIA A40", "SECURE", 0.65, 3.5 * 3600),
)


def load_api_key() -> str:
    """reads runpod api key from env or ~/.runpod/config.toml without printing it."""
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key
    cfg = (pl.Path.home() / ".runpod/config.toml").read_text()
    match = re.search(r"""apikey\s*=\s*['"]([^'"]+)""", cfg)
    if not match:
        raise click.ClickException("missing runpod api key in RUNPOD_API_KEY or ~/.runpod/config.toml")
    return match[1]


def graphql(key: str, query_str: str) -> dict[str, Any]:
    """executes one runpod graphql request and returns the data payload."""
    body = json.dumps({"query": query_str}).encode()
    req = urllib.request.Request(
        f"{GRAPHQL_URL}?api_key={key}",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "verso-pod-ctl/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read())
    if payload.get("errors"):
        raise RuntimeError(f"runpod graphql error: {payload['errors']}")
    return payload["data"]


def fetch_account(key: str) -> dict[str, Any]:
    """returns balance, current spend/hr, and all pods."""
    return graphql(
        key,
        """{ myself { clientBalance currentSpendPerHr pods {
          id name desiredStatus costPerHr machine { gpuDisplayName }
          runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort } }
        } } }""",
    )["myself"]


def quote_price(key: str, gpu_id: str, cloud: str) -> float | None:
    """fetches live on-demand price for one gpu/cloud pair."""
    rows = graphql(key, "{ gpuTypes { id communityPrice securePrice } }")["gpuTypes"]
    field = f"{cloud.lower()}Price"
    for row in rows:
        if row["id"] == gpu_id:
            val = row.get(field)
            return float(val) if val is not None else None
    return None


def terminate_pod(key: str, pod_id: str) -> None:
    """terminates a single pod by id."""
    graphql(key, f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}')


def write_json_atomic(path: pl.Path, record: dict[str, Any]) -> None:
    """atomically writes a json state record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def find_pod(state: dict[str, Any], acc: dict[str, Any]) -> dict[str, Any] | None:
    """finds verso's tracked pod in the account list."""
    return next((p for p in acc["pods"] if p["id"] == state["id"]), None)


@click.group()
def cli() -> None:
    """verso runpod lifecycle controller."""


@cli.command()
@click.option("--state", required=True, type=click.Path(path_type=pl.Path))
@click.option("--max-usd", default=2.50, show_default=True, type=float)
@click.option("--disk-gb", default=160, show_default=True, type=int)
def up(state: pl.Path, max_usd: float, disk_gb: int) -> None:
    """provisions one verso gpu pod within rate and dollar caps."""
    if state.exists() and json.loads(state.read_text()).get("status") == "running":
        raise click.ClickException(f"active state already exists: {state}")

    key = load_api_key()
    before = fetch_account(key)
    cand_names = {c.name for c in CANDIDATES}
    existing = [p for p in before["pods"] if p["name"] in cand_names]
    if existing:
        raise click.ClickException(f"verso pod already exists: {existing[0]['id']} ({existing[0]['name']})")
    if before["clientBalance"] < max_usd + 0.50:
        raise click.ClickException(f"balance ${before['clientBalance']:.2f} below safety floor ${max_usd + 0.50:.2f}")

    ssh_pub = (pl.Path.home() / ".runpod/ssh/runpodctl-ssh-key.pub").read_text().strip()
    errors: list[str] = []
    for cand in CANDIDATES:
        price = quote_price(key, cand.gpu_id, cand.cloud)
        click.echo(f"trying {cand.gpu_id} ({cand.cloud}) quoted={price} cap={cand.rate_cap}")
        if not price or price > cand.rate_cap:
            errors.append(f"{cand.gpu_id} {cand.cloud}: price {price} > {cand.rate_cap}")
            continue
        start = time.time()
        mutation = f"""mutation {{ podFindAndDeployOnDemand(input:{{
          cloudType:{cand.cloud}, gpuTypeId:"{cand.gpu_id}", gpuCount:1,
          volumeInGb:0, containerDiskInGb:{disk_gb}, minVcpuCount:6, minMemoryInGb:24,
          imageName:"{IMAGE}", name:"{cand.name}", supportPublicIp:true,
          startSsh:true, ports:"22/tcp",
          env:[{{key:"PUBLIC_KEY",value:{json.dumps(ssh_pub)}}}]
        }}) {{ id costPerHr machine {{ gpuDisplayName }} }} }}"""
        try:
            pod = graphql(key, mutation).get("podFindAndDeployOnDemand")
        except Exception as exc:
            errors.append(f"{cand.gpu_id} {cand.cloud}: {exc}")
            continue
        if not pod:
            errors.append(f"{cand.gpu_id} {cand.cloud}: empty deploy response")
            continue
        rate = float(pod.get("costPerHr") or price)
        if rate > cand.rate_cap:
            terminate_pod(key, pod["id"])
            errors.append(f"{cand.gpu_id} {cand.cloud}: actual rate {rate} > {cand.rate_cap}, terminated")
            continue
        record = {
            "id": pod["id"],
            "name": cand.name,
            "gpu": cand.gpu_id,
            "cloud": cand.cloud,
            "machine_gpu": (pod.get("machine") or {}).get("gpuDisplayName"),
            "rate": rate,
            "start": start,
            "max_wall_s": cand.max_wall_s,
            "max_usd": max_usd,
            "deadline": start + min(cand.max_wall_s, max_usd / max(rate, 1e-6) * 3600.0),
            "balance_before": before["clientBalance"],
            "status": "running",
        }
        write_json_atomic(state, record)
        click.echo(json.dumps(record, indent=2))
        return
    raise click.ClickException("all gpu candidates failed:\n  " + "\n  ".join(errors))


@cli.command()
@click.option("--state", required=True, type=click.Path(exists=True, path_type=pl.Path))
@click.option("--wait-sec", default=180, show_default=True, type=int)
def ssh(state: pl.Path, wait_sec: int) -> None:
    """waits for public ssh port and prints '<ip> <port>'."""
    rec = json.loads(state.read_text())
    key = load_api_key()
    end = time.time() + wait_sec
    while time.time() < end:
        pod = find_pod(rec, fetch_account(key))
        if pod is None:
            raise click.ClickException(f"pod {rec['id']} not found")
        for port in (pod.get("runtime") or {}).get("ports") or []:
            if port.get("privatePort") == 22 and port.get("isIpPublic"):
                click.echo(f"{port['ip']} {port['publicPort']}")
                return
        time.sleep(5)
    raise click.ClickException("timed out waiting for public ssh port")


@cli.command()
def status() -> None:
    """prints current balance, spend/hr, and active pods."""
    acc = fetch_account(load_api_key())
    click.echo(json.dumps(acc, indent=2))


@cli.command()
@click.option("--state", required=True, type=click.Path(exists=True, path_type=pl.Path))
@click.option("--ledger", default="out/runpod_spend.jsonl", show_default=True, type=click.Path(path_type=pl.Path))
def down(state: pl.Path, ledger: pl.Path) -> None:
    """terminates only verso's tracked pod and verifies it is absent."""
    rec = json.loads(state.read_text())
    key = load_api_key()
    if rec.get("status") == "terminated":
        click.echo(json.dumps({"already_terminated": True, "id": rec["id"]}))
        return
    acc = fetch_account(key)
    if find_pod(rec, acc) is not None:
        terminate_pod(key, rec["id"])
    after = acc
    for _ in range(24):
        after = fetch_account(key)
        if find_pod(rec, after) is None:
            break
        time.sleep(5)
    else:
        raise click.ClickException(f"pod {rec['id']} still present after terminate")

    end = time.time()
    elapsed = end - rec["start"]
    updated = {
        **rec,
        "status": "terminated",
        "end": end,
        "elapsed_s": round(elapsed, 2),
        "usd_booked": round(float(rec["rate"]) * elapsed / 3600.0, 4),
        "balance_after": after["clientBalance"],
        "verified_absent": True,
    }
    write_json_atomic(state, updated)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(updated) + "\n")
    click.echo(json.dumps(updated, indent=2))


if __name__ == "__main__":
    cli()
