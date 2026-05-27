"""IP to ASN mapping with on-disk cache and deterministic offline fallback."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Dict

from src.utils.io import read_json, write_json


class IPASNMapper:
    """Map IP addresses to ASN-like identifiers.

    Offline fallback:
    - private/reserved => AS_PRIVATE
    - public => deterministic pseudo ASN derived from first two octets
    """

    def __init__(
        self,
        cache_path: str | Path,
        prefix_overrides: dict[str, str] | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        if self.cache_path.exists():
            try:
                self.cache: Dict[str, str] = dict(read_json(self.cache_path))
            except Exception:
                self.cache = {}
        else:
            self.cache = {}
        self.prefix_overrides: list[tuple[ipaddress._BaseNetwork, str]] = []
        self._load_prefix_overrides(prefix_overrides or {})

    def save(self) -> None:
        write_json(self.cache_path, self.cache)

    def _load_prefix_overrides(self, raw: dict[str, str]) -> None:
        for cidr, asn in raw.items():
            try:
                net = ipaddress.ip_network(str(cidr), strict=False)
            except ValueError:
                continue
            self.prefix_overrides.append((net, str(asn)))

    def _match_override(self, ip: str) -> str | None:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return None
        for net, asn in self.prefix_overrides:
            if addr in net:
                return asn
        return None

    def map_ip(self, ip: str | None) -> str | None:
        if not ip:
            return None

        override_asn = self._match_override(ip)
        if override_asn is not None:
            self.cache[ip] = override_asn
            return override_asn

        if ip in self.cache:
            return self.cache[ip]

        asn = self._offline_fallback(ip)
        self.cache[ip] = asn
        return asn

    @staticmethod
    def _offline_fallback(ip: str) -> str:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return "AS_UNKNOWN"

        if addr.is_private or addr.is_loopback or addr.is_link_local:
            return "AS_PRIVATE"
        if addr.is_multicast or addr.is_unspecified or addr.is_reserved:
            return "AS_UNKNOWN"

        octets = ip.split(".")
        if len(octets) != 4:
            return "AS_UNKNOWN"
        pseudo = int(octets[0]) * 256 + int(octets[1])
        return f"AS{pseudo}"
