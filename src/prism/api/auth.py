"""Who is calling, and what they may do.

A request's bearer token becomes a ``Principal``: a subject and the roles it holds. In
``static`` mode (development and the demo) the token is matched against one configured
token per role; in ``oidc`` mode it is a JWT from the bank's identity provider, checked
against the provider's published keys (``prism.api.oidc``). Each endpoint names the roles
it accepts with ``requires(...)``.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Callable, Iterable

from fastapi import Depends, Header, HTTPException

from prism import config

ROLES = ("scorer", "viewer", "analyst", "customer", "label_feed", "monitor")
# A role that brings others with it: an analyst reads the boards it works from.
IMPLIES = {"analyst": frozenset({"viewer"})}
MODES = ("static", "oidc")
# Signatures only a key pair can make: a shared-secret or unsigned token must never pass.
ASYMMETRIC_ALGORITHMS = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA")

PLACEHOLDER_CREDENTIALS = {
    "replace-with-a-long-random-string",
    "replace-with-another-long-random-string",
    "replace-with-a-third-long-random-string",
    "replace-with-a-fourth-long-random-string",
    "replace-with-a-fifth-long-random-string",
}


def implied_roles(roles: Iterable[str]) -> frozenset[str]:
    held = set(roles)
    for role in list(held):
        held |= IMPLIES.get(role, frozenset())
    return frozenset(held)


@dataclass(frozen=True)
class Principal:
    """A caller: who (the token's subject) and the roles the token grants."""

    subject: str
    roles: frozenset[str]

    def has(self, role: str) -> bool:
        return role in implied_roles(self.roles)


def _unauthorised(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def static_credentials() -> dict[str, str]:
    """The configured token of every role, refused with a 503 when none is set, one is a
    placeholder from the example file, or two roles share one."""
    configured = config.get("api.credentials", {}) or {}
    credentials = {name: str(token) for name, token in configured.items() if name in ROLES and token}
    if not credentials:
        raise HTTPException(
            status_code=503,
            detail=f"No credentials are configured: set api.credentials ({', '.join(ROLES)}) in config.local.yaml.",
        )
    if any(token in PLACEHOLDER_CREDENTIALS for token in credentials.values()):
        raise HTTPException(
            status_code=503,
            detail="api.credentials still holds a placeholder from config.local.yaml.example; set real tokens.",
        )
    if len(set(credentials.values())) < len(credentials):
        raise HTTPException(
            status_code=503,
            detail="api.credentials gives the same token to more than one role; each role needs its own.",
        )
    return credentials


def static_principal(token: str) -> Principal | None:
    """The role whose configured token ``token`` is, or None."""
    # Compared as bytes: compare_digest refuses non-ASCII text, and a stray character in a
    # header must be a mismatch, not a 500.
    presented = token.encode("utf-8")
    for role, expected in static_credentials().items():
        if secrets.compare_digest(presented, expected.encode("utf-8")):
            return Principal(f"static:{role}", frozenset({role}))
    return None


def current_principal(authorization: str | None = Header(default=None)) -> Principal:
    """The caller the request's bearer token names; 401 when there is none or it is not
    one this service accepts."""
    scheme, _, token = (authorization or "").partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise _unauthorised("This needs a bearer credential.")
    mode = str(config.get("auth.mode"))
    if mode == "oidc":
        from prism.api import oidc

        return oidc.principal_for(token)
    principal = static_principal(token)
    if principal is None:
        raise _unauthorised("The credential is not one this service accepts.")
    return principal


def requires(*roles: str) -> Callable[..., Principal]:
    """A dependency answering the caller when it holds any of ``roles`` (or a role that
    implies one); 403 naming the roles otherwise."""

    def check(principal: Principal = Depends(current_principal)) -> Principal:
        if not any(principal.has(role) for role in roles):
            raise HTTPException(status_code=403, detail=f"This needs one of these roles: {', '.join(roles)}.")
        return principal

    return check


def check_auth_settings() -> None:
    """Refuse to start on settings that would serve the wrong people."""
    mode = str(config.get("auth.mode"))
    if mode not in MODES:
        raise RuntimeError(f"auth.mode is {mode!r}; it must be one of {', '.join(MODES)}.")
    if config.get("api.demo_login", False) and mode != "static":
        raise RuntimeError(
            "api.demo_login hands out tokens to anyone who can reach the service; it works only with "
            "auth.mode static, never beside the bank's own sign-in."
        )
    if mode == "oidc":
        missing = [key for key in ("issuer", "audience") if not str(config.get(f"auth.oidc.{key}", "") or "")]
        if missing:
            raise RuntimeError(f"auth.mode oidc needs auth.oidc.{' and auth.oidc.'.join(missing)}.")
        algorithms = list(config.get("auth.oidc.algorithms") or [])
        if not algorithms or any(name not in ASYMMETRIC_ALGORITHMS for name in algorithms):
            raise RuntimeError(
                f"auth.oidc.algorithms is {algorithms}; it must list only public-key algorithms "
                f"({', '.join(ASYMMETRIC_ALGORITHMS)})."
            )
