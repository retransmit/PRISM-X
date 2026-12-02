"""Tokens from the bank's OpenID Connect provider.

A token is accepted only when it is a JWT signed with one of the keys the provider
publishes, by an allowed algorithm, for this service's audience, from the configured
issuer, unexpired (within a small leeway), and naming its subject. The bank's roles or
groups are read from a configured claim and mapped to Prism's roles; anything the map
does not name grants nothing. An unreachable provider is reported as unavailable, never
as a bad token, so a provider outage does not look like the caller's fault.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Mapping, Sequence

import httpx
import jwt
from fastapi import HTTPException

from prism import config
from prism.api.auth import Principal


class InvalidToken(Exception):
    """The token is not one this service accepts."""


class ProviderUnavailable(Exception):
    """The provider's keys could not be fetched and none usable are cached."""


def _fetch_json(url: str) -> dict:
    response = httpx.get(url, timeout=5.0)
    response.raise_for_status()
    return response.json()


def _claim(claims: Mapping[str, Any], path: str) -> Any:
    """A claim by dotted path (realm_access.roles), or None."""
    node: Any = claims
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


class OidcVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        algorithms: Sequence[str],
        roles_claim: str,
        role_map: Mapping[str, str],
        leeway_seconds: float,
        jwks_min_refresh_seconds: float,
        jwks_max_age_seconds: float = 600.0,
        jwks_uri: str | None = None,
        fetch_json: Callable[[str], dict] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.issuer = issuer
        self.audience = audience
        self.algorithms = list(algorithms)
        self.roles_claim = roles_claim
        self.role_map = dict(role_map)
        self.leeway = float(leeway_seconds)
        self.min_refresh = float(jwks_min_refresh_seconds)
        self.max_age = float(jwks_max_age_seconds)
        self.jwks_uri = jwks_uri or None
        self.fetch_json = fetch_json or _fetch_json
        self.clock = clock
        self._keys: dict[str, dict] = {}
        self._fetched_at: float | None = None  # the last successful fetch
        self._attempted_at: float | None = None  # the last attempt, failed or not
        self._fetching = False
        self._last_error: Exception | None = None
        self._cond = threading.Condition()

    def _fetch_keys(self) -> dict[str, dict]:
        if self.jwks_uri is None:
            discovery = self.fetch_json(f"{self.issuer.rstrip('/')}/.well-known/openid-configuration")
            if not isinstance(discovery, dict) or not isinstance(discovery.get("jwks_uri"), str):
                raise ValueError("the discovery document names no jwks_uri")
            self.jwks_uri = discovery["jwks_uri"]
        document = self.fetch_json(self.jwks_uri)
        if not isinstance(document, dict) or not isinstance(document.get("keys"), list):
            raise ValueError("the key document holds no list of keys")
        return {str(key["kid"]): key for key in document["keys"] if isinstance(key, dict) and "kid" in key}

    def _refresh(self, now: float) -> None:
        """One fetch of the published keys. Whatever goes wrong, the fetch is over when
        this returns, so a bad answer from the provider can never wedge the cache."""
        try:
            keys = self._fetch_keys()
        except Exception as exc:  # noqa: BLE001  any failure means the provider could not be read
            with self._cond:
                self._last_error = exc
        else:
            with self._cond:
                self._keys, self._fetched_at, self._last_error = keys, now, None
        finally:
            with self._cond:
                self._fetching = False
                self._cond.notify_all()

    def _key_for(self, kid: str) -> dict:
        """The published key ``kid`` names. A missing key is fetched before answering; a
        cache older than jwks_max_age_seconds (so a key the provider withdraws stops
        working) is refreshed beside the request, which answers from the cache meanwhile.
        Never more than one fetch per jwks_min_refresh_seconds, failed ones included; a
        request with a cached key never waits for one."""
        now = self.clock()
        with self._cond:
            stale = self._fetched_at is None or now - self._fetched_at > self.max_age
            missing = kid not in self._keys
            due = self._attempted_at is None or now - self._attempted_at >= self.min_refresh
            start = (missing or stale) and due and not self._fetching
            if start:
                self._attempted_at = now
                self._fetching = True
            elif missing and self._fetching:
                # Another request is fetching; wait for its keys rather than fail.
                self._cond.wait_for(lambda: not self._fetching, timeout=10.0)
        if start and missing:
            self._refresh(now)
        elif start:
            threading.Thread(target=self._refresh, args=(now,), name="oidc-key-refresh", daemon=True).start()
        with self._cond:
            if kid in self._keys:
                return self._keys[kid]
            if not self._keys:
                raise ProviderUnavailable(f"the keys of {self.issuer} could not be fetched: {self._last_error}")
        raise InvalidToken("the token is signed by a key the provider has not published")

    def principal(self, token: str) -> Principal:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise InvalidToken(f"not a signed token: {exc}") from exc
        algorithm = header.get("alg")
        if algorithm not in self.algorithms:
            raise InvalidToken(f"the algorithm {algorithm!r} is not accepted")
        kid = header.get("kid")
        if not kid:
            raise InvalidToken("the token names no signing key")
        try:
            key = jwt.PyJWK(self._key_for(str(kid)), algorithm=algorithm)
            claims = jwt.decode(
                token,
                key.key,
                algorithms=[algorithm],
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except (jwt.PyJWTError, ValueError, TypeError) as exc:
            raise InvalidToken(str(exc)) from exc
        # A string is one value, a list its strings; anything else (a number, an object)
        # grants nothing rather than whatever its keys happen to be.
        values = _claim(claims, self.roles_claim)
        if isinstance(values, str):
            values = [values]
        elif not isinstance(values, list):
            values = []
        roles = {self.role_map[v] for v in values if isinstance(v, str) and v in self.role_map}
        return Principal(str(claims["sub"]), frozenset(roles))


_verifier: OidcVerifier | None = None


def verifier() -> OidcVerifier:
    """The verifier the auth.oidc settings describe, built once."""
    global _verifier
    if _verifier is None:
        settings = config.get("auth.oidc")
        _verifier = OidcVerifier(
            issuer=str(settings["issuer"]),
            audience=str(settings["audience"]),
            algorithms=list(settings["algorithms"]),
            roles_claim=str(settings["roles_claim"]),
            role_map=dict(settings.get("role_map") or {}),
            leeway_seconds=float(settings["leeway_seconds"]),
            jwks_min_refresh_seconds=float(settings["jwks_min_refresh_seconds"]),
            jwks_max_age_seconds=float(settings["jwks_max_age_seconds"]),
            jwks_uri=str(settings.get("jwks_uri") or "") or None,
        )
    return _verifier


def principal_for(token: str) -> Principal:
    """The caller a provider token names: 401 when the token is refused, 503 when the
    provider cannot be reached to check it."""
    try:
        return verifier().principal(token)
    except InvalidToken as exc:
        raise HTTPException(
            status_code=401,
            detail=f"The token was refused: {exc}.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except ProviderUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The identity provider {verifier().issuer} could not be reached to check the token.",
        ) from exc
