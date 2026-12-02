"""Tokens from the bank's OpenID Connect provider: verified against the keys it publishes,
mapped to Prism's roles, and refused for every way a token can be wrong."""

from __future__ import annotations

import time

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

from prism import config
from prism.api import auth, oidc

ISSUER = "https://idp.bank.test/realms/prism"
AUDIENCE = "prism-api"
JWKS_URI = f"{ISSUER}/protocol/openid-connect/certs"


def _key(kid: str):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = RSAAlgorithm.to_jwk(private.public_key(), as_dict=True)
    return private, {**public, "kid": kid, "use": "sig", "alg": "RS256"}


KEY_A, JWK_A = _key("a")
KEY_B, JWK_B = _key("b")
ROGUE, _ = _key("a")  # claims kid "a" but was never published


class Provider:
    """Discovery and the key set, served from memory, counting fetches."""

    def __init__(self, keys: list[dict]):
        self.keys = keys
        self.fetches = 0
        self.attempts = 0
        self.down = False

    def fetch_json(self, url: str) -> dict:
        if url == JWKS_URI:
            self.attempts += 1
        if self.down:
            raise httpx.ConnectError("connection refused")
        if url == f"{ISSUER}/.well-known/openid-configuration":
            return {"issuer": ISSUER, "jwks_uri": JWKS_URI}
        assert url == JWKS_URI
        self.fetches += 1
        return {"keys": list(self.keys)}


def _token(key=KEY_A, kid="a", algorithm="RS256", **claims) -> str:
    now = int(time.time())
    body = {"iss": ISSUER, "aud": AUDIENCE, "sub": "alice", "iat": now, "exp": now + 300,
            "roles": ["prism-analyst", "hr"], **claims}
    return jwt.encode(body, key, algorithm=algorithm, headers={"kid": kid})


def _verifier(provider: Provider, **overrides) -> oidc.OidcVerifier:
    settings = {
        "issuer": ISSUER, "audience": AUDIENCE, "algorithms": ["RS256", "ES256"], "roles_claim": "roles",
        "role_map": {"prism-analyst": "analyst", "prism-viewer": "viewer"}, "leeway_seconds": 30,
        "jwks_min_refresh_seconds": 60, "jwks_max_age_seconds": 600, "fetch_json": provider.fetch_json,
    }
    return oidc.OidcVerifier(**{**settings, **overrides})


def test_a_valid_token_gives_its_subject_and_mapped_roles():
    verifier = _verifier(Provider([JWK_A]))
    assert verifier.principal(_token()) == auth.Principal("alice", frozenset({"analyst"}))


def test_expired_wrong_audience_wrong_issuer_are_refused():
    verifier = _verifier(Provider([JWK_A]))
    now = int(time.time())
    for bad in (
        _token(exp=now - 31),
        _token(aud="another-api"),
        _token(iss="https://idp.elsewhere.test"),
    ):
        with pytest.raises(oidc.InvalidToken):
            verifier.principal(bad)
    # Inside the leeway an expiry still passes.
    assert verifier.principal(_token(exp=now - 5)).subject == "alice"


def test_a_token_without_a_subject_or_expiry_is_refused():
    verifier = _verifier(Provider([JWK_A]))
    now = int(time.time())
    no_subject = jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "exp": now + 300}, KEY_A, "RS256", headers={"kid": "a"})
    no_expiry = jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "sub": "x"}, KEY_A, "RS256", headers={"kid": "a"})
    for bad in (no_subject, no_expiry, "not-a-jwt"):
        with pytest.raises(oidc.InvalidToken):
            verifier.principal(bad)


def test_alg_none_and_hs256_are_refused():
    verifier = _verifier(Provider([JWK_A]))
    claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": "mallory", "exp": int(time.time()) + 300}
    unsigned = jwt.encode(claims, None, algorithm="none", headers={"kid": "a"})
    # HS256 keyed with the public key's text: the classic key-confusion forgery.
    forged = jwt.encode(claims, str(JWK_A["n"]), algorithm="HS256", headers={"kid": "a"})
    for bad in (unsigned, forged):
        with pytest.raises(oidc.InvalidToken):
            verifier.principal(bad)


def test_a_key_the_provider_never_published_is_refused():
    verifier = _verifier(Provider([JWK_A]))
    with pytest.raises(oidc.InvalidToken):
        verifier.principal(_token(key=ROGUE))
    with pytest.raises(oidc.InvalidToken):
        verifier.principal(_token(key=KEY_B, kid="b"))


def test_a_rotated_key_is_fetched_once():
    provider = Provider([JWK_A])
    clock = {"now": 1_000.0}
    verifier = _verifier(provider, clock=lambda: clock["now"])
    verifier.principal(_token())
    assert provider.fetches == 1

    clock["now"] += 61
    provider.keys = [JWK_B]
    assert verifier.principal(_token(key=KEY_B, kid="b")).subject == "alice"
    assert provider.fetches == 2

    for index in range(10):
        with pytest.raises(oidc.InvalidToken):
            verifier.principal(_token(key=KEY_B, kid=f"unknown-{index}"))
    assert provider.fetches == 2, "unknown kids within the refresh interval must not hammer the provider"


def test_an_unreachable_provider_is_unavailable_not_invalid():
    provider = Provider([JWK_A])
    provider.down = True
    with pytest.raises(oidc.ProviderUnavailable):
        _verifier(provider).principal(_token())

    warm = Provider([JWK_A])
    verifier = _verifier(warm)
    verifier.principal(_token())
    warm.down = True
    assert verifier.principal(_token()).subject == "alice", "keys already fetched keep working"


def test_nested_and_single_string_role_claims():
    provider = Provider([JWK_A])
    nested = _verifier(provider, roles_claim="realm_access.roles")
    token = _token(roles=None, realm_access={"roles": ["prism-viewer", "offline_access"]})
    assert nested.principal(token).roles == frozenset({"viewer"})

    single = _verifier(provider, roles_claim="group")
    assert single.principal(_token(group="prism-viewer")).roles == frozenset({"viewer"})

    unmapped = _verifier(provider)
    assert unmapped.principal(_token(roles=["hr", "finance"])).roles == frozenset()


def test_oidc_mode_needs_an_issuer_and_audience(monkeypatch):
    monkeypatch.setitem(config.load_config()["auth"], "mode", "oidc")
    monkeypatch.setitem(config.load_config()["api"], "demo_login", False)
    monkeypatch.setitem(config.load_config()["auth"], "oidc", {**config.load_config()["auth"]["oidc"], "issuer": ""})
    with pytest.raises(RuntimeError, match="issuer"):
        auth.check_auth_settings()


def test_the_service_answers_401_and_503_in_oidc_mode(real_auth, monkeypatch):
    from prism.api.main import app

    monkeypatch.setitem(config.load_config()["auth"], "mode", "oidc")
    monkeypatch.setitem(config.load_config()["api"], "demo_login", False)
    monkeypatch.setitem(
        config.load_config()["auth"], "oidc",
        {**config.load_config()["auth"]["oidc"], "issuer": ISSUER, "audience": AUDIENCE},
    )
    provider = Provider([JWK_A])
    monkeypatch.setattr(oidc, "_verifier", _verifier(provider))
    with TestClient(app) as client:
        assert client.get("/api/v1/stats", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
        viewer = _token(roles=["prism-viewer"])
        assert client.get("/api/v1/stats", headers={"Authorization": f"Bearer {viewer}"}).status_code == 200
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {viewer}"}).json()
        assert me == {"subject": "alice", "roles": ["viewer"]}

        down = Provider([JWK_A])
        down.down = True
        monkeypatch.setattr(oidc, "_verifier", _verifier(down))
        unavailable = client.get("/api/v1/stats", headers={"Authorization": f"Bearer {viewer}"})
        assert unavailable.status_code == 503
        assert ISSUER in unavailable.json()["detail"]


def test_a_withdrawn_key_stops_working_within_the_max_age():
    provider = Provider([JWK_A])
    clock = {"now": 1_000.0}
    verifier = _verifier(provider, clock=lambda: clock["now"])
    assert verifier.principal(_token()).subject == "alice"

    provider.keys = [JWK_B]  # the provider withdraws key a
    clock["now"] += 300
    assert verifier.principal(_token()).subject == "alice", "within the max age the cached key stands"
    clock["now"] += 301
    with pytest.raises(oidc.InvalidToken):
        verifier.principal(_token())


def test_failed_refreshes_are_rate_limited_too():
    provider = Provider([JWK_A])
    provider.down = True
    clock = {"now": 1_000.0}
    # The key URL given directly, so every attempt is a key fetch the provider counts.
    verifier = _verifier(provider, clock=lambda: clock["now"], jwks_uri=JWKS_URI)
    for _ in range(20):
        with pytest.raises(oidc.ProviderUnavailable):
            verifier.principal(_token())
    assert provider.attempts == 1, "a provider outage must not turn every request into a fetch"

    clock["now"] += 61
    provider.down = False
    assert verifier.principal(_token()).subject == "alice"
    assert provider.attempts == 2


def test_a_slow_provider_does_not_stall_tokens_whose_key_is_cached():
    import threading

    provider = Provider([JWK_A])
    clock = {"now": 1_000.0}
    verifier = _verifier(provider, clock=lambda: clock["now"])
    verifier.principal(_token())  # key a cached

    release = threading.Event()
    slow_started = threading.Event()
    original = provider.fetch_json

    def slow(url):
        slow_started.set()
        release.wait(5)
        return original(url)

    verifier.fetch_json = slow
    clock["now"] += 61
    unknown = threading.Thread(target=lambda: pytest.raises(oidc.InvalidToken, verifier.principal,
                                                            _token(key=KEY_B, kid="b")))
    unknown.start()
    assert slow_started.wait(5)
    started = time.monotonic()
    assert verifier.principal(_token()).subject == "alice"
    assert time.monotonic() - started < 1.0, "a cached key must not wait behind a fetch"
    release.set()
    unknown.join(10)


def test_a_malformed_key_document_does_not_wedge_the_verifier():
    provider = Provider([JWK_A])
    clock = {"now": 1_000.0}
    verifier = _verifier(provider, clock=lambda: clock["now"], jwks_uri=JWKS_URI)
    original = provider.fetch_json
    provider.fetch_json = lambda url: ["not", "an", "object"]
    verifier.fetch_json = provider.fetch_json
    with pytest.raises(oidc.ProviderUnavailable):
        verifier.principal(_token())

    verifier.fetch_json = original
    clock["now"] += 61
    started = time.monotonic()
    assert verifier.principal(_token()).subject == "alice"
    assert time.monotonic() - started < 1.0, "a recovered provider must be asked again at once, not after a stall"


def test_a_stale_cache_is_refreshed_without_holding_up_a_cached_key():
    import threading

    provider = Provider([JWK_A])
    clock = {"now": 1_000.0}
    verifier = _verifier(provider, clock=lambda: clock["now"], jwks_uri=JWKS_URI)
    verifier.principal(_token())

    fetched = threading.Event()
    original = provider.fetch_json

    def slow(url):
        time.sleep(1.0)
        result = original(url)
        fetched.set()
        return result

    verifier.fetch_json = slow
    clock["now"] += 601  # past the max age; key a is still cached
    started = time.monotonic()
    assert verifier.principal(_token()).subject == "alice"
    assert time.monotonic() - started < 0.5, "a cached key answers at once; the refresh runs beside it"
    assert fetched.wait(5), "the stale keys are still refreshed"


def test_only_asymmetric_algorithms_may_be_configured(monkeypatch):
    monkeypatch.setitem(config.load_config()["api"], "demo_login", False)
    monkeypatch.setitem(config.load_config()["auth"], "mode", "oidc")
    base = {**config.load_config()["auth"]["oidc"], "issuer": ISSUER, "audience": AUDIENCE}
    for bad in (["RS256", "none"], ["HS256"], []):
        monkeypatch.setitem(config.load_config()["auth"], "oidc", {**base, "algorithms": bad})
        with pytest.raises(RuntimeError, match="algorithms"):
            auth.check_auth_settings()
    monkeypatch.setitem(config.load_config()["auth"], "oidc", {**base, "algorithms": ["RS256", "ES256"]})
    auth.check_auth_settings()


def test_a_roles_claim_of_the_wrong_type_grants_nothing():
    verifier = _verifier(Provider([JWK_A]))
    assert verifier.principal(_token(roles=7)).roles == frozenset()
    assert verifier.principal(_token(roles={"prism-analyst": True})).roles == frozenset()
    assert verifier.principal(_token(roles=["prism-analyst", 3])).roles == frozenset({"analyst"})
