"""Who is calling: a bearer token becomes a principal with roles, and an endpoint names
the roles it accepts."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from prism import config
from prism.api import auth

TOKENS = {
    "scorer": "scorer-secret",
    "viewer": "viewer-secret",
    "analyst": "analyst-secret",
    "customer": "customer-secret",
    "label_feed": "label-secret",
}


@pytest.fixture(autouse=True)
def static_tokens(monkeypatch):
    monkeypatch.setitem(config.load_config()["api"], "credentials", dict(TOKENS))
    monkeypatch.setitem(config.load_config()["auth"], "mode", "static")
    monkeypatch.setitem(config.load_config()["api"], "demo_login", False)


def test_each_static_token_names_its_role():
    assert auth.static_principal("scorer-secret") == auth.Principal("static:scorer", frozenset({"scorer"}))
    assert auth.static_principal("label-secret").roles == frozenset({"label_feed"})


def test_the_analyst_also_reads_the_boards():
    analyst = auth.Principal("static:analyst", frozenset({"analyst"}))
    assert analyst.has("viewer")
    assert analyst.has("analyst")
    assert not analyst.has("scorer")
    assert auth.implied_roles({"analyst"}) == frozenset({"analyst", "viewer"})


def test_an_unknown_token_matches_nothing():
    assert auth.static_principal("nope") is None
    assert auth.static_principal("café") is None, "a non-ASCII token is a mismatch, not an error"


def test_a_shared_or_placeholder_token_refuses_to_serve(monkeypatch):
    monkeypatch.setitem(config.load_config()["api"], "credentials", {**TOKENS, "viewer": "scorer-secret"})
    with pytest.raises(HTTPException) as shared:
        auth.static_principal("scorer-secret")
    assert shared.value.status_code == 503

    monkeypatch.setitem(
        config.load_config()["api"], "credentials", {**TOKENS, "analyst": "replace-with-a-long-random-string"}
    )
    with pytest.raises(HTTPException) as placeholder:
        auth.static_principal("scorer-secret")
    assert placeholder.value.status_code == 503


def test_no_token_configured_refuses_to_serve(monkeypatch):
    monkeypatch.setitem(config.load_config()["api"], "credentials", {role: "" for role in TOKENS})
    with pytest.raises(HTTPException) as none:
        auth.static_principal("anything")
    assert none.value.status_code == 503


def test_current_principal_needs_a_bearer_token():
    for header in (None, "", "Basic abc", "Bearer ", "Bearer wrong"):
        with pytest.raises(HTTPException) as refused:
            auth.current_principal(header)
        assert refused.value.status_code == 401
        assert refused.value.headers["WWW-Authenticate"] == "Bearer"
    assert auth.current_principal("Bearer viewer-secret").roles == frozenset({"viewer"})


def test_requires_answers_403_naming_the_roles():
    check = auth.requires("viewer", "analyst")
    customer = auth.Principal("static:customer", frozenset({"customer"}))
    with pytest.raises(HTTPException) as refused:
        check(customer)
    assert refused.value.status_code == 403
    assert "viewer, analyst" in refused.value.detail

    analyst = auth.Principal("static:analyst", frozenset({"analyst"}))
    assert check(analyst) is analyst


def test_demo_login_needs_static_mode(monkeypatch):
    monkeypatch.setitem(config.load_config()["api"], "demo_login", True)
    auth.check_auth_settings()  # static with demo: fine

    monkeypatch.setitem(config.load_config()["auth"], "mode", "oidc")
    with pytest.raises(RuntimeError, match="demo_login"):
        auth.check_auth_settings()

    monkeypatch.setitem(config.load_config()["api"], "demo_login", False)
    monkeypatch.setitem(config.load_config()["auth"], "mode", "ldap")
    with pytest.raises(RuntimeError, match="auth.mode"):
        auth.check_auth_settings()
