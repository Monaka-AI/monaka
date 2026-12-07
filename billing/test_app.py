# -*- coding: utf-8 -*-
"""課金サービスのテスト (pytest)。Stripe と Auth0 には接続せず、偽物とテスト用の鍵で確かめる"""

import datetime as dt
import hashlib
import hmac
import json
import time
import urllib.parse

import httpx
import jwt
import pytest

from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.testclient import TestClient

import app as billing

try:
    from monaka import mcp_usage
except ImportError:
    import mcp_usage

WEBHOOK_SECRET = "whsec_test"
ISSUER = "https://tenant.example.com/"
CLIENT_ID = "client123"
USER = "google-oauth2|111"
LOOKUP = billing.DEFAULT_LOOKUP_KEYS


def settings(**kw):
    env = {"MONAKA_BILLING_BASE_URL": "http://testserver", "MONAKA_BILLING_OAUTH_ISSUER": ISSUER,
           "MONAKA_BILLING_CLIENT_ID": CLIENT_ID, "MONAKA_BILLING_CLIENT_SECRET": "secret",
           "MONAKA_BILLING_SESSION_SECRET": "session-secret", "STRIPE_WEBHOOK_SECRET": WEBHOOK_SECRET,
           "MONAKA_BILLING_MCP_URL": "https://mcp.example.com/mcp"}
    env.update(kw)
    return billing.Settings(env)


class FakeStripe:
    def __init__(self):
        self.checkouts, self.portals, self.subs = [], [], {}
        self._prices = {
            LOOKUP["pack"]: {"id": "price_pack", "lookup_key": LOOKUP["pack"], "unit_amount": 500, "currency": "jpy",
                             "recurring": None},
            LOOKUP["light"]: {"id": "price_light", "lookup_key": LOOKUP["light"], "unit_amount": 1000,
                              "currency": "jpy", "recurring": {"interval": "month"}},
            LOOKUP["standard"]: {"id": "price_std", "lookup_key": LOOKUP["standard"], "unit_amount": 3000,
                                 "currency": "jpy", "recurring": {"interval": "month"}},
            LOOKUP["light_yearly"]: {"id": "price_ly", "lookup_key": LOOKUP["light_yearly"], "unit_amount": 10000,
                                     "currency": "jpy", "recurring": {"interval": "year"}},
        }

    def prices(self, keys):
        return self._prices

    def create_checkout(self, params):
        self.checkouts.append(params)
        return "https://checkout.stripe.test/s/1"

    def create_portal(self, customer, return_url):
        self.portals.append((customer, return_url))
        return "https://billing.stripe.test/p/1"

    def get_subscription(self, sid):
        return self.subs[sid]


def subscription(sid, status, lookup, end, user=USER, customer="cus_1"):
    return {"id": sid, "object": "subscription", "status": status, "customer": customer,
            "metadata": {"user_id": user, "product": "x"},
            "items": {"data": [{"price": {"lookup_key": lookup}, "current_period_end": end}]}}


def sign(payload: bytes, secret=WEBHOOK_SECRET, ts=None):
    ts = ts or int(time.time())
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + payload, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def post_event(client, event, secret=WEBHOOK_SECRET):
    payload = json.dumps(event).encode()
    return client.post("/webhook", content=payload, headers={"stripe-signature": sign(payload, secret),
                                                             "content-type": "application/json"})


@pytest.fixture
def env():
    store = mcp_usage.MemoryUsageStore(free_quota=100)
    fake = FakeStripe()
    s = settings()
    app = billing.create_app(s, store, fake, billing.OIDC(s, http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(404)))))
    return TestClient(app), store, fake


# ---------------------------------------------------------------------------
# Webhook
# ---------------------------------------------------------------------------

def test_webhook_rejects_bad_signature(env):
    client, store, _ = env
    assert post_event(client, {"id": "evt_x", "type": "x"}, secret="wrong").status_code == 400
    assert client.post("/webhook", content=b"{}").status_code == 400


def test_pack_purchase_is_applied_once(env):
    client, store, _ = env
    ev = {"id": "evt_pack1", "type": "checkout.session.completed", "data": {"object": {
        "id": "cs_1", "mode": "payment", "payment_status": "paid", "customer": "cus_1",
        "client_reference_id": USER, "metadata": {"user_id": USER, "product": "pack"}}}}
    r = post_event(client, ev)
    assert r.status_code == 200 and "pack +4000" in r.json()["result"]
    assert post_event(client, ev).json()["result"] == "duplicate"
    st = store.status(USER)
    assert st.credits == 4000 and st.remaining == 4100
    acc = store.get_account(USER)
    assert acc.stripe_customer_id == "cus_1" and store.find_user_by_customer("cus_1") == USER
    days = (acc.credits_until - dt.datetime.now(dt.timezone.utc)).days
    assert 363 <= days <= 365
    # 2 つ目のパックで足され、期限は延びる
    ev2 = dict(ev, id="evt_pack2")
    post_event(client, ev2)
    assert store.status(USER).credits == 8000


def test_pack_unpaid_then_async_success(env):
    client, store, _ = env
    obj = {"id": "cs_2", "mode": "payment", "payment_status": "unpaid", "client_reference_id": USER,
           "metadata": {"user_id": USER, "product": "pack"}}
    assert post_event(client, {"id": "evt_a", "type": "checkout.session.completed",
                               "data": {"object": obj}}).json()["result"] == "pack not paid yet"
    assert store.status(USER).credits == 0
    post_event(client, {"id": "evt_b", "type": "checkout.session.async_payment_succeeded",
                        "data": {"object": dict(obj, payment_status="paid")}})
    assert store.status(USER).credits == 4000


def test_expired_pack_credits_are_not_usable():
    store = mcp_usage.MemoryUsageStore(free_quota=100)
    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    store.billing_update(USER, None, "test", "pack", add_credits=500, credits_until=past)
    st = store.status(USER)
    assert st.credits == 0 and st.remaining == 100
    # 期限切れの残高に足す場合は 0 から数え直す
    store.billing_update(USER, None, "test", "pack", add_credits=4000,
                         credits_until=dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=365))
    assert store.status(USER).credits == 4000


def test_subscription_lifecycle(env):
    client, store, fake = env
    end = int(time.time()) + 30 * 86400
    fake.subs["sub_1"] = subscription("sub_1", "active", LOOKUP["light"], end)
    r = post_event(client, {"id": "evt_s1", "type": "checkout.session.completed", "data": {"object": {
        "id": "cs_3", "mode": "subscription", "subscription": "sub_1", "customer": "cus_1",
        "client_reference_id": USER, "metadata": {"user_id": USER, "product": "light"}}}})
    assert "plan light" in r.json()["result"]
    st = store.status(USER)
    assert st.plan == "light" and st.monthly_quota == 10000
    acc = store.get_account(USER)
    assert acc.stripe_subscription_id == "sub_1"
    assert acc.plan_until == dt.datetime.fromtimestamp(end, dt.timezone.utc) + dt.timedelta(days=3)
    # ポータルでスタンダードに変更 (イベントの中身が古くても、最新のサブスクを取り直す)
    fake.subs["sub_1"] = subscription("sub_1", "active", LOOKUP["standard"], end)
    stale = subscription("sub_1", "active", LOOKUP["light"], end)
    post_event(client, {"id": "evt_s2", "type": "customer.subscription.updated", "data": {"object": stale}})
    assert store.status(USER).plan == "standard"
    # 支払いの失敗 (再請求中) はプランを保つ
    fake.subs["sub_1"] = subscription("sub_1", "past_due", LOOKUP["standard"], end)
    post_event(client, {"id": "evt_s3", "type": "customer.subscription.updated", "data": {"object": stale}})
    assert store.status(USER).plan == "standard"
    # 解約されると free に戻る
    gone = subscription("sub_1", "canceled", LOOKUP["standard"], end)
    r = post_event(client, {"id": "evt_s4", "type": "customer.subscription.deleted", "data": {"object": gone}})
    assert "plan free" in r.json()["result"]
    st = store.status(USER)
    assert st.plan == "free" and st.monthly_quota == 100
    assert store.get_account(USER).stripe_subscription_id is None


def test_old_subscription_deletion_does_not_cancel_new_one(env):
    client, store, fake = env
    end = int(time.time()) + 30 * 86400
    fake.subs["sub_new"] = subscription("sub_new", "active", LOOKUP["light_yearly"], end)
    post_event(client, {"id": "evt_n", "type": "customer.subscription.created",
                        "data": {"object": fake.subs["sub_new"]}})
    old = subscription("sub_old", "canceled", LOOKUP["light"], end)
    r = post_event(client, {"id": "evt_o", "type": "customer.subscription.deleted", "data": {"object": old}})
    assert r.json()["result"] == "other subscription"
    assert store.status(USER).plan == "light"


def test_subscription_user_found_by_customer(env):
    client, store, fake = env
    store.link_customer(USER, "cus_9")
    end = int(time.time()) + 30 * 86400
    sub = subscription("sub_9", "active", LOOKUP["standard"], end)
    sub["metadata"] = {}
    sub["customer"] = "cus_9"
    fake.subs["sub_9"] = sub
    post_event(client, {"id": "evt_9", "type": "customer.subscription.created", "data": {"object": sub}})
    assert store.status(USER).plan == "standard"


def test_webhook_error_returns_500_for_retry(env):
    client, store, fake = env
    sub = subscription("sub_missing", "active", LOOKUP["light"], 0)
    r = post_event(client, {"id": "evt_e", "type": "customer.subscription.updated", "data": {"object": sub}})
    assert r.status_code == 500  # get_subscription が失敗 (KeyError) -> Stripe が送り直す
    fake.subs["sub_missing"] = subscription("sub_missing", "active", LOOKUP["light"], int(time.time()) + 86400)
    assert post_event(client, {"id": "evt_e", "type": "customer.subscription.updated",
                               "data": {"object": sub}}).status_code == 200
    assert store.status(USER).plan == "light"


def test_unknown_event_is_ignored(env):
    client, _, _ = env
    assert post_event(client, {"id": "evt_i", "type": "charge.refunded", "data": {"object": {}}}).json()["result"] \
        == "ignored charge.refunded"


# ---------------------------------------------------------------------------
# ページ・購入・ポータル
# ---------------------------------------------------------------------------

def sign_in(client):
    """セッションにサインイン済みの利用者を入れる (Starlette の SessionMiddleware と同じ形式のクッキーを作る)"""
    import itsdangerous
    signer = itsdangerous.TimestampSigner("session-secret")
    data = base64_json({"user": {"sub": USER, "email": "u@example.com", "name": "U"}, "csrf": "tok"})
    client.cookies.set("monaka_billing", signer.sign(data).decode())


def base64_json(obj):
    import base64
    return base64.b64encode(json.dumps(obj).encode())


def test_index_signed_out_shows_prices_and_login(env):
    client, _, _ = env
    r = client.get("/")
    assert r.status_code == 200
    assert "500円" in r.text and "1,000円 / 月" in r.text and "10,000円 / 年" in r.text
    assert 'href="/login"' in r.text and "/checkout" not in r.text


def test_index_signed_in_shows_status(env):
    client, store, _ = env
    sign_in(client)
    store.commit(USER, "parse", 3)
    r = client.get("/")
    assert USER in r.text and "3文" in r.text and "97文" in r.text and 'action="/checkout"' in r.text
    assert "お支払いの管理" not in r.text  # Stripe の顧客がまだない


def test_checkout_requires_csrf_and_creates_session(env):
    client, store, fake = env
    sign_in(client)
    assert client.post("/checkout", data={"product": "pack", "csrf": "bad"}, follow_redirects=False).status_code == 400
    r = client.post("/checkout", data={"product": "pack", "csrf": "tok"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "https://checkout.stripe.test/s/1"
    p = fake.checkouts[-1]
    assert p["mode"] == "payment" and p["line_items"] == [{"price": "price_pack", "quantity": 1}]
    assert p["client_reference_id"] == USER and p["metadata"] == {"user_id": USER, "product": "pack"}
    assert p["customer_email"] == "u@example.com" and p["customer_creation"] == "always"
    r = client.post("/checkout", data={"product": "light", "csrf": "tok"}, follow_redirects=False)
    p = fake.checkouts[-1]
    assert p["mode"] == "subscription" and p["subscription_data"]["metadata"]["user_id"] == USER
    assert client.post("/checkout", data={"product": "nope", "csrf": "tok"}).status_code == 400


def test_checkout_signed_out_redirects_to_login(env):
    client, _, _ = env
    r = client.post("/checkout", data={"product": "pack", "csrf": "x"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_second_subscription_goes_to_portal_and_portal_works(env):
    client, store, fake = env
    sign_in(client)
    store.link_customer(USER, "cus_1")
    store.billing_update(USER, None, "test", "sub", set_fields={
        "plan": "light", "plan_until": dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=10),
        "stripe_subscription_id": "sub_1"})
    r = client.post("/checkout", data={"product": "standard", "csrf": "tok"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/" and not fake.checkouts
    assert "すでにサブスクを契約しています" in client.get("/").text
    # パックは追加で買える (既存の顧客を使う)
    client.post("/checkout", data={"product": "pack", "csrf": "tok"}, follow_redirects=False)
    assert fake.checkouts[-1]["customer"] == "cus_1" and "customer_creation" not in fake.checkouts[-1]
    r = client.post("/portal", data={"csrf": "tok"}, follow_redirects=False)
    assert r.headers["location"] == "https://billing.stripe.test/p/1"
    assert fake.portals == [("cus_1", "http://testserver/")]


# ---------------------------------------------------------------------------
# サインイン (OpenID Connect)
# ---------------------------------------------------------------------------

def test_oidc_login_and_callback():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="k1", use="sig", alg="RS256")
    state = {}

    def handler(request: httpx.Request):
        url = str(request.url)
        if url.endswith("/.well-known/openid-configuration"):
            return httpx.Response(200, json={"authorization_endpoint": ISSUER + "authorize",
                                             "token_endpoint": ISSUER + "oauth/token",
                                             "jwks_uri": ISSUER + ".well-known/jwks.json"})
        if url.endswith("/oauth/token"):
            form = urllib.parse.parse_qs(request.content.decode())
            assert form["code"] == ["thecode"] and form["client_secret"] == ["secret"]
            assert 43 <= len(form["code_verifier"][0]) <= 128
            now = int(time.time())
            tok = jwt.encode({"iss": ISSUER, "aud": CLIENT_ID, "sub": USER, "email": "u@example.com",
                              "nonce": state["nonce"], "iat": now, "exp": now + 600},
                             key, algorithm="RS256", headers={"kid": "k1"})
            return httpx.Response(200, json={"id_token": tok})
        return httpx.Response(404)

    s = settings()
    oidc = billing.OIDC(s, http=httpx.Client(transport=httpx.MockTransport(handler)))
    # PyJWKClient は urllib で取得するので、取得部分を差し替える
    oidc._jwks = jwt.PyJWKClient(ISSUER + ".well-known/jwks.json")
    oidc._jwks.fetch_data = lambda: {"keys": [jwk]}
    store = mcp_usage.MemoryUsageStore()
    client = TestClient(billing.create_app(s, store, FakeStripe(), oidc))
    r = client.get("/login", follow_redirects=False)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(r.headers["location"]).query)
    assert r.headers["location"].startswith(ISSUER + "authorize?")
    assert q["client_id"] == [CLIENT_ID] and q["code_challenge_method"] == ["S256"]
    assert q["redirect_uri"] == ["http://testserver/callback"]
    state["nonce"] = q["nonce"][0]
    # state が違えば失敗
    r = client.get("/callback", params={"code": "thecode", "state": "wrong"}, follow_redirects=False)
    assert r.headers["location"] == "/" and "サインインできませんでした" in client.get("/").text
    r = client.get("/login", follow_redirects=False)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(r.headers["location"]).query)
    state["nonce"] = q["nonce"][0]
    r = client.get("/callback", params={"code": "thecode", "state": q["state"][0]}, follow_redirects=False)
    assert r.status_code == 302
    assert USER in client.get("/").text
    r = client.get("/logout", follow_redirects=False)
    assert r.headers["location"].startswith(ISSUER + "v2/logout?")
    assert USER not in client.get("/").text
