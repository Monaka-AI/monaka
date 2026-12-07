# -*- coding: utf-8 -*-
"""Monaka MCP の購入ページと Stripe の Webhook (課金サービス)

MCP サーバーとは別のサービスとして動かす。利用者は MCP と同じ Auth0 のアカウントでサインインし、
Stripe Checkout でパックやサブスクを購入する。支払いの結果は Stripe の Webhook で受け取り、
MCP サーバーと同じ保存先 (Firestore) のプラン・パック残高を更新する (:py:mod:`mcp_usage`)。

ページと受け口:

* ``GET /``: 購入ページ (サインインすると、今のプラン・残り文数と購入ボタンを表示する)
* ``GET /login`` / ``GET /callback`` / ``GET /logout``: Auth0 (OpenID Connect) でのサインイン
* ``POST /checkout``: Stripe Checkout へ移動する (フォームの ``product`` で商品を選ぶ)
* ``POST /portal``: Stripe のカスタマーポータル (解約・カードの変更・領収書) へ移動する
* ``POST /webhook``: Stripe の Webhook
* ``GET /healthz``: 動作確認

商品 (Stripe の価格は lookup key で探す):

* ``pack``: パック (1 回払い)。``MONAKA_BILLING_PACK_SENTENCES`` 文 (既定 4,000) をパック残高に足し、
  期限を購入から ``MONAKA_BILLING_PACK_DAYS`` 日 (既定 365) にする (前の期限より遅い場合)
* ``light`` / ``standard`` / ``light_yearly``: サブスク。プランを設定し、期限を Stripe の請求期間の終わり
  (+ ``MONAKA_BILLING_GRACE_DAYS`` 日) にする。解約・支払いの停止で free に戻す

環境変数:

* ``MONAKA_BILLING_BASE_URL``: このサービスの公開 URL (例: ``https://billing.example.com``)
* ``MONAKA_BILLING_OAUTH_ISSUER``: Auth0 などの issuer (例: ``https://<テナント>/``)。MCP サーバーと同じにする
* ``MONAKA_BILLING_CLIENT_ID`` / ``MONAKA_BILLING_CLIENT_SECRET``: Auth0 のアプリケーション (Regular Web Application)
* ``MONAKA_BILLING_SESSION_SECRET``: サインイン状態のクッキーの署名鍵
* ``STRIPE_SECRET_KEY`` / ``STRIPE_WEBHOOK_SECRET``: Stripe の秘密鍵と Webhook の署名シークレット
* ``MONAKA_BILLING_LOOKUP_KEYS``: 商品と Stripe の価格の lookup key の対応 (例: ``pack=monaka_pack_4000,light=...``)。
  既定は :py:data:`DEFAULT_LOOKUP_KEYS`
* ``MONAKA_BILLING_MCP_URL``: 案内に表示する MCP サーバーの URL
* ``MONAKA_BILLING_TERMS_URL`` / ``MONAKA_BILLING_PRIVACY_URL`` / ``MONAKA_BILLING_LEGAL_URL``:
  利用規約・プライバシーポリシー・特定商取引法に基づく表記の URL (設定したものをページの下に表示する)
* 利用量の保存先は MCP サーバーと同じ (``MONAKA_MCP_USAGE_BACKEND=firestore`` など。 :py:func:`mcp_usage.create_store`)
"""

import base64
import datetime as dt
import hashlib
import html
import json
import logging
import os
import secrets
import time
import urllib.parse

from typing import Any, Callable, Dict, List, Optional

import httpx
import jwt

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route

try:
    from monaka import mcp_usage
except ImportError:  # イメージでは mcp_usage.py だけをコピーして使う (torch などを入れないため)
    import mcp_usage  # type: ignore

logger = logging.getLogger("monaka_billing")

JST = dt.timezone(dt.timedelta(hours=9))

#: 商品 -> Stripe の価格の lookup key (既定)
DEFAULT_LOOKUP_KEYS: Dict[str, str] = {
    "pack": "monaka_pack_4000",
    "light": "monaka_light_monthly",
    "standard": "monaka_standard_monthly",
    "light_yearly": "monaka_light_yearly",
}

#: 商品の説明。plan はサブスクで設定するプラン (mcp_usage.PLAN_QUOTAS のキー)
PRODUCTS: Dict[str, Dict[str, Any]] = {
    "pack": {"mode": "payment", "name": "パック", "detail": "4,000文 (購入から1年間有効)"},
    "light": {"mode": "subscription", "plan": "light", "name": "ライト (月額)", "detail": "毎月 10,000文"},
    "standard": {"mode": "subscription", "plan": "standard", "name": "スタンダード (月額)", "detail": "毎月 40,000文"},
    "light_yearly": {"mode": "subscription", "plan": "light", "name": "ライト (年額)", "detail": "毎月 10,000文"},
}

#: サブスクの状態のうち、プランを使えるもの (past_due は Stripe が再請求している間)
ACTIVE_STATUSES = ("active", "trialing", "past_due")

PLAN_NAMES = {"free": "無料", "light": "ライト", "standard": "スタンダード"}


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def _parse_lookup_keys(s: Optional[str]) -> Dict[str, str]:
    keys = dict(DEFAULT_LOOKUP_KEYS)
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip() not in PRODUCTS:
                raise ValueError(f"unknown product in MONAKA_BILLING_LOOKUP_KEYS: {k.strip()}")
            keys[k.strip()] = v.strip()
    return keys


class Settings:
    """課金サービスの設定 (環境変数から読み込む)"""

    def __init__(self, env: Optional[Dict[str, str]] = None) -> None:
        e = os.environ if env is None else env
        self.base_url = (e.get("MONAKA_BILLING_BASE_URL") or "http://localhost:8000").rstrip("/")
        issuer = e.get("MONAKA_BILLING_OAUTH_ISSUER") or e.get("MONAKA_MCP_OAUTH_ISSUER") or ""
        self.issuer = issuer if not issuer or issuer.endswith("/") else issuer + "/"
        self.client_id = e.get("MONAKA_BILLING_CLIENT_ID") or ""
        self.client_secret = e.get("MONAKA_BILLING_CLIENT_SECRET") or ""
        self.session_secret = e.get("MONAKA_BILLING_SESSION_SECRET") or ""
        self.stripe_secret_key = e.get("STRIPE_SECRET_KEY") or ""
        self.stripe_webhook_secret = e.get("STRIPE_WEBHOOK_SECRET") or ""
        self.lookup_keys = _parse_lookup_keys(e.get("MONAKA_BILLING_LOOKUP_KEYS"))
        self.pack_sentences = int(e.get("MONAKA_BILLING_PACK_SENTENCES") or 4000)
        self.pack_days = int(e.get("MONAKA_BILLING_PACK_DAYS") or 365)
        self.grace_days = int(e.get("MONAKA_BILLING_GRACE_DAYS") or 3)
        self.mcp_url = e.get("MONAKA_BILLING_MCP_URL") or ""
        self.links = [(label, e.get(name)) for label, name in (
            ("利用規約", "MONAKA_BILLING_TERMS_URL"), ("プライバシーポリシー", "MONAKA_BILLING_PRIVACY_URL"),
            ("特定商取引法に基づく表記", "MONAKA_BILLING_LEGAL_URL")) if e.get(name)]

    @property
    def secure_cookie(self) -> bool:
        return self.base_url.startswith("https://")


# ---------------------------------------------------------------------------
# Stripe
# ---------------------------------------------------------------------------

def _to_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return json.loads(str(obj))


class StripeGateway:
    """Stripe の API の呼び出し (テストでは同じメソッドを持つ偽物に差し替える)"""

    def __init__(self, secret_key: str) -> None:
        import stripe
        self.client = stripe.StripeClient(secret_key)
        self._prices: Optional[Dict[str, Dict[str, Any]]] = None
        self._prices_at = 0.0

    def prices(self, lookup_keys: List[str]) -> Dict[str, Dict[str, Any]]:
        """lookup key -> 価格 (id, unit_amount, currency, recurring)。10 分キャッシュする"""
        if self._prices is None or time.time() - self._prices_at > 600:
            res = self.client.v1.prices.list(params={"lookup_keys": lookup_keys, "active": True, "limit": 100})
            self._prices = {p["lookup_key"]: _to_dict(p) for p in _to_dict(res)["data"]}
            self._prices_at = time.time()
        return self._prices

    def create_checkout(self, params: Dict[str, Any]) -> str:
        return _to_dict(self.client.v1.checkout.sessions.create(params=params))["url"]

    def create_portal(self, customer: str, return_url: str) -> str:
        return _to_dict(self.client.v1.billing_portal.sessions.create(
            params={"customer": customer, "return_url": return_url}))["url"]

    def get_subscription(self, subscription_id: str) -> Dict[str, Any]:
        return _to_dict(self.client.v1.subscriptions.retrieve(subscription_id))


def verify_webhook(payload: bytes, sig_header: str, secret: str) -> Dict[str, Any]:
    """Stripe の Webhook の署名を確かめて、イベントを返す (不正なら ValueError)"""
    import stripe
    try:
        stripe.WebhookSignature.verify_header(payload.decode("utf-8"), sig_header, secret, tolerance=300)
    except Exception as e:
        raise ValueError(f"invalid signature: {e}") from e
    return json.loads(payload)


# ---------------------------------------------------------------------------
# Webhook の処理
# ---------------------------------------------------------------------------

def _ts(v: Optional[int]) -> Optional[dt.datetime]:
    return dt.datetime.fromtimestamp(int(v), dt.timezone.utc) if v else None


def _period_end(sub: Dict[str, Any]) -> Optional[dt.datetime]:
    """サブスクの今の請求期間の終わり (新しい API ではサブスクの項目ごとに持つ)"""
    if sub.get("current_period_end"):
        return _ts(sub["current_period_end"])
    ends = [i.get("current_period_end") for i in ((sub.get("items") or {}).get("data") or []) if i.get("current_period_end")]
    return _ts(max(ends)) if ends else None


class WebhookHandler:
    """Stripe のイベントを受けて、利用者のプラン・パック残高を更新する

    同じイベントは 1 回だけ処理する (イベント ID を保存先に記録する)。サブスクのイベントは、届く順番が
    前後することがあるので、Stripe から最新のサブスクを取り直して、その状態に合わせる。
    """

    def __init__(self, store: "mcp_usage.UsageStore", settings: Settings, stripe_gw: Optional[StripeGateway]) -> None:
        self.store = store
        self.settings = settings
        self.stripe = stripe_gw
        self.plan_by_lookup = {settings.lookup_keys[k]: p["plan"] for k, p in PRODUCTS.items() if "plan" in p}
        self.pack_lookup = settings.lookup_keys["pack"]

    def handle(self, event: Dict[str, Any]) -> str:
        """イベントを処理して、行ったことを短く返す (ログ用)"""
        etype = event.get("type", "")
        obj = (event.get("data") or {}).get("object") or {}
        if etype in ("checkout.session.completed", "checkout.session.async_payment_succeeded"):
            return self._checkout_completed(event, obj)
        if etype.startswith("customer.subscription."):
            return self._subscription_changed(event, obj)
        return f"ignored {etype}"

    def _user_of(self, obj: Dict[str, Any]) -> Optional[str]:
        meta = obj.get("metadata") or {}
        user = meta.get("user_id") or obj.get("client_reference_id")
        if not user and obj.get("customer"):
            user = self.store.find_user_by_customer(obj["customer"])
        return user

    def _checkout_completed(self, event: Dict[str, Any], session: Dict[str, Any]) -> str:
        user = self._user_of(session)
        if not user:
            logger.error("checkout session %s has no user", session.get("id"))
            return "no user"
        if session.get("customer"):
            self.store.link_customer(user, session["customer"])
        meta = session.get("metadata") or {}
        if session.get("mode") == "payment" and meta.get("product") == "pack":
            if session.get("payment_status") != "paid":
                return "pack not paid yet"  # コンビニ払いなど。async_payment_succeeded で足す
            qty = int(meta.get("quantity") or 1)
            n = self.settings.pack_sentences * qty
            until = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=self.settings.pack_days)
            done = self.store.billing_update(user, event["id"], "stripe", "pack", add_credits=n, credits_until=until)
            return f"pack +{n} for {user}" if done else "duplicate"
        if session.get("mode") == "subscription" and session.get("subscription"):
            return self._apply_subscription(event, user, self._fetch_subscription(session["subscription"]))
        return "checkout completed"

    def _fetch_subscription(self, sub_or_id: Any) -> Dict[str, Any]:
        sid = sub_or_id if isinstance(sub_or_id, str) else sub_or_id.get("id")
        if self.stripe is not None:
            return self.stripe.get_subscription(sid)
        return sub_or_id if isinstance(sub_or_id, dict) else {"id": sid}

    def _subscription_changed(self, event: Dict[str, Any], sub: Dict[str, Any]) -> str:
        latest = self._fetch_subscription(sub) if event.get("type") != "customer.subscription.deleted" else sub
        user = self._user_of(latest) or self._user_of(sub)
        if not user:
            logger.error("subscription %s has no user", sub.get("id"))
            return "no user"
        return self._apply_subscription(event, user, latest)

    def _apply_subscription(self, event: Dict[str, Any], user: str, sub: Dict[str, Any]) -> str:
        if sub.get("customer"):
            self.store.link_customer(user, sub["customer"])
        account = self.store.get_account(user)
        status = sub.get("status")
        if status in ACTIVE_STATUSES and event.get("type") != "customer.subscription.deleted":
            items = (sub.get("items") or {}).get("data") or []
            plans = [self.plan_by_lookup.get(((i.get("price") or {}).get("lookup_key"))) for i in items]
            plans = [p for p in plans if p]
            if not plans:
                logger.error("subscription %s has no known price", sub.get("id"))
                return "unknown price"
            plan = max(plans, key=lambda p: mcp_usage.PLAN_QUOTAS[p])
            end = _period_end(sub)
            until = end + dt.timedelta(days=self.settings.grace_days) if end else None
            done = self.store.billing_update(user, event["id"], "stripe", f"subscription {status}", set_fields={
                "plan": plan, "plan_until": until, "stripe_subscription_id": sub.get("id")})
            return f"plan {plan} until {until} for {user}" if done else "duplicate"
        if status == "incomplete":
            return "subscription incomplete"
        # 解約・支払いの停止など。別の (新しい) サブスクに切り替わっている場合は触らない
        if account.stripe_subscription_id not in (None, sub.get("id")):
            return "other subscription"
        done = self.store.billing_update(user, event["id"], "stripe", f"subscription {status}", set_fields={
            "plan": "free", "plan_until": None, "stripe_subscription_id": None})
        return f"plan free for {user}" if done else "duplicate"


# ---------------------------------------------------------------------------
# サインイン (OpenID Connect)
# ---------------------------------------------------------------------------

class OIDC:
    """Auth0 などの OpenID Connect の認可コードフロー (PKCE 付き)"""

    def __init__(self, settings: Settings, http: Optional[httpx.Client] = None) -> None:
        self.settings = settings
        self.http = http or httpx.Client(timeout=10)
        self._config: Optional[Dict[str, Any]] = None
        self._jwks: Optional[jwt.PyJWKClient] = None

    def config(self) -> Dict[str, Any]:
        if self._config is None:
            r = self.http.get(self.settings.issuer + ".well-known/openid-configuration")
            r.raise_for_status()
            self._config = r.json()
        return self._config

    def authorize_url(self, session: Dict[str, Any]) -> str:
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(48)  # PKCE: 43〜128 文字 (RFC 7636)
        session["oidc"] = {"state": state, "nonce": nonce, "verifier": verifier}
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        q = {"response_type": "code", "client_id": self.settings.client_id, "scope": "openid profile email",
             "redirect_uri": self.settings.base_url + "/callback", "state": state, "nonce": nonce,
             "code_challenge": challenge, "code_challenge_method": "S256"}
        return self.config()["authorization_endpoint"] + "?" + urllib.parse.urlencode(q)

    def callback(self, session: Dict[str, Any], params: Dict[str, str]) -> Dict[str, Any]:
        """認可コードを ID トークンに交換して検証し、利用者の情報 (sub, email, name) を返す"""
        pending = session.pop("oidc", None)
        if not pending or not params.get("state") or not secrets.compare_digest(pending["state"], params["state"]):
            raise ValueError("invalid state")
        if params.get("error"):
            raise ValueError(f"sign-in failed: {params.get('error_description') or params['error']}")
        r = self.http.post(self.config()["token_endpoint"], data={
            "grant_type": "authorization_code", "code": params.get("code", ""),
            "redirect_uri": self.settings.base_url + "/callback", "code_verifier": pending["verifier"],
            "client_id": self.settings.client_id, "client_secret": self.settings.client_secret})
        if r.status_code != 200:
            try:
                err = r.json()
                detail = f" {err.get('error')}: {err.get('error_description')}"
            except ValueError:
                detail = ""
            raise ValueError(f"token request failed: {r.status_code}{detail}")
        claims = self.verify_id_token(r.json().get("id_token", ""))
        if claims.get("nonce") != pending["nonce"]:
            raise ValueError("invalid nonce")
        return {"sub": claims["sub"], "email": claims.get("email") or "", "name": claims.get("name") or ""}

    def verify_id_token(self, token: str) -> Dict[str, Any]:
        if self._jwks is None:
            self._jwks = jwt.PyJWKClient(self.config()["jwks_uri"], cache_keys=True)
        key = self._jwks.get_signing_key_from_jwt(token)
        return jwt.decode(token, key.key, algorithms=["RS256"], audience=self.settings.client_id,
                          issuer=self.settings.issuer, options={"require": ["exp", "iat", "sub"]})

    def logout_url(self) -> str:
        q = urllib.parse.urlencode({"client_id": self.settings.client_id, "returnTo": self.settings.base_url + "/"})
        return self.settings.issuer + "v2/logout?" + q


# ---------------------------------------------------------------------------
# ページ
# ---------------------------------------------------------------------------

_STYLE = """
body{font-family:system-ui,-apple-system,"Hiragino Sans","Noto Sans JP",sans-serif;max-width:760px;margin:2em auto;
padding:0 1em;color:#222;line-height:1.7}
h1{font-size:1.5em}h2{font-size:1.15em;margin-top:2em}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:.5em;text-align:left}
.price{white-space:nowrap}button{padding:.4em 1em;font-size:1em;cursor:pointer}
.note{color:#666;font-size:.9em}.msg{background:#eef6ee;padding:.6em 1em;border-radius:4px}
.err{background:#fbeaea;padding:.6em 1em;border-radius:4px}footer{margin-top:3em;font-size:.85em;color:#666}
code{background:#f4f4f4;padding:0 .3em}
"""


def _e(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _yen(amount: Optional[int], currency: str = "jpy") -> str:
    if amount is None:
        return ""
    return f"{amount:,}円" if currency == "jpy" else f"{amount / 100:,.2f} {currency.upper()}"


def _date(s: Optional[str]) -> str:
    if not s:
        return ""
    return dt.datetime.fromisoformat(s).astimezone(JST).strftime("%Y年%m月%d日")


def _page(settings: Settings, body: str) -> HTMLResponse:
    links = " ・ ".join(f'<a href="{_e(u)}">{_e(label)}</a>' for label, u in settings.links)
    return HTMLResponse(f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Monaka MCP の購入</title>
<style>{_STYLE}</style></head><body><h1>Monaka MCP の購入</h1>{body}<footer>{links}</footer></body></html>""",
                        headers={"Cache-Control": "no-store"})


def _csrf(session: Dict[str, Any]) -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(24)
    return session["csrf"]


def create_app(settings: Optional[Settings] = None, store: Optional["mcp_usage.UsageStore"] = None,
               stripe_gw: Optional[StripeGateway] = None, oidc: Optional[OIDC] = None) -> Starlette:
    """課金サービスの ASGI アプリケーションを作る (引数を省略すると環境変数から作る)"""
    settings = settings or Settings()
    if store is None:
        store = mcp_usage.create_store()
        if store is None:
            raise RuntimeError("set MONAKA_MCP_USAGE_BACKEND (e.g. firestore)")
    if stripe_gw is None and settings.stripe_secret_key:
        stripe_gw = StripeGateway(settings.stripe_secret_key)
    oidc = oidc or OIDC(settings)
    webhook = WebhookHandler(store, settings, stripe_gw)
    if not settings.session_secret:
        raise RuntimeError("set MONAKA_BILLING_SESSION_SECRET")

    def prices() -> Dict[str, Dict[str, Any]]:
        if stripe_gw is None:
            return {}
        try:
            return stripe_gw.prices(list(settings.lookup_keys.values()))
        except Exception:
            logger.exception("failed to load prices")
            return {}

    def plan_rows(price_map: Dict[str, Dict[str, Any]], signed_in: bool, csrf: str) -> str:
        rows = []
        for key, prod in PRODUCTS.items():
            price = price_map.get(settings.lookup_keys[key])
            if price is None:
                continue
            per = {"month": " / 月", "year": " / 年"}.get(((price.get("recurring") or {}).get("interval")), "")
            amount = _yen(price.get("unit_amount"), price.get("currency", "jpy")) + per
            button = (f'<form method="post" action="/checkout"><input type="hidden" name="csrf" value="{_e(csrf)}">'
                      f'<input type="hidden" name="product" value="{_e(key)}"><button>購入</button></form>'
                      if signed_in else "")
            rows.append(f"<tr><td>{_e(prod['name'])}</td><td>{_e(prod['detail'])}</td>"
                        f"<td class=price>{_e(amount)}</td><td>{button}</td></tr>")
        if not rows:
            return '<p class="note">現在、購入できる商品はありません。</p>'
        return "<table><tr><th>商品</th><th>内容</th><th>価格</th><th></th></tr>" + "".join(rows) + "</table>"

    async def index(request: Request) -> Response:
        user = request.session.get("user")
        msg = {"success": '<p class="msg">お支払いありがとうございました。反映まで少し時間がかかることがあります。</p>',
               "cancel": '<p class="msg">購入を取りやめました。</p>'}.get(request.query_params.get("checkout", ""), "")
        err = request.session.pop("error", None)
        if err:
            msg += f'<p class="err">{_e(err)}</p>'
        intro = ("<p>Monaka の MCP サーバー" + (f" (<code>{_e(settings.mcp_url)}</code>)" if settings.mcp_url else "")
                 + " で解析できる文数を購入できます。無料プランでは毎月 100 文まで解析できます。"
                 "月の文数は日本時間の月初に戻り、翌月には繰り越しません。パックの文数は、月の文数を使い切ったあとに使われます。</p>")
        if not user:
            body = (msg + intro + plan_rows(prices(), False, "") +
                    '<p>購入するには、MCP の接続に使っているアカウントでサインインしてください。</p>'
                    '<p><a href="/login"><button>サインイン</button></a></p>')
            return _page(settings, body)
        csrf = _csrf(request.session)
        try:
            st = store.status(user["sub"])
            account = store.get_account(user["sub"])
        except Exception:
            logger.exception("failed to load status")
            return _page(settings, msg + '<p class="err">利用状況を読み込めませんでした。時間をおいてやり直してください。</p>')
        if st.unlimited:
            remain = "無制限"
        else:
            remain = f"{st.remaining:,}文 (今月のプラン {st.monthly_remaining:,}文 + パック {st.credits:,}文)"
        rows = [("アカウント", user.get("email") or user.get("name") or user["sub"]),
                ("利用者 ID", user["sub"]),
                ("プラン", PLAN_NAMES.get(st.plan, st.plan) + (f" ({_date(st.plan_until)} まで)" if st.plan != "free" and st.plan_until else "")),
                ("今月の利用", f"{st.used:,}文"),
                ("使える残り", remain)]
        if st.credits and st.credits_until:
            rows.append(("パックの期限", _date(st.credits_until)))
        status_html = "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in rows) + "</table>"
        portal = (f'<h2>お支払いの管理</h2><p>サブスクの変更・解約、カードの変更、領収書の確認ができます。</p>'
                  f'<form method="post" action="/portal"><input type="hidden" name="csrf" value="{_e(csrf)}">'
                  f'<button>お支払いの管理を開く</button></form>' if account.stripe_customer_id else "")
        body = (msg + intro + "<h2>利用状況</h2>" + status_html + "<h2>購入</h2>" + plan_rows(prices(), True, csrf)
                + '<p class="note">サブスクは毎月 (年額は毎年) 自動で更新されます。いつでも解約でき、解約しても期間の終わりまで使えます。</p>'
                + portal + '<p><a href="/logout">サインアウト</a></p>')
        return _page(settings, body)

    async def login(request: Request) -> Response:
        try:
            return RedirectResponse(oidc.authorize_url(request.session), status_code=302)
        except Exception:
            logger.exception("failed to start sign-in")
            return PlainTextResponse("sign-in is not available", status_code=503)

    async def callback(request: Request) -> Response:
        try:
            user = oidc.callback(request.session, dict(request.query_params))
        except Exception as e:
            logger.warning("sign-in failed: %s", e)
            request.session["error"] = "サインインできませんでした。もう一度お試しください。"
            return RedirectResponse("/", status_code=302)
        request.session.clear()
        request.session["user"] = user
        return RedirectResponse("/", status_code=302)

    async def logout(request: Request) -> Response:
        request.session.clear()
        try:
            return RedirectResponse(oidc.logout_url(), status_code=302)
        except Exception:
            return RedirectResponse("/", status_code=302)

    async def _form_user(request: Request):
        user = request.session.get("user")
        form = await request.form()
        if not user:
            return None, form, RedirectResponse("/login", status_code=303)
        if not secrets.compare_digest(str(form.get("csrf", "")), request.session.get("csrf", "")):
            return None, form, PlainTextResponse("invalid request", status_code=400)
        return user, form, None

    async def checkout(request: Request) -> Response:
        user, form, err = await _form_user(request)
        if err is not None:
            return err
        key = str(form.get("product", ""))
        if key not in PRODUCTS or stripe_gw is None:
            return PlainTextResponse("unknown product", status_code=400)
        prod = PRODUCTS[key]
        price = prices().get(settings.lookup_keys[key])
        if price is None:
            return PlainTextResponse("this product is not available", status_code=400)
        account = store.get_account(user["sub"])
        if prod["mode"] == "subscription" and account.stripe_subscription_id and account.effective_plan() != "free":
            # すでにサブスクがある場合は、二重に契約しないよう、カスタマーポータルで変更してもらう
            request.session["error"] = "すでにサブスクを契約しています。プランの変更は「お支払いの管理」から行ってください。"
            return RedirectResponse("/", status_code=303)
        meta = {"user_id": user["sub"], "product": key}
        params: Dict[str, Any] = {
            "mode": prod["mode"], "line_items": [{"price": price["id"], "quantity": 1}],
            "success_url": settings.base_url + "/?checkout=success", "cancel_url": settings.base_url + "/?checkout=cancel",
            "client_reference_id": user["sub"], "metadata": meta, "locale": "ja",
        }
        if account.stripe_customer_id:
            params["customer"] = account.stripe_customer_id
        elif user.get("email"):
            params["customer_email"] = user["email"]
        if prod["mode"] == "payment":
            params["payment_intent_data"] = {"metadata": meta}
            if "customer" not in params:
                params["customer_creation"] = "always"  # 領収書の確認などでカスタマーポータルを使えるように
        else:
            params["subscription_data"] = {"metadata": meta}
        try:
            url = stripe_gw.create_checkout(params)
        except Exception:
            logger.exception("failed to create checkout session")
            request.session["error"] = "購入の手続きを始められませんでした。時間をおいてやり直してください。"
            return RedirectResponse("/", status_code=303)
        return RedirectResponse(url, status_code=303)

    async def portal(request: Request) -> Response:
        user, form, err = await _form_user(request)
        if err is not None:
            return err
        account = store.get_account(user["sub"])
        if not account.stripe_customer_id or stripe_gw is None:
            return RedirectResponse("/", status_code=303)
        try:
            url = stripe_gw.create_portal(account.stripe_customer_id, settings.base_url + "/")
        except Exception:
            logger.exception("failed to create portal session")
            request.session["error"] = "お支払いの管理を開けませんでした。時間をおいてやり直してください。"
            return RedirectResponse("/", status_code=303)
        return RedirectResponse(url, status_code=303)

    async def stripe_webhook(request: Request) -> Response:
        payload = await request.body()
        try:
            event = verify_webhook(payload, request.headers.get("stripe-signature", ""), settings.stripe_webhook_secret)
        except ValueError as e:
            logger.warning("webhook rejected: %s", e)
            return PlainTextResponse("invalid signature", status_code=400)
        try:
            result = webhook.handle(event)
        except Exception:
            # 500 を返すと Stripe が時間をおいて送り直す
            logger.exception("webhook failed: %s %s", event.get("type"), event.get("id"))
            return PlainTextResponse("error", status_code=500)
        logger.info("webhook %s %s: %s", event.get("type"), event.get("id"), result)
        return JSONResponse({"ok": True, "result": result})

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok")

    routes = [Route("/", index), Route("/login", login), Route("/callback", callback), Route("/logout", logout),
              Route("/checkout", checkout, methods=["POST"]), Route("/portal", portal, methods=["POST"]),
              Route("/webhook", stripe_webhook, methods=["POST"]), Route("/healthz", healthz)]
    middleware = [Middleware(SessionMiddleware, secret_key=settings.session_secret, session_cookie="monaka_billing",
                             max_age=8 * 3600, same_site="lax", https_only=settings.secure_cookie)]
    return Starlette(routes=routes, middleware=middleware)


def main() -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Cloud Run などのプロキシの後ろで動かすので、X-Forwarded-Proto などを信頼する
    uvicorn.run(create_app(), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")),
                proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
