# -*- coding: utf-8 -*-
"""MCP サーバーの利用量 (文数) の計測と、利用者ごとの残り文数の管理

利用者 (OAuth のトークンの ``sub``) ごとに、月ごとの利用文数と、プラン・パック残高・無制限の権限を持つ。
解析の前に :py:meth:`UsageStore.check` で残り文数を確認し、解析に成功したら
:py:meth:`UsageStore.commit` で消費を記録する。

文数の消費の順番:

1. 無制限の利用者 (管理者・開発者・テストユーザーなど) は、記録だけして減らさない
2. その月のプランの文数 (無料プランは月 ``free_quota`` 文、サブスクはプランの文数)。翌月に繰り越さない
3. パック残高 (``credits``)。 ``credits_until`` (最後に購入してから 12 か月など) を過ぎたら使えない

月の区切りは日本時間 (UTC+9) の月初。

保存先は ``MONAKA_MCP_USAGE_BACKEND`` で選ぶ。

* ``none`` (既定): 計測しない
* ``memory``: プロセス内に保存する (開発・テスト用。再起動で消える)
* ``firestore``: Google Cloud Firestore に保存する (``google-cloud-firestore`` が必要)

Firestore のデータ (コレクション名には ``MONAKA_MCP_FIRESTORE_PREFIX`` が前に付く):

* ``users/{利用者ID}``: plan, plan_until, role, unlimited, unlimited_until, credits, credits_until,
  stripe_customer_id, stripe_subscription_id, created_at, last_seen
* ``usage/{利用者ID}_{YYYYMM}``: user_id, month, sentences, plan_sentences, credit_sentences, calls, by_tool, updated_at
* ``admin_log/{自動ID}``: 管理コマンド・課金による変更の記録 (誰が、いつ、何をしたか)
* ``billing_events/{イベントID}``: 処理済みの課金イベント (同じイベントを2回処理しないため)
* ``stripe_customers/{Stripe の顧客ID}``: Stripe の顧客と利用者の対応

管理コマンド (``monaka_mcp_admin``) で、無制限の権限の付与・取り消し、プランやパック残高の設定、
利用状況の確認ができる。
"""

import os
import json
import threading
import datetime as _dt

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

#: プランごとの月の文数 (無料プランは free_quota で上書きできる)
PLAN_QUOTAS: Dict[str, int] = {"free": 100, "light": 10000, "standard": 40000}

#: 役割 (無制限の権限とは別に、利用者の区別として持つ)
ROLES = ("user", "tester", "developer", "admin", "service")

JST = _dt.timezone(_dt.timedelta(hours=9))


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def month_key(now: Optional[_dt.datetime] = None) -> str:
    """日本時間での年月 (例: "202612")"""
    return (now or _now()).astimezone(JST).strftime("%Y%m")


def _doc_id(user_id: str) -> str:
    # Firestore のドキュメント ID に "/" は使えない (Auth0 の sub は "google-oauth2|123" のような形)
    return user_id.replace("/", "_")


def _as_utc(v: Any) -> Optional[_dt.datetime]:
    if v is None or v == "":
        return None
    if isinstance(v, _dt.datetime):
        return v if v.tzinfo else v.replace(tzinfo=_dt.timezone.utc)
    if isinstance(v, str):
        d = _dt.datetime.fromisoformat(v)
        return d if d.tzinfo else d.replace(tzinfo=JST)
    raise TypeError(f"invalid datetime: {v!r}")


class QuotaExceeded(Exception):
    """残り文数が足りない"""


class UsageUnavailable(Exception):
    """利用量の保存先にアクセスできない"""


@dataclass
class Account:
    """利用者のプランと権限"""
    user_id: str
    plan: str = "free"
    plan_until: Optional[_dt.datetime] = None
    role: str = "user"
    unlimited: bool = False
    unlimited_until: Optional[_dt.datetime] = None
    credits: int = 0
    credits_until: Optional[_dt.datetime] = None
    stripe_customer_id: Optional[str] = None
    stripe_subscription_id: Optional[str] = None

    @classmethod
    def from_dict(cls, user_id: str, d: Optional[Dict[str, Any]]) -> "Account":
        d = d or dict()
        return cls(user_id=user_id, plan=d.get("plan") or "free", plan_until=_as_utc(d.get("plan_until")),
                   role=d.get("role") or "user", unlimited=bool(d.get("unlimited", False)),
                   unlimited_until=_as_utc(d.get("unlimited_until")), credits=int(d.get("credits") or 0),
                   credits_until=_as_utc(d.get("credits_until")),
                   stripe_customer_id=d.get("stripe_customer_id") or None,
                   stripe_subscription_id=d.get("stripe_subscription_id") or None)

    def effective_credits(self, now: Optional[_dt.datetime] = None) -> int:
        """使えるパック残高 (期限切れなら 0)"""
        now = now or _now()
        if self.credits_until is not None and self.credits_until <= now:
            return 0
        return max(self.credits, 0)

    def is_unlimited(self, now: Optional[_dt.datetime] = None) -> bool:
        if self.user_id.startswith("apikey:"):  # API キー (内部・サービス用) は常に無制限
            return True
        now = now or _now()
        return self.unlimited and (self.unlimited_until is None or self.unlimited_until > now)

    def effective_plan(self, now: Optional[_dt.datetime] = None) -> str:
        """有効なプラン (期限切れのサブスクは free)"""
        now = now or _now()
        if self.plan != "free" and self.plan_until is not None and self.plan_until <= now:
            return "free"
        return self.plan if self.plan in PLAN_QUOTAS else "free"


@dataclass
class Status:
    """利用状況 (get_usage ツールで利用者に返す内容)"""
    user_id: str
    plan: str
    role: str
    unlimited: bool
    month: str
    used: int
    monthly_quota: int
    monthly_remaining: int
    credits: int
    remaining: Optional[int]  # 使える残り文数の合計 (無制限なら None)
    unlimited_until: Optional[str] = None
    plan_until: Optional[str] = None
    credits_until: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_status(account: Account, used: int, free_quota: int, now: Optional[_dt.datetime] = None) -> Status:
    now = now or _now()
    plan = account.effective_plan(now)
    quota = free_quota if plan == "free" else PLAN_QUOTAS[plan]
    monthly_remaining = max(quota - used, 0)
    unlimited = account.is_unlimited(now)
    credits = account.effective_credits(now)
    return Status(user_id=account.user_id, plan=plan, role=account.role, unlimited=unlimited, month=month_key(now),
                  used=used, monthly_quota=quota, monthly_remaining=monthly_remaining, credits=credits,
                  remaining=None if unlimited else monthly_remaining + credits,
                  unlimited_until=account.unlimited_until.isoformat() if account.unlimited_until else None,
                  plan_until=account.plan_until.isoformat() if account.plan_until else None,
                  credits_until=account.credits_until.isoformat() if account.credits_until and credits else None)


def split_consumption(status: Status, n: int) -> Dict[str, int]:
    """n 文の消費を、プランの文数とパック残高に振り分ける (無制限なら両方 0)"""
    if status.unlimited:
        return {"plan": 0, "credits": 0}
    from_plan = min(n, status.monthly_remaining)
    return {"plan": from_plan, "credits": min(n - from_plan, status.credits)}


def _apply_credits(user: Dict[str, Any], add: int, until: Optional[_dt.datetime], now: _dt.datetime) -> Dict[str, Any]:
    """パック残高に add を足した credits / credits_until を返す (期限切れの残高は 0 から数え直す)"""
    acc = Account.from_dict("", user)
    out: Dict[str, Any] = {"credits": max(acc.effective_credits(now) + add, 0)}
    if until is not None:
        cur = acc.credits_until if acc.credits_until is not None and acc.credits_until > now else None
        out["credits_until"] = max(until, cur) if cur is not None else until
    return out


class UsageStore:
    """利用量の保存先の基底クラス

    Args:
        free_quota: 無料プランの月の文数
        purchase_url: 残り文数が足りないときに案内する購入ページの URL
    """

    def __init__(self, free_quota: int = PLAN_QUOTAS["free"], purchase_url: Optional[str] = None) -> None:
        self.free_quota = free_quota
        self.purchase_url = purchase_url

    # ---- 保存先ごとに実装する ----
    def _get(self, user_id: str, month: str) -> tuple:
        """(Account, その月の利用文数) を返す"""
        raise NotImplementedError

    def _commit(self, user_id: str, month: str, tool: str, n: int, now: _dt.datetime) -> Status:
        raise NotImplementedError

    def get_account(self, user_id: str) -> Account:
        return self._get(user_id, month_key())[0]

    def update_account(self, user_id: str, actor: str, action: str, **fields: Any) -> Account:
        """利用者の設定を変える (管理コマンド用)。fields は Account の項目"""
        raise NotImplementedError

    def list_accounts(self, role: Optional[str] = None, unlimited_only: bool = False) -> List[Account]:
        raise NotImplementedError

    def billing_update(self, user_id: str, event_id: Optional[str], actor: str, action: str,
                       set_fields: Optional[Dict[str, Any]] = None, add_credits: int = 0,
                       credits_until: Optional[_dt.datetime] = None) -> bool:
        """課金による変更を、1 回だけ (event_id ごとに) まとめて行う

        set_fields (Account の項目) を設定し、パック残高に add_credits を足す。credits_until を指定すると、
        パックの期限を今の期限と比べて遅いほうにする (期限切れの残高に足す場合は、残高を 0 から数え直す)。

        Args:
            event_id: 課金イベントの ID (Stripe のイベント ID)。処理済みなら何もしない。None なら常に行う
            actor / action: 変更の記録 (admin_log) に残す内容

        Returns:
            bool: 変更した場合 True、処理済みのイベントだった場合 False
        """
        raise NotImplementedError

    def link_customer(self, user_id: str, customer_id: str) -> None:
        """Stripe の顧客を利用者に結び付ける"""
        raise NotImplementedError

    def find_user_by_customer(self, customer_id: str) -> Optional[str]:
        """Stripe の顧客に結び付いた利用者 ID (なければ None)"""
        raise NotImplementedError

    # ---- 共通の処理 ----
    def status(self, user_id: str, now: Optional[_dt.datetime] = None) -> Status:
        now = now or _now()
        account, used = self._get(user_id, month_key(now))
        return compute_status(account, used, self.free_quota, now)

    def check(self, user_id: str, n: int) -> Status:
        """n 文を解析できるか確認する (消費はしない)。足りなければ QuotaExceeded"""
        st = self.status(user_id)
        if st.remaining is not None and n > st.remaining:
            msg = (f"not enough sentence quota: this request has {n} sentences, but {st.remaining} remain "
                   f"(plan '{st.plan}': {st.used}/{st.monthly_quota} used in {st.month}, {st.credits} pack credits).")
            if self.purchase_url:
                msg += f" you can buy more at {self.purchase_url}"
            raise QuotaExceeded(msg)
        return st

    def commit(self, user_id: str, tool: str, n: int) -> Status:
        """解析に成功した n 文の消費を記録する"""
        now = _now()
        return self._commit(user_id, month_key(now), tool, n, now)


class MemoryUsageStore(UsageStore):
    """プロセス内に保存する (開発・テスト用)"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._lock = threading.Lock()
        self.users: Dict[str, Dict[str, Any]] = dict()
        self.usage: Dict[str, Dict[str, Any]] = dict()
        self.log: List[Dict[str, Any]] = list()
        self.events: Dict[str, Dict[str, Any]] = dict()
        self.customers: Dict[str, str] = dict()

    def _get(self, user_id, month):
        with self._lock:
            u = self.usage.get(f"{_doc_id(user_id)}_{month}", {})
            return Account.from_dict(user_id, self.users.get(_doc_id(user_id))), int(u.get("sentences", 0))

    def _commit(self, user_id, month, tool, n, now):
        with self._lock:
            key = _doc_id(user_id)
            user = self.users.setdefault(key, {"plan": "free", "role": "user", "unlimited": False, "credits": 0,
                                               "created_at": now})
            user["last_seen"] = now
            u = self.usage.setdefault(f"{key}_{month}", {"user_id": user_id, "month": month, "sentences": 0,
                                                         "plan_sentences": 0, "credit_sentences": 0,
                                                         "calls": 0, "by_tool": {}})
            st = compute_status(Account.from_dict(user_id, user), int(u["sentences"]), self.free_quota, now)
            c = split_consumption(st, n)
            u["sentences"] += n
            u["plan_sentences"] += c["plan"]
            u["credit_sentences"] += c["credits"]
            u["calls"] += 1
            u["by_tool"][tool] = u["by_tool"].get(tool, 0) + n
            u["updated_at"] = now
            if c["credits"]:
                user["credits"] = max(int(user.get("credits", 0)) - c["credits"], 0)
            return compute_status(Account.from_dict(user_id, user), int(u["sentences"]), self.free_quota, now)

    def update_account(self, user_id, actor, action, **fields):
        with self._lock:
            user = self.users.setdefault(_doc_id(user_id), {"plan": "free", "role": "user", "unlimited": False,
                                                            "credits": 0, "created_at": _now()})
            user.update(fields)
            self.log.append({"actor": actor, "action": action, "user_id": user_id, "fields": dict(fields),
                             "at": _now()})
            return Account.from_dict(user_id, user)

    def list_accounts(self, role=None, unlimited_only=False):
        with self._lock:
            out = [Account.from_dict(k, v) for k, v in self.users.items()]
        return [a for a in out if (role is None or a.role == role) and (not unlimited_only or a.unlimited)]

    def billing_update(self, user_id, event_id, actor, action, set_fields=None, add_credits=0, credits_until=None):
        with self._lock:
            if event_id is not None:
                if event_id in self.events:
                    return False
                self.events[event_id] = {"user_id": user_id, "action": action, "at": _now()}
            now = _now()
            user = self.users.setdefault(_doc_id(user_id), {"plan": "free", "role": "user", "unlimited": False,
                                                            "credits": 0, "created_at": now})
            fields = dict(set_fields or {})
            if add_credits or credits_until is not None:
                fields.update(_apply_credits(user, add_credits, credits_until, now))
            user.update(fields)
            self.log.append({"actor": actor, "action": action, "user_id": user_id, "fields": fields,
                             "event_id": event_id, "at": now})
            return True

    def link_customer(self, user_id, customer_id):
        with self._lock:
            self.customers[customer_id] = user_id
            self.users.setdefault(_doc_id(user_id), {"plan": "free", "role": "user", "unlimited": False,
                                                     "credits": 0, "created_at": _now()})["stripe_customer_id"] = customer_id

    def find_user_by_customer(self, customer_id):
        with self._lock:
            return self.customers.get(customer_id)


class FirestoreUsageStore(UsageStore):
    """Google Cloud Firestore に保存する

    Args:
        project: GCP プロジェクト (省略時は実行環境の既定)
        database: Firestore のデータベース名 (既定: "(default)")
        prefix: コレクション名の前に付ける文字列 (既定: ``mcp_``)
        credentials: 認証情報 (省略時はアプリケーションのデフォルト認証情報)
    """

    def __init__(self, project: Optional[str] = None, database: Optional[str] = None, prefix: str = "mcp_",
                 credentials: Any = None, **kwargs) -> None:
        super().__init__(**kwargs)
        from google.cloud import firestore
        self._fs = firestore
        self.client = firestore.Client(project=project, database=database or "(default)", credentials=credentials)
        self.prefix = prefix

    def _col(self, name: str):
        return self.client.collection(self.prefix + name)

    def _refs(self, user_id: str, month: str):
        key = _doc_id(user_id)
        return self._col("users").document(key), self._col("usage").document(f"{key}_{month}")

    def _get(self, user_id, month):
        user_ref, usage_ref = self._refs(user_id, month)
        try:
            user, usage = self.client.get_all([user_ref, usage_ref])
        except Exception as e:
            raise UsageUnavailable(f"usage service is unavailable: {e}") from e
        docs = {user.reference.path: user, usage.reference.path: usage}
        u, s = docs[user_ref.path], docs[usage_ref.path]
        return (Account.from_dict(user_id, u.to_dict() if u.exists else None),
                int((s.to_dict() or {}).get("sentences", 0)) if s.exists else 0)

    def _commit(self, user_id, month, tool, n, now):
        fs = self._fs
        user_ref, usage_ref = self._refs(user_id, month)
        store = self

        @fs.transactional
        def txn(transaction):
            user = user_ref.get(transaction=transaction)
            usage = usage_ref.get(transaction=transaction)
            udata = user.to_dict() if user.exists else None
            used = int((usage.to_dict() or {}).get("sentences", 0)) if usage.exists else 0
            st = compute_status(Account.from_dict(user_id, udata), used, store.free_quota, now)
            c = split_consumption(st, n)
            if udata is None:
                transaction.set(user_ref, {"plan": "free", "role": "user", "unlimited": False, "credits": 0,
                                           "created_at": now, "last_seen": now})
            else:
                upd = {"last_seen": now}
                if c["credits"]:
                    upd["credits"] = max(int(udata.get("credits") or 0) - c["credits"], 0)
                transaction.update(user_ref, upd)
            transaction.set(usage_ref, {
                "user_id": user_id, "month": month, "updated_at": now,
                "sentences": fs.Increment(n), "plan_sentences": fs.Increment(c["plan"]),
                "credit_sentences": fs.Increment(c["credits"]), "calls": fs.Increment(1),
                "by_tool": {tool: fs.Increment(n)},
            }, merge=True)
            acc = Account.from_dict(user_id, udata)
            acc.credits = max(acc.credits - c["credits"], 0)
            return compute_status(acc, used + n, store.free_quota, now)

        try:
            return txn(self.client.transaction())
        except Exception as e:
            raise UsageUnavailable(f"failed to record usage: {e}") from e

    def update_account(self, user_id, actor, action, **fields):
        fs = self._fs
        user_ref = self._col("users").document(_doc_id(user_id))
        now = _now()
        snap = user_ref.get()
        base = {} if snap.exists else {"plan": "free", "role": "user", "unlimited": False, "credits": 0,
                                       "created_at": now}
        user_ref.set(dict(base, **fields), merge=True)
        self._col("admin_log").add({"actor": actor, "action": action, "user_id": user_id,
                                    "fields": {k: (v.isoformat() if isinstance(v, _dt.datetime) else v)
                                               for k, v in fields.items()},
                                    "at": fs.SERVER_TIMESTAMP})
        return Account.from_dict(user_id, user_ref.get().to_dict())

    def billing_update(self, user_id, event_id, actor, action, set_fields=None, add_credits=0, credits_until=None):
        fs = self._fs
        user_ref = self._col("users").document(_doc_id(user_id))
        event_ref = self._col("billing_events").document(event_id) if event_id is not None else None
        log_ref = self._col("admin_log").document()

        @fs.transactional
        def txn(transaction):
            if event_ref is not None and event_ref.get(transaction=transaction).exists:
                return False
            now = _now()
            snap = user_ref.get(transaction=transaction)
            user = snap.to_dict() if snap.exists else {"plan": "free", "role": "user", "unlimited": False,
                                                        "credits": 0, "created_at": now}
            fields = dict(set_fields or {})
            if add_credits or credits_until is not None:
                fields.update(_apply_credits(user, add_credits, credits_until, now))
            transaction.set(user_ref, dict(user if not snap.exists else {}, **fields), merge=True)
            if event_ref is not None:
                transaction.set(event_ref, {"user_id": user_id, "action": action, "at": fs.SERVER_TIMESTAMP})
            transaction.set(log_ref, {"actor": actor, "action": action, "user_id": user_id, "event_id": event_id,
                                      "fields": {k: (v.isoformat() if isinstance(v, _dt.datetime) else v)
                                                 for k, v in fields.items()},
                                      "at": fs.SERVER_TIMESTAMP})
            return True

        return txn(self.client.transaction())

    def link_customer(self, user_id, customer_id):
        self._col("stripe_customers").document(customer_id).set({"user_id": user_id,
                                                                  "at": self._fs.SERVER_TIMESTAMP})
        self._col("users").document(_doc_id(user_id)).set({"stripe_customer_id": customer_id}, merge=True)

    def find_user_by_customer(self, customer_id):
        snap = self._col("stripe_customers").document(customer_id).get()
        return (snap.to_dict() or {}).get("user_id") if snap.exists else None

    def list_accounts(self, role=None, unlimited_only=False):
        q = self._col("users")
        if role is not None:
            q = q.where(filter=self._fs.FieldFilter("role", "==", role))
        if unlimited_only:
            q = q.where(filter=self._fs.FieldFilter("unlimited", "==", True))
        return [Account.from_dict(d.id, d.to_dict()) for d in q.stream()]


def create_store(backend: Optional[str] = None, **kwargs) -> Optional[UsageStore]:
    """環境変数 (MONAKA_MCP_USAGE_BACKEND など) から保存先を作る。計測しない場合は None"""
    backend = (backend or os.environ.get("MONAKA_MCP_USAGE_BACKEND") or "none").lower()
    common = dict(free_quota=int(os.environ.get("MONAKA_MCP_FREE_QUOTA") or PLAN_QUOTAS["free"]),
                  purchase_url=os.environ.get("MONAKA_MCP_PURCHASE_URL") or None)
    common.update(kwargs)
    if backend == "none":
        return None
    if backend == "memory":
        return MemoryUsageStore(**common)
    if backend == "firestore":
        return FirestoreUsageStore(project=os.environ.get("MONAKA_MCP_FIRESTORE_PROJECT") or None,
                                   database=os.environ.get("MONAKA_MCP_FIRESTORE_DATABASE") or None,
                                   prefix=os.environ.get("MONAKA_MCP_FIRESTORE_PREFIX", "mcp_"), **common)
    raise ValueError(f"unknown MONAKA_MCP_USAGE_BACKEND: {backend!r} (none, memory or firestore)")


# ---------------------------------------------------------------------------
# 管理コマンド (monaka_mcp_admin)
# ---------------------------------------------------------------------------

def _parse_until(s: Optional[str], days: Optional[int]) -> Optional[_dt.datetime]:
    if days is not None:
        return _now() + _dt.timedelta(days=days)
    if not s or s.lower() == "none":
        return None
    d = _dt.datetime.fromisoformat(s)
    if len(s) <= 10:  # 日付だけなら、その日の終わり (日本時間) まで
        d = d.replace(hour=23, minute=59, second=59)
    return d if d.tzinfo else d.replace(tzinfo=JST)


def _gcloud_credentials():
    """gcloud にログインしている利用者の認証情報 (アプリケーションのデフォルト認証情報がない場合に使う)"""
    import subprocess
    from google.oauth2.credentials import Credentials
    token = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True,
                           timeout=30, check=True).stdout.strip()
    return Credentials(token)


def _admin_store() -> Optional[UsageStore]:
    """管理コマンド用の保存先 (Firestore でデフォルト認証情報がなければ gcloud の認証情報を使う)"""
    try:
        return create_store()
    except Exception as e:
        backend = (os.environ.get("MONAKA_MCP_USAGE_BACKEND") or "").lower()
        if backend != "firestore" or "credentials" not in str(e).lower():
            raise
        kwargs = {"credentials": _gcloud_credentials()}
        if not os.environ.get("MONAKA_MCP_FIRESTORE_PROJECT"):
            import subprocess
            project = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True,
                                     timeout=10).stdout.strip()
            if project:
                os.environ["MONAKA_MCP_FIRESTORE_PROJECT"] = project
        return create_store(**kwargs)


def _actor() -> str:
    try:
        import subprocess
        out = subprocess.run(["gcloud", "config", "get-value", "account"], capture_output=True, text=True, timeout=10)
        if out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    import getpass
    return getpass.getuser()


def _print(obj: Any) -> None:
    def conv(o):
        if isinstance(o, _dt.datetime):
            return o.isoformat()
        if hasattr(o, "__dataclass_fields__"):
            return asdict(o)
        raise TypeError(type(o))
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=conv))


def admin_main(argv: Optional[List[str]] = None, store: Optional[UsageStore] = None) -> None:
    """管理コマンド: 無制限の権限の付与・取り消し、プランやパック残高の設定、利用状況の確認

    利用者 ID は OAuth のトークンの ``sub`` (Auth0 のユーザー ID)。利用者は MCP の ``get_usage`` ツールで
    自分の ID を確認できる。保存先は環境変数 (MONAKA_MCP_USAGE_BACKEND=firestore など) で指定する。
    """
    import argparse
    p = argparse.ArgumentParser(prog="monaka_mcp_admin", description="Monaka MCP の利用者管理")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grant", help="無制限の権限を付ける (管理者・開発者・テストユーザー)")
    g.add_argument("user_id")
    g.add_argument("--role", choices=[r for r in ROLES if r != "user"], required=True)
    g.add_argument("--until", default=None, help="期限 (例: 2027-03-31。省略時は tester は 90 日、他は無期限)")
    g.add_argument("--days", type=int, default=None, help="今日から何日間有効か")
    r = sub.add_parser("revoke", help="無制限の権限を取り消す (role を user に戻す)")
    r.add_argument("user_id")
    s = sub.add_parser("show", help="利用者の設定と今月の利用状況を表示する")
    s.add_argument("user_id")
    pl = sub.add_parser("set-plan", help="プランを設定する (Stripe 連携までの手動設定・テスト用)")
    pl.add_argument("user_id")
    pl.add_argument("plan", choices=list(PLAN_QUOTAS))
    pl.add_argument("--until", default=None, help="期限 (例: 2027-01-31)")
    c = sub.add_parser("add-credits", help="パック残高を増やす (負の数で減らす)")
    c.add_argument("user_id")
    c.add_argument("sentences", type=int)
    c.add_argument("--until", default=None, help="パックの期限 (例: 2027-12-31。今の期限より遅い場合だけ延ばす)")
    c.add_argument("--days", type=int, default=None, help="今日から何日間有効か (パックは通常 365)")
    ls = sub.add_parser("list", help="利用者の一覧")
    ls.add_argument("--role", choices=list(ROLES), default=None)
    ls.add_argument("--unlimited", action="store_true", help="無制限の権限を持つ利用者だけ")
    args = p.parse_args(argv)

    store = store or _admin_store()
    if store is None:
        p.error("set MONAKA_MCP_USAGE_BACKEND (e.g. firestore)")
    actor = _actor()

    if args.cmd == "grant":
        days = args.days if args.days is not None else (90 if args.role == "tester" and not args.until else None)
        until = _parse_until(args.until, days)
        acc = store.update_account(args.user_id, actor, "grant", role=args.role, unlimited=True,
                                   unlimited_until=until)
        _print(acc)
    elif args.cmd == "revoke":
        _print(store.update_account(args.user_id, actor, "revoke", role="user", unlimited=False,
                                    unlimited_until=None))
    elif args.cmd == "show":
        _print({"account": store.get_account(args.user_id), "status": store.status(args.user_id).to_dict()})
    elif args.cmd == "set-plan":
        _print(store.update_account(args.user_id, actor, "set-plan", plan=args.plan,
                                    plan_until=_parse_until(args.until, None)))
    elif args.cmd == "add-credits":
        until = _parse_until(args.until, args.days) if (args.until or args.days is not None) else None
        store.billing_update(args.user_id, None, actor, "add-credits", add_credits=args.sentences,
                             credits_until=until)
        _print(store.get_account(args.user_id))
    elif args.cmd == "list":
        _print(store.list_accounts(role=args.role, unlimited_only=args.unlimited))


if __name__ == "__main__":
    admin_main()
