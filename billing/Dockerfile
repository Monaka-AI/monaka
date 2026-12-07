# Monaka の課金サービス (購入ページと Stripe の Webhook)
#
# 利用量の保存先の処理 (mcp_usage.py) は monaka パッケージのものを使う。
# monaka 全体 (torch など) は入れず、ビルドの前に ../monaka/mcp_usage.py をこのフォルダにコピーしておく。

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY app.py mcp_usage.py ./

RUN useradd --create-home --uid 1000 billing
USER billing

EXPOSE 8080
CMD ["python", "app.py"]
