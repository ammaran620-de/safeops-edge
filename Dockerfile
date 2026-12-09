FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8765

WORKDIR /app
COPY . /app

RUN addgroup --system safeops && adduser --system --ingroup safeops safeops \
    && mkdir -p /app/data \
    && chown -R safeops:safeops /app

USER safeops
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/api/health', timeout=2)" || exit 1

CMD ["python", "server.py"]
