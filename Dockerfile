FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY wayfinder ./wayfinder
COPY web ./web
COPY supabase ./supabase
RUN useradd -u 10001 -m app && chown -R app /app
USER app
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import os,urllib.request as u; u.urlopen('http://localhost:%s/healthz' % os.environ.get('PORT','8000'))" || exit 1
# One worker per container: the per-trip run lock and rate limiter are process-local. Scale by adding containers.
CMD ["python", "-m", "wayfinder.cli", "serve"]
