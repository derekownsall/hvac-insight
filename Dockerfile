FROM python:3.13-slim-bookworm
RUN groupadd -g 1000 hvac && useradd -u 1000 -g 1000 -m hvac
WORKDIR /app
COPY pyproject.toml ./
RUN mkdir -p hvac && touch hvac/__init__.py \
  && pip install --no-cache-dir . \
  && rm -rf hvac
COPY hvac ./hvac
RUN pip install --no-cache-dir --no-deps -e . && mkdir -p /data && chown -R hvac:hvac /app /data
USER 1000:1000
VOLUME /data
ENV HVAC_DATA=/data
ENV HVAC_WEB_HOST=0.0.0.0
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=3)" || exit 1
CMD ["python", "-m", "hvac", "run"]
