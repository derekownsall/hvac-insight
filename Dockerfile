FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY hvac ./hvac
RUN pip install --no-cache-dir .
VOLUME /data
ENV HVAC_DATA=/data
ENV HVAC_WEB_HOST=0.0.0.0
EXPOSE 8765
CMD ["python", "-m", "hvac", "run"]
