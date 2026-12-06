FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY fraudlens ./fraudlens
RUN pip install --no-cache-dir ".[kafka]" && fraudlens train --registry /models
EXPOSE 8000
CMD ["fraudlens", "serve", "--registry", "/models", "--host", "0.0.0.0", "--port", "8000", "--rate", "200"]
