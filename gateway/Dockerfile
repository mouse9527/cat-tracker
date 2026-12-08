FROM python:3.12-slim
# kubectl is needed by the supervisor (same image, different command).
ARG KUBECTL_VERSION=v1.31.4
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
 && curl -fsSL -o /usr/local/bin/kubectl \
      "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/$(dpkg --print-architecture)/kubectl" \
 && chmod +x /usr/local/bin/kubectl \
 && apt-get purge -y curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY catgw ./catgw
COPY tools ./tools
RUN pip install --no-cache-dir .
USER 65534
EXPOSE 5555 9100
ENTRYPOINT ["python", "-m", "catgw"]
CMD ["--config", "/config/gateway.yaml"]
