# python:3.12-slim (3.12.16, multi-arch index), pinned by digest.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# kubectl is needed by the supervisor (same image, different command).
# Keep it within one minor version of the cluster.  The sha256 values are
# from https://dl.k8s.io/release/<version>/bin/linux/<arch>/kubectl.sha256;
# a mismatch fails the build.
ARG KUBECTL_VERSION=v1.36.8
ARG KUBECTL_SHA256_AMD64=ce77dd448bc306a1dee7b5913fa805b2dd1d6039340b8032b17be1b1c0c79f4d
ARG KUBECTL_SHA256_ARM64=3ad73beb978d0457a1f5368c79dd8bbc0b2205bce24ed74c7a14c305bb7b7beb
RUN set -eu; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) sha="$KUBECTL_SHA256_AMD64" ;; \
      arm64) sha="$KUBECTL_SHA256_ARM64" ;; \
      *) echo "no kubectl sha256 for $arch" >&2; exit 1 ;; \
    esac; \
    apt-get update && apt-get install -y --no-install-recommends curl ca-certificates; \
    curl -fsSL -o /usr/local/bin/kubectl \
      "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${arch}/kubectl"; \
    echo "${sha}  /usr/local/bin/kubectl" | sha256sum -c -; \
    chmod +x /usr/local/bin/kubectl; \
    apt-get purge -y curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY catgw ./catgw
COPY tools ./tools
RUN pip install --no-cache-dir .
USER 65534
EXPOSE 5555 9100
ENTRYPOINT ["python", "-m", "catgw"]
CMD ["--config", "/config/gateway.yaml"]
