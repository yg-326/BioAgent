# Build only the proxy; no application, execution image or model is rebuilt.
ARG UBUNTU_BASE=ubuntu:26.04
FROM ${UBUNTU_BASE}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends squid ca-certificates \
    && squid -v 2>&1 | grep -E 'Version [67]\.' \
    && test -x /usr/lib/squid/basic_ncsa_auth \
    && rm -f /etc/ssl/private/ssl-cert-snakeoil.key /etc/ssl/certs/ssl-cert-snakeoil.pem \
    && rm -rf /var/lib/apt/lists/*
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["squid"]
CMD ["-N", "-f", "/etc/bioagent-egress/squid.conf"]
