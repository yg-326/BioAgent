#!/bin/sh
set -eu
umask 077
# Generated credentials are hex: safe in both Redis configuration and URLs.
case "${REDIS_PASSWORD:-}" in
    ''|*[!0-9a-f]*) echo 'Configure a generated hex Redis password' >&2; exit 1 ;;
esac
[ "${#REDIS_PASSWORD}" -ge 32 ] || exit 1
configuration=$(mktemp /tmp/bioagent-redis.XXXXXX)
trap 'rm -f "$configuration"' EXIT
case "${BIOAGENT_REDIS_MAXMEMORY_BYTES:-134217728}" in
    ''|*[!0-9]*) exit 1 ;;
esac
printf 'bind 0.0.0.0\nprotected-mode yes\nport 6379\ndir /data\nappendonly yes\nappendfsync everysec\nmaxmemory %s\nmaxmemory-policy noeviction\nuser default on >%s ~* &* +@all -config -shutdown -acl -module -replicaof -slaveof -debug -migrate -flushall -flushdb\n' \
    "${BIOAGENT_REDIS_MAXMEMORY_BYTES:-134217728}" "$REDIS_PASSWORD" > "$configuration"
chown redis:redis "$configuration"
exec /usr/local/bin/docker-entrypoint.sh redis-server "$configuration"
