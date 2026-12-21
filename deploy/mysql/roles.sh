#!/bin/sh
set -eu
# Explicit provisioning; never changes business tables or existing maintenance account.
for value in "$MYSQL_API_PASSWORD" "$MYSQL_WORKER_PASSWORD"; do
    case "$value" in ''|*[!0-9a-f]*) exit 1 ;; esac
    [ "${#value}" -ge 32 ] || exit 1
done
MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mysql --user=root <<SQL
CREATE USER IF NOT EXISTS 'bioagent_api'@'%' IDENTIFIED BY '$MYSQL_API_PASSWORD';
CREATE USER IF NOT EXISTS 'bioagent_worker'@'%' IDENTIFIED BY '$MYSQL_WORKER_PASSWORD';
ALTER USER 'bioagent_api'@'%' IDENTIFIED BY '$MYSQL_API_PASSWORD';
ALTER USER 'bioagent_worker'@'%' IDENTIFIED BY '$MYSQL_WORKER_PASSWORD';
REVOKE ALL PRIVILEGES, GRANT OPTION FROM 'bioagent_api'@'%';
REVOKE ALL PRIVILEGES, GRANT OPTION FROM 'bioagent_worker'@'%';
GRANT SELECT, INSERT, UPDATE, DELETE ON bioagent.* TO 'bioagent_api'@'%';
GRANT SELECT, INSERT, UPDATE, DELETE ON bioagent.* TO 'bioagent_worker'@'%';
SQL
