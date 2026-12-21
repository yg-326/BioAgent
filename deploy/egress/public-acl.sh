#!/bin/sh
# Each file is written by the host launcher, never mounted into a fetch attempt.
while IFS=' ' read -r source host unused; do
    case "$source" in ''|*[!0-9.]* ) echo ERR; continue;; esac
    case "$host" in ''|*[!A-Za-z0-9.-]* ) echo ERR; continue;; esac
    file="/run/bioagent-public-egress/$source"
    if [ -r "$file" ] && IFS=' ' read -r expected expiration extra < "$file"; then
        case "$expiration" in ''|*[!0-9]* ) echo ERR; continue;; esac
        if [ -z "$extra" ] && [ "$(date +%s)" -lt "$expiration" ]; then
            case ",$expected," in
                *,"$host",*) echo OK; continue;;
            esac
        fi
    fi
    echo ERR
done
