#!/bin/bash
# Compatibility wrapper for the local zmap build's ipv6_dns module.
# Gungnir's zmapv6_runtime passes "--probe-args name:example.com", while the
# installed /usr/local/sbin/zmap expects "--probe-args A,example.com".
args=()
prev=""
for a in "$@"; do
  if [ "$prev" = "--probe-args" ] && [[ "$a" == name:* ]]; then
    a="A,${a#name:}"
  fi
  args+=("$a")
  prev="$a"
done
exec /usr/local/sbin/zmap "${args[@]}"
