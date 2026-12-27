#!/usr/bin/env python3
"""把 MRT/RIB 归档（v6-only）转换成 pyasn 的 IP-ASN32-DAT 文本数据库。

用法:
    python3 build_pyasn_database.py <rib.bz2> <out.dat>

只保留 IPv6 前缀（':' 在 prefix 中），避免写入 IPv4 表导致 dat 膨胀。
"""
import sys
from pyasn import mrtx


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1

    src, out = sys.argv[1], sys.argv[2]
    print("解析 MRT/RIB: %s" % src, flush=True)
    prefixes = mrtx.parse_mrt_file(src, print_progress=True, skip_record_on_error=True)

    v6 = {p: a for p, a in prefixes.items() if ':' in p}
    v4 = len(prefixes) - len(v6)
    print("解析完成: v4=%d  v6=%d" % (v4, len(v6)), flush=True)

    mrtx.dump_prefixes_to_file(v6, out, src)
    print("已写入: %s" % out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
