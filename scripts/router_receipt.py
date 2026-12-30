"""One foreground status query, executed by the trusted operator outside Web."""
import argparse
import asyncio
import os
from pathlib import Path

from server import router_receipt
from server.internet_router import InternetRouter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    router = InternetRouter(os.environ.get('XIAOSHU_ROUTER_SSH', ''))
    try:
        router_receipt.write(args.path, {})
        status = asyncio.run(router.status())
        if status.get('reachable') is not True:
            return 1
        router_receipt.write(args.path, status)
        return 0
    except (OSError, ValueError, RuntimeError):
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
