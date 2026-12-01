"""Show how to select inference strategies from Python."""

import json
from dataclasses import asdict

from unillm import EngineConfig
from unillm.engine.attention import AttentionBackend
from unillm.engine.kv_cache import KVCacheAllocation
from unillm.engine.prefix import PrefixStrategy
from unillm.engine.scheduler import SchedulerStrategy


def main() -> None:
    config = EngineConfig(
        scheduler=SchedulerStrategy.CONTINUOUS,
        kv_cache=KVCacheAllocation.PAGED,
        prefix=PrefixStrategy.APC,
        attention=AttentionBackend.PAGED,
    )
    print(json.dumps(asdict(config), indent=2))


if __name__ == "__main__":
    main()
