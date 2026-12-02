"""Parallel prefetch of EPA AirData national daily files -> CA-filtered caches.

EPA's server is slow per connection, so we download many (param, year) files
concurrently. Each file is filtered to California and cached by
``data_sf.download_ca`` so the main build is instant afterwards.

Run:  python -m src.prefetch_epa
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, data_sf


def main(workers: int = 10):
    jobs = []
    for codes in config.EPA_PARAM_CODES.values():
        for code in codes:
            for year in config.SF_YEARS:
                jobs.append((code, year))
    print(f"Prefetching {len(jobs)} EPA (param,year) files with {workers} workers ...")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(data_sf.download_ca, code, year): (code, year) for code, year in jobs}
        for fut in as_completed(futs):
            code, year = futs[fut]
            done += 1
            try:
                df = fut.result()
                print(f"[{done}/{len(jobs)}] {code} {year}: {len(df)} CA rows ({time.time()-t0:.0f}s)")
            except Exception as e:
                print(f"[{done}/{len(jobs)}] {code} {year}: FAILED {e!r}")
    print(f"Prefetch done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
