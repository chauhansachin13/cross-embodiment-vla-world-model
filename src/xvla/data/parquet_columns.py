"""Read selected columns from LeRobot Parquet files (local or Hub via HTTP range requests)."""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of one remote file that downloads only the byte ranges asked for.

    The Hub's /resolve/ address is asked once per file for the storage (CDN) address it redirects
    to; every range request then goes to that address. This keeps the number of requests to the
    Hub itself at one per file, well inside its rate limits for clients without a token.
    """

    def __init__(self, resolve_url: str, size: int, session: Any, attempts: int = 6) -> None:
        super().__init__()
        self.resolve_url, self._size, self.session, self.attempts = resolve_url, size, session, attempts
        self.url: str | None = None
        self.pos = 0
        self.range_requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def size(self) -> int:
        return self._size

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self._size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int | None = -1) -> bytes:
        end = self._size if n is None or n < 0 else min(self._size, self.pos + n)
        if end <= self.pos:
            return b""
        data = self._get(self.pos, end - 1)
        self.pos = end
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def _storage_url(self) -> str:
        response = self.session.get(
            self.resolve_url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60
        )
        response.close()
        if response.status_code not in (200, 206):
            raise OSError(f"HTTP {response.status_code} while resolving {self.resolve_url}")
        return response.url

    def _get(self, start: int, end: int) -> bytes:
        error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                if self.url is None:
                    self.url = self._storage_url()
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120
                )
                if response.status_code == 206 and len(response.content) == end - start + 1:
                    self.range_requests += 1
                    return response.content
                if response.status_code in (401, 403, 404, 410):
                    self.url = None  # the signed storage address expired: ask the Hub again
                raise OSError(f"HTTP {response.status_code} for bytes {start}-{end} of {self.resolve_url}")
            except Exception as err:  # noqa: BLE001 - network errors and rate limits are retried
                error = err
                time.sleep(min(60, 5 * 2**attempt))
        raise OSError(f"giving up on {self.resolve_url} after {self.attempts} attempts") from error


def _table_to_arrays(
    table: Any,
    columns: list[str],
    *,
    num_files: int,
    total_bytes: int,
    range_requests: int,
) -> dict[str, np.ndarray]:
    import pyarrow as pa

    out: dict[str, np.ndarray] = {
        "_files": np.asarray(num_files),
        "_bytes_in_files": np.asarray(total_bytes),
        "_range_requests": np.asarray(range_requests),
    }
    for name in columns:
        array = table.column(name).combine_chunks()
        if (
            pa.types.is_list(array.type)
            or pa.types.is_large_list(array.type)
            or pa.types.is_fixed_size_list(array.type)
        ):
            out[name] = array.flatten().to_numpy(zero_copy_only=False).reshape(len(array), -1)
        else:
            out[name] = array.to_numpy(zero_copy_only=False)
    return out


def read_columns(
    repo_id: str, revision: str | None, columns: list[str], workers: int = 8
) -> dict[str, np.ndarray]:
    """Read some columns of every data file, downloading only the byte ranges of those columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests
    from huggingface_hub import HfApi, hf_hub_url

    entries = HfApi().list_repo_tree(
        repo_id, path_in_repo="data", recursive=True, repo_type="dataset", revision=revision
    )
    files = sorted((e.path, e.size) for e in entries if e.path.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No data files found for {repo_id}@{revision}")
    local = threading.local()
    counts: list[int] = []

    def read(item: tuple[str, int]) -> pa.Table:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        path, size = item
        url = hf_hub_url(repo_id, path, repo_type="dataset", revision=revision)
        with RangeFile(url, size, local.session) as handle:
            table = pq.ParquetFile(handle, pre_buffer=True).read(columns=columns)
            counts.append(handle.range_requests)
        return table

    with ThreadPoolExecutor(workers) as pool:
        table = pa.concat_tables(list(pool.map(read, files)))
    return _table_to_arrays(
        table,
        columns,
        num_files=len(files),
        total_bytes=sum(size for _, size in files),
        range_requests=sum(counts),
    )


def read_local_columns(root: str | Path, columns: list[str]) -> dict[str, np.ndarray]:
    """Read some columns from every Parquet file under `<root>/data`."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = Path(root) / "data"
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise RuntimeError(f"No data files found under {data_dir}")
    table = pa.concat_tables([pq.ParquetFile(path).read(columns=columns) for path in files])
    return _table_to_arrays(
        table,
        columns,
        num_files=len(files),
        total_bytes=sum(path.stat().st_size for path in files),
        range_requests=0,
    )
