"""Download loop ownership in scripts, notebooks, and worker threads."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import signal
import threading

import pytest

from helio_foxes._download import ManagedDownloader


@pytest.mark.parametrize("context", ["script", "notebook", "worker"])
@pytest.mark.parametrize("fail", [False, True])
def test_download_closes_owned_loop_and_preserves_signals(monkeypatch, tmp_path, context, fail):
    # Exercise parfive's real queue with only the HTTP transfer replaced.
    destination = tmp_path / "existing.nc"
    destination.write_bytes(b"existing GOES file")
    downloader = ManagedDownloader(progress=False)

    async def get_http(session, *, url, **kwargs):
        return url, str(destination)

    monkeypatch.setattr(downloader, "_get_http", get_http)
    downloader.enqueue_file("https://example.invalid/existing.nc", filename=destination)
    loops = []
    threads = []
    signals = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    original = downloader.run_download

    async def record_download():
        loops.append(asyncio.get_running_loop())
        threads.append(threading.current_thread())
        if fail:
            raise OSError("download failed")
        return await original()

    monkeypatch.setattr(downloader, "run_download", record_download)

    def download():
        if fail:
            with pytest.raises(OSError, match="download failed"):
                downloader.download()
            return None
        return downloader.download()

    async def notebook():
        loop = asyncio.get_running_loop()
        result = download()
        assert asyncio.get_running_loop() is loop
        assert not loop.is_closed()
        return result

    if context == "notebook":
        result = asyncio.run(notebook())
    elif context == "worker":
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(download).result()
    else:
        result = download()

    if not fail:
        assert list(result) == [str(destination)]
        assert result.errors == []
        assert destination.read_bytes() == b"existing GOES file"
    assert len(loops) == 1 and loops[0].is_closed()
    assert (threads[0] is threading.main_thread()) == (context == "script")
    assert {sig: signal.getsignal(sig) for sig in signals} == signals
