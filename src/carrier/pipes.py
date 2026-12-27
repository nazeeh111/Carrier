"""Two independent local processes using only anonymous unidirectional pipes."""

import multiprocessing as mp

import torch


class PipeRank:
    device = torch.device("cpu")

    def __init__(self, rank, reader, writer):
        self.rank = rank
        self.reader = reader
        self.writer = writer

    def exchange(self, buf, n):
        def send():
            self.writer.send_bytes(buf.numpy().tobytes())

        def recv():
            data = self.reader.recv_bytes(maxlength=max(1, n))
            if len(data) != n:
                raise RuntimeError(f"expected {n} bytes, received {len(data)}")
            return (
                torch.frombuffer(bytearray(data), dtype=torch.uint8)
                if n
                else torch.empty(0, dtype=torch.uint8)
            )

        # Inverse order at the two ranks avoids filling both pipes.
        if self.rank == 0:
            send()
            return recv()
        incoming = recv()
        send()
        return incoming


def launch(fn, *args, timeout=600):
    """Call fn(rank, transport, *args) twice. No distributed service needed."""
    ctx = mp.get_context("spawn")
    r1, w0 = ctx.Pipe(duplex=False)
    r0, w1 = ctx.Pipe(duplex=False)
    workers = [
        ctx.Process(target=fn, args=(i, PipeRank(i, *pair), *args))
        for i, pair in enumerate(((r0, w0), (r1, w1)))
    ]
    try:
        for worker in workers:
            worker.start()
        for end in (r0, w0, r1, w1):
            end.close()
        for worker in workers:
            worker.join(timeout=timeout)
            if worker.exitcode != 0:
                raise RuntimeError(f"rank process failed or timed out, exitcode={worker.exitcode}")
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
