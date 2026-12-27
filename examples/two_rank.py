"""Compare a real optimizer in two processes with a separate dense oracle."""

import argparse
import copy
import datetime
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

import carrier
from carrier.pipes import launch
from carrier.plan import Plan


def exercise(rank, transport, args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    plan = (
        Plan.from_dict(json.loads(Path(args.plan).read_text())) if args.plan else Plan.sign_first()
    )
    torch.manual_seed(477)
    p = torch.nn.Parameter(torch.randn(111, device=device))
    q = torch.nn.Parameter(torch.tensor([1.0], device=device))

    def optimizer():
        return carrier.Carrier([p, q], 0.02, beta=0.75, plan=plan, transport=transport)

    opt = optimizer()
    expected = torch.cat((p.detach(), q.detach())).clone()
    ref = torch.zeros((2, 112), device=device)
    sent = 0
    for t in range(12):
        if t == 6:
            saved = copy.deepcopy(opt.state_dict())
            opt = optimizer()
            opt.load_state_dict(saved)
        grads = torch.randn(2, 112, device=device)
        grads[1, :32] = -grads[0, :32]  # perpetual exact cancellation
        p.grad, q.grad = grads[rank, :-1], grads[rank, -1:]
        ref = ref * 0.75 + grads
        expected = expected - 0.02 * torch.sign(ref[0] + ref[1])
        opt.step()
        sent += sum(r.left if rank == 0 else r.right for r in opt.last_trace)
        actual = torch.cat((p.detach(), q.detach()))
        if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
            raise AssertionError("parameter mismatch")
        saved_m = torch.cat([opt.state[v]["momentum_buffer"] for v in (p, q)])
        if not torch.equal(saved_m.view(torch.int32), ref[rank].view(torch.int32)):
            raise AssertionError("private momentum mismatch")
        if opt.state[p]["step"] != t + 1:
            raise AssertionError("step lost on restart")
    before = copy.deepcopy(opt.state_dict())
    for bad in ("missing", "nan"):
        if rank == 1:
            p.grad = None if bad == "missing" else torch.full_like(p, float("nan"))
        try:
            opt.step()
        except ValueError:
            pass
        else:
            raise AssertionError("bad input should fail collectively")
        torch.testing.assert_close(before, opt.state_dict(), rtol=0, atol=0)
        assert torch.equal(torch.cat((p.detach(), q.detach())), expected)
    lone = carrier.compile(plan=Plan())
    result, _ = lone.rank(torch.tensor([float(1 - 2 * rank)], device=device), transport=transport)
    assert result.item() == 0
    backend = "pipe" if transport else dist.get_backend()
    print(
        f"PASS rank={rank} backend={backend} updates=12 "
        f"resume=6 invalid=2 payload_with_preflight={sent}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--plan", help="Path to the same plan JSON on both ranks")
    parser.add_argument("--pipes", action="store_true")
    args = parser.parse_args()
    if args.pipes:
        if args.device != "cpu":
            parser.error("pipes need CPU tensors")
        return launch(exercise, args)
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl" if args.device == "cuda" else "gloo", timeout=datetime.timedelta(seconds=240)
    )
    try:
        exercise(dist.get_rank(), None, args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
