"""Single-node BF16 training for the Mammo-GRG projector and Qwen adapters."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from data import (
    MammoGRGCollator,
    MammoGRGDataset,
    embedding_paths,
    tokenize_conversations,
)
from fetch import MODELS
from model import MammoQwen, enable_fast_kernels, load_decoder


def atomic_save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def schedule(step, total, top):
    warm = math.ceil(0.03 * total)
    if step < warm:
        return top * (step + 1) / warm
    return 0.5 * top * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def batches(n, epoch, batch, micro, rank, world, skip):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42 + epoch)).tolist()
    for i in range(skip * batch, n, batch):
        # An otherwise empty rank must join the last backward pass. Its loss is masked.
        local = order[i : i + batch][rank::world] or [order[i]]
        for j in range(0, len(local), micro):
            yield local[j : j + micro]


def check_training_rows(dataset, tokenizer, stage, features):
    """Derive the exact set of input embedding rows tuned during Stage 2."""
    vocab, checked = set(), set()
    for i, row in enumerate(dataset.samples):
        try:
            turns = row["conversations"]
            ids, labels = tokenize_conversations(tokenizer, turns, stage, 4096)
            slots = ids.eq(-200)
            if slots.sum() != 4 or labels[slots].ne(-100).any():
                raise ValueError("Incorrect visual token mask")
            if labels.eq(tokenizer.eos_token_id).sum() != len(turns) // 2:
                raise ValueError("Incorrect answer mask")
            for path in embedding_paths(row, features):
                if path not in checked:
                    if not path.is_file():
                        raise FileNotFoundError
                    checked.add(path)
            if stage == 2:
                vocab.update(ids[ids >= 0].tolist())
        except Exception as exc:
            raise ValueError(f"Invalid training row {i} ({type(exc).__name__})") from None
    return sorted(vocab) if stage == 2 else None


def load_projector(model, directory, variant, projector=None):
    from fetch import load_weights

    path = projector or directory / "epoch1.pt"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    ck = load_weights(path, variant, 1)
    info = ck["info"]
    if info["stage"] != 1 or info["variant"] != variant or info["base"] != MODELS[variant][1]:
        raise ValueError("Incompatible Stage 1 checkpoint")
    if projector is None:
        done = json.loads((directory / "complete.json").read_text())
        if dict(info, steps=ck["step"], sha256=digest) != done:
            raise ValueError("Stage 1 checkpoint and completed training run disagree")
    model.mm_projector.load_state_dict(
        {k.removeprefix("mm_projector."): p for k, p in ck["state"].items()}, strict=True
    )
    return digest


def check_gradients(model, params, norm, stage):
    if not all(p.grad is not None for p in params) or norm <= 0:
        raise RuntimeError("Missing trainable gradients")
    if model.mm_projector.view_positional_embeddings.grad.abs().sum() == 0:
        raise RuntimeError("Missing view gradients")
    if stage == 2:
        lora = (p.grad for k, p in model.named_parameters() if k.endswith(".b.weight"))
        if model.token_rows.grad.abs().sum() == 0 or not any(g.abs().sum() > 0 for g in lora):
            raise RuntimeError("Missing token or LoRA gradients")


def train(args, rank, world, device, run, out):
    from tensorboardX import SummaryWriter
    from transformers import AutoTokenizer

    stop = False

    def interrupt(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, interrupt)
    variant, stage = args.variant, args.stage
    if (out / "complete.json").exists():
        raise FileExistsError("Stage already completed. Choose a different output directory.")
    epochs, batch, micro, rate = (1, 24, 6, 1e-3) if stage == 1 else (2, 12, 3, 2e-5)
    if args.micro_batch is not None:
        micro = args.micro_batch
    if micro < 1 or batch % (micro * world):
        raise ValueError(f"Micro-batch times GPU count must divide the global batch of {batch}")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    info = dict(
        variant=variant,
        stage=stage,
        base=MODELS[variant][1],
        train_hash=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        epochs=epochs,
        global_batch=batch,
        lr=rate,
        world=world,
        micro=micro,
        fast_kernels=args.fast_kernels,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    dataset = MammoGRGDataset(args.data, args.features, tokenizer, stage, max_length=4096)
    token_ids = check_training_rows(dataset, tokenizer, stage, args.features)
    n = len(dataset)
    steps = math.ceil(n / batch)
    total = steps * epochs
    base = load_decoder(variant, args.model_path, device)
    if args.fast_kernels:
        enable_fast_kernels()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = MammoQwen(base, token_ids).to(device)
    if stage == 2:
        info["stage1_sha256"] = load_projector(model, run / "stage1", variant, args.projector)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=rate, weight_decay=0.0, fused=True)
    step = 0
    latest = out / "latest.pt"
    torch.manual_seed(42 + rank)
    if latest.exists():
        obj = torch.load(latest, weights_only=True, map_location="cpu")
        if obj["info"] != info or obj["tokens"] != token_ids or not 0 < obj["step"] <= total:
            raise ValueError("Resume requires matching training data, model and settings")
        model.restore(obj["state"])
        optim.load_state_dict(obj["optimizer"])
        step = obj["step"]
        cpu_rng, gpu_rng = obj["rng"][rank]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, device)
        del obj
    net = (
        DDP(model, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        if world > 1
        else model
    )
    if rank == 0:
        writer = SummaryWriter(str(run / "tensorboard" / f"stage{stage}"), flush_secs=15)
        print(variant, "stage", stage, "samples", n, "step", step, "total", total, flush=True)
    for epoch in range(step // steps, epochs):
        offset = step % steps
        indices = list(batches(n, epoch, batch, micro, rank, world, offset))
        loader = iter(
            DataLoader(
                dataset,
                batch_sampler=indices,
                collate_fn=MammoGRGCollator(tokenizer),
                pin_memory=True,
                num_workers=args.workers,
                generator=torch.Generator().manual_seed(epoch + rank),
            )
        )
        for s in range(offset, steps):
            begin = time.monotonic()
            size = min(n - s * batch, batch)
            chunks = max(1, math.ceil((size - rank) / (world * micro)))
            lr = schedule(step, total, rate)
            optim.param_groups[0]["lr"] = lr
            optim.zero_grad(set_to_none=True)
            stats = torch.zeros(2, device=device, dtype=torch.float32)
            for k in range(chunks):
                batch_data = {
                    key: x.to(
                        device, non_blocking=True, dtype=torch.bfloat16 if key == "images" else x.dtype
                    )
                    for key, x in next(loader).items()
                }
                with net.no_sync() if world > 1 and k + 1 < chunks else nullcontext():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, count = net(**batch_data)
                    if rank >= size:
                        loss, count = loss * 0, 0
                    (loss / 1024).backward()
                stats[0] += loss.detach()
                stats[1] += count
            if world > 1:
                dist.all_reduce(stats)
            if not torch.isfinite(stats).all() or stats[1] <= 0:
                raise RuntimeError("Invalid loss or empty labels")
            # Convert DDP-averaged gradients into a mean over all supervised tokens.
            scale = 1024 * world / stats[1].item()
            torch._foreach_mul_([p.grad for p in params if p.grad is not None], scale)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 0:
                check_gradients(model, params, norm, stage)
            optim.step()
            step += 1
            if rank == 0:
                value = (stats[0] / stats[1]).item()
                peak = torch.cuda.max_memory_allocated() / 1e9
                for tag, val in [
                    ("loss", value),
                    ("lr", lr),
                    ("grad_norm", norm.item()),
                    ("peak_GB", peak),
                ]:
                    writer.add_scalar("train/" + tag, val, step)
                if step <= 3 or step % 10 == 0 or s + 1 == steps:
                    print(
                        f"{variant} stage {stage} epoch {epoch + 1} step {step}/{total} "
                        f"loss={value:.5f} lr={lr:.3g} peak={peak:.1f}GB "
                        f"seconds={time.monotonic() - begin:.2f}",
                        flush=True,
                    )
            halt = torch.tensor(int(stop), device=device)
            if world > 1:
                dist.all_reduce(halt, op=dist.ReduceOp.MAX)
            interrupted = bool(halt.item()) and step < total
            if interrupted or step % (100 if stage == 1 else 500) == 0 or s + 1 == steps or step == 1:
                local = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
                states = [None] * world
                if world > 1:
                    dist.all_gather_object(states, local)
                else:
                    states = [local]
                if rank == 0:
                    saved = dict(info=info, step=step, state=model.trainable_state(), tokens=token_ids)
                    if s + 1 == steps:
                        atomic_save(out / f"epoch{epoch + 1}.pt", saved)
                    atomic_save(latest, dict(**saved, rng=states, optimizer=optim.state_dict()))
                    del saved
                    writer.flush()
                if world > 1:
                    dist.barrier()
            if interrupted:
                if rank == 0:
                    writer.close()
                    print("Saved latest.pt. Repeat this command to resume.", flush=True)
                return
        del loader
    if rank == 0:
        writer.close()
        final = out / f"epoch{epochs}.pt"
        if step != total or not final.is_file():
            raise RuntimeError("Incomplete final checkpoint")
        with final.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        marker = out / "complete.json"
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(info, steps=step, sha256=digest)))
        os.replace(tmp, marker)
        print("COMPLETE", variant, stage, step, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=MODELS)
    parser.add_argument("stage", type=int, choices=[1, 2])
    parser.add_argument("--data", type=Path, required=True, help="Training conversations JSON array")
    parser.add_argument(
        "--features", type=Path, required=True, help="Root of the four-view feature maps"
    )
    parser.add_argument("--output", type=Path, required=True, help="Run root shared by both stages")
    parser.add_argument("--model-path", type=Path, required=True, help="Local Qwen base model directory")
    parser.add_argument("--projector", type=Path, help="Stage 1 checkpoint to initialize Stage 2")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fast-kernels", action="store_true", help="Use optional FLA and causal-conv1d")
    args = parser.parse_args()
    if args.stage == 1 and args.projector is not None:
        parser.error("--projector is only supported for Stage 2")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", str(world))):
        parser.error("Use a single node with torchrun")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        parser.error("Training requires one visible CUDA device per worker process")
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA device is required")
    device = torch.device("cuda", rank)
    run = args.output / args.variant
    out = run / f"stage{args.stage}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "active.lock").open("a") as lock:
        if rank == 0:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
        try:
            train(args, rank, world, device, run, out)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
