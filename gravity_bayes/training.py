"""Single-device, bounded, resumable experiments on the audited generation prior."""

import copy, hashlib, json, math, os, random, time, subprocess
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from .config import Config
from .data.audit import write, PROFILES, schema, FORBIDDEN
from .data.store import Store
from .evaluation import evaluate, validate
from .models.factory import build
from .profile import guard, sync


def read(file):
    return json.loads(Path(file).read_text())


def verification(store, runs):
    cfg = store.cfg
    audit = store.audit
    if cfg.route == "projection":
        raise RuntimeError("A1 failed the known-partition representation diagnostic. Pilot only.")
    profile = read(runs / "profiles" / (cfg.experiment + ".json"))
    rep = read(runs / "audit_s1" / "representation.json")
    if not (profile["passed"] and profile["split_hash"] == store.split_hash and rep["physics"]):
        raise RuntimeError("missing device, split or physics verification")
    if (
        profile["config"]["microbatch"] != cfg.microbatch
        or profile["config"]["heun_steps"] != cfg.heun_steps
        or profile["config"].get("spectrum", False) != cfg.spectrum
        or profile["config"].get("gravity_input", "spatial") != cfg.gravity_input
    ):
        raise RuntimeError("profile the requested batch and solver first")
    if cfg.route in ("b1", "b2"):
        gate = read(runs / "profiles" / f"{cfg.experiment}_gate_cuda.json")
        if not (
            gate["passed"]
            and gate["config"] == cfg.resolve()
            and gate["split_hash"] == store.split_hash
            and gate["code_hash"] == identity(store)["code_hash"]
            and profile["config"] == cfg.resolve()
        ):
            raise RuntimeError("architecture and profile checks required for this grid and code")
    if audit["failures"] or read(store.out / "missing.json"):
        raise RuntimeError("P0 failure")
    if cfg.route == "acode":
        native = read(runs / "audit" / "native_replay.json")
        if not (
            native["passed"]
            and len(native["rows"]) == 36
            and rep["decoder"]
            and read(store.out / "M246.json")["count"] == 833
            and audit["scope"] == "s1"
        ):
            raise RuntimeError("AC0, representation or C3 gate not met")
        # Check the support of every label without exposing it to the encoder.
        from .models.a_code import pack, transform

        transform(pack(list(store.labels.values()), "cpu"))
    elif not (audit["scope"] == "all" and len(store.records) == 10000):
        raise RuntimeError("Grid models require complete audit")


def identity(store):
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / "gravity_bayes").rglob("*.py"))
    h = hashlib.sha256()
    for f in sources:
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    version = os.getenv("CODE_VERSION")
    if not version and (root / ".git").exists():
        version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return dict(
        commit=version,
        code_hash=h.hexdigest(),
        dependencies={f.name: f.read_text() for f in sorted((root / "env").glob("*.lock"))},
        data_hashes=store.audit["hashes"],
        split_hash=store.split_hash,
        scope=store.audit["scope"],
        normalizer=store.scales,
        policy=PROFILES[store.cfg.profile],
        forbidden=list(FORBIDDEN),
        param_schema=schema(),
        runtime=dict(torch=str(torch.__version__), numpy=np.__version__, hip=torch.version.hip),
    )


def schedule(cfg, step, total):
    if step < cfg.warmup:
        return (step + 1) / max(cfg.warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * (step - cfg.warmup) / max(1, total - cfg.warmup)))


def epoch_keys(keys, seed, step, batch):
    # Carry the tail across epoch boundaries, preserving the effective batch.
    epoch, offset = divmod(step * batch, len(keys))
    out = []
    while len(out) < batch:
        order = np.random.default_rng([seed, epoch]).permutation(len(keys))
        out.extend(keys[i] for i in order[offset : offset + batch - len(out)])
        epoch += 1
        offset = 0
    return out


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
        gpu=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    )


def restore(rng):
    torch.set_rng_state(rng["torch"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    if rng["gpu"] is not None:
        torch.cuda.set_rng_state_all(rng["gpu"])


def setup(cfg, device, root):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.65, device)
        torch.cuda.reset_peak_memory_stats(device)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    return guard(cfg, device, root)


def save(state, file):
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(file)


def load_checkpoint(file):
    # Only open checkpoints written by this project in trusted run directories.
    return torch.load(file, map_location="cpu", weights_only=False)


class ExperimentRecorder:
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

    def save_resolved_config(self, config):
        write(self.path / "resolved.json", config.resolve())

    def record_provenance(self, provenance):
        write(self.path / "provenance.json", provenance)

    def record_metrics(self, record):
        line = json.dumps(record, allow_nan=False)
        with (self.path / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def run_training(cfg, root, runs, device, path, resume=False, pilot_steps=None):
    pilot = pilot_steps is not None
    initial = setup(cfg, device, root)
    store = Store(root, runs, cfg, pilot=pilot)
    if not pilot:
        verification(store, runs)
        restart = read(runs / "profiles" / f"{cfg.experiment}_restart.json")
        if (
            not restart["passed"]
            or restart["scope"] != store.audit["scope"]
            or (
                cfg.route in ("b1", "b2")
                and (
                    restart["code_hash"] != identity(store)["code_hash"]
                    or restart["config"] != cfg.resolve()
                )
            )
            or restart["config"].get("spectrum", False) != cfg.spectrum
            or restart["config"].get("gravity_input", "spatial") != cfg.gravity_input
            or restart["config"]["effective_batch"] != cfg.effective_batch
        ):
            raise RuntimeError("checkpoint regression missing for this data scope")
    train = store.splits["train"]
    if pilot and cfg.grid and store.audit["scope"] != "all":
        # Only the first 36 training cases were staged for the pilot.
        train = train[:36]
    val = store.splits["val"]
    if not train or (not pilot and not val):
        raise RuntimeError("incomplete split")
    batch = cfg.effective_batch
    maximum = min(cfg.max_steps or 10**9, math.ceil((cfg.max_epochs or 10**9) * len(train) / batch))
    total = maximum if not pilot else min(maximum, pilot_steps)
    if total < 1:
        raise ValueError("invalid step limit")
    if path.exists() and not resume and any(path.iterdir()):
        raise FileExistsError(path)
    recorder = ExperimentRecorder(path)
    provenance = identity(store)
    model = build(cfg, store.scales).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(cfg, i, maximum))
    ema = copy.deepcopy(model).eval().requires_grad_(False) if cfg.grid else None
    step, checks, stale, best = 0, 0, 0, float("inf")
    if resume:
        state = load_checkpoint(path / "last.pt")
        previous = state["provenance"]
        for k in ["code_hash", "data_hashes", "split_hash", "policy", "normalizer", "dependencies"]:
            if provenance[k] != previous[k]:
                raise RuntimeError("resume mismatch: " + k)
        if state["config"] != asdict(cfg) or state["pilot"] != pilot:
            raise RuntimeError("configuration mismatch")
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step, checks, stale, best = [state[k] for k in ("step", "checks", "stale", "best")]
        restore(state["rng"])
        del state
    recorder.save_resolved_config(cfg)
    recorder.record_provenance(provenance)
    recorder.record_metrics(
        dict(
            start_at=step,
            maximum=maximum,
            limit=total,
            pilot=pilot,
            device=str(device),
            params=sum(p.numel() for p in model.parameters()),
            initial=initial,
            seed=cfg.seed,
            route=cfg.route,
        )
    )
    if not pilot and not provenance["dependencies"]:
        raise RuntimeError("missing locks")
    if step >= total:
        raise RuntimeError("run complete")
    previous = time.monotonic()
    last_record = {}
    for step in range(step + 1, total + 1):
        if step == 1 or step % 10 == 0:
            guard(cfg, device, root)
            guard(cfg, device, path)
        model.train()
        ids = epoch_keys(train, cfg.seed, step - 1, batch)
        opt.zero_grad(set_to_none=True)
        sum_loss = 0.0
        io = 0.0
        for i in range(0, batch, cfg.microbatch):
            keys = ids[i : i + cfg.microbatch]
            t0 = time.monotonic()
            # Separate observation and path seeds. Independent of checkpoint traffic.
            index = step * batch + i
            c, t = store.batch(keys, cfg.seed * 100000000 + index, device)
            io += time.monotonic() - t0
            rng = torch.Generator(device=device).manual_seed(cfg.seed * 200000000 + index)
            loss = model.loss(c, t, rng) * (len(keys) / batch)
            if not torch.isfinite(loss):
                raise FloatingPointError((step, keys))
            loss.backward()
            sum_loss += loss.item()
            del c, t, loss
        grad = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip, error_if_nonfinite=True)
        )
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - cfg.ema)
        sync(device)
        epoch = step * batch / len(train)
        now = time.monotonic()
        last_record = dict(
            step=step,
            epoch=epoch,
            unique_geologies_seen=min(step * batch, len(train)),
            loss=sum_loss,
            lr=lr,
            grad_norm=grad,
            io_s=io,
            step_s=now - previous,
            keys=ids,
        )
        if step <= 5 or step % 25 == 0 or pilot:
            last_record["resources"] = guard(cfg, device, path)
            recorder.record_metrics(last_record)
            write(path / "heartbeat.json", dict(last_record, utc=time.time(), status="running"))
        check = (
            step % cfg.every_steps == 0
            if cfg.every_steps
            else int(epoch / cfg.every_epochs) != int((epoch - batch / len(train)) / cfg.every_epochs)
        )
        improved = False
        if not pilot and (check or step == total):
            checks += 1
            selected = ema if ema is not None else model
            valid = validate(selected, store, val, device)
            full = step == total or (step % cfg.posterior_every == 0 if cfg.grid else checks % 5 == 0)
            summary = dict(step=step, validation_loss=valid, full=full)
            if full or not cfg.grid:
                cohort = val[:100] if full else val[:8]
                means = evaluate(
                    selected,
                    store,
                    cohort,
                    cfg.posterior_samples,
                    device,
                    path / f"posterior_{step}.json",
                    provenance["code_hash"],
                )
                summary.update(posterior=means, case_count=len(cohort))
                # Keep the selection criteria fixed; never tune on the test partition.
                penalty = abs(means["cover90"] - 0.9)
                score = (
                    penalty + means["contrast_rmse"] / 500 + means["crps"] / 500
                    if cfg.grid
                    else valid + penalty
                )
                improved = score < best
                if improved:
                    best = score
                stale = (
                    0
                    if improved
                    else stale + (cfg.posterior_every // cfg.every_steps if cfg.grid else 1)
                )
                summary.update(score=score, best=best, patience_used=stale)
            recorder.record_metrics(summary)
            last_record.update(summary)
        pause = not pilot and step % 10 == 0 and (root / "PAUSE").exists()
        if (
            check
            or step == total
            or step % cfg.checkpoint_every == 0
            or (not pilot and step == 5)
            or pause
        ):
            guard(cfg, device, path)
            state = dict(
                step=step,
                checks=checks,
                stale=stale,
                best=best,
                pilot=pilot,
                config=asdict(cfg),
                resolved=cfg.resolve(),
                provenance=provenance,
                model=model.state_dict(),
                ema=ema.state_dict() if ema is not None else None,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                rng=rng_state(),
                last_record=last_record,
            )
            save(state, path / "last.pt")
            if improved:
                save(state, path / "best.pt")
            del state
        if pause:
            write(path / "heartbeat.json", dict(last_record, utc=time.time(), status="paused"))
            raise SystemExit(75)
        if stale >= cfg.patience:
            break
        previous = time.monotonic()
    write(
        path / "heartbeat.json",
        dict(
            last_record,
            utc=time.time(),
            status="pilot_done" if pilot else "early_stopped" if stale >= cfg.patience else "finished",
        ),
    )
    return last_record


def restore_model(file, device, root, runs):
    state = load_checkpoint(file)
    cfg = Config(**state["config"])
    setup(cfg, device, root)
    store = Store(root, runs, cfg, pilot=state["pilot"])
    if (
        state["provenance"]["split_hash"] != store.split_hash
        or state["provenance"]["data_hashes"] != store.audit["hashes"]
    ):
        raise RuntimeError("different data or split")
    model = build(cfg, state["provenance"]["normalizer"])
    model.load_state_dict(state["ema"] or state["model"])
    return model.eval().to(device), store, state["provenance"]["code_hash"]
