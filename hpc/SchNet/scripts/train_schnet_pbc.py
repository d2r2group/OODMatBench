#!/usr/bin/env python3
"""
SchNet (PyTorch Geometric) with periodic boundary conditions on MatFold OOD splits.

Design:
  - Periodic neighbour lists: pymatgen `Structure.get_neighbor_list` over all
    periodic images within `--cutoff` (optionally capped at the
    `--max_num_neighbors` nearest per atom). Edges are precomputed and handed to
    PyG's SchNet via its `interaction_graph` hook, so `radius_graph`
    (which ignores periodic images) is never used.
  - Graphs are cached once per dataset folder (keyed by mat_index, checked by a
    hash of species, lattice and fractional coordinates) and shared by all splits
    and seeds; a lock file lets one job build while others wait. `--build_cache_only`
    builds it in a CPU job.
  - Defaults follow the Matbench reference entry `SchNet (kgcnn v2.1.0)`
    (materialsproject/matbench benchmarks/matbench_v0.1_SchNet_kgcnn_v2.1.0/run.py):
    periodic range graph with 5 A cutoff and no neighbour cap, 4 interactions,
    128 units, 25 Gaussians (sigma 0.4), mean pooling, MAE loss on standardized
    y, Adam, `--protocol matbench` = fixed epochs, lr constant for 100 epochs
    then linear decay to 1e-5, final-epoch model (800 ep / batch 32 / lr 5e-4;
    mp_gap: 600 / 64 / 1e-4, set by the submit script). Not replicated: kgcnn's
    64-d input embedding and [128, 64, 1] output MLP (PyG uses hidden_channels
    for both and a fixed hidden->hidden/2->1 head).
  - `--protocol early_stopping` (not the Matbench settings): best-val
    checkpoint, ReduceLROnPlateau, patience-based stopping.
  - Writes preds_{train,val,test}.csv (mat_index, n_atoms, y_true, y_pred) from
    the final-epoch model (matbench) or best-validation checkpoint
    (early_stopping); mat_index is a plain string.
  - Any structure that fails to parse aborts the run (no silent row drops).
  - Graph statistics (edges per atom, truncated / isolated atoms) go to metrics.json.

Usage:
  python train_schnet_pbc.py \
    --train_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.train.csv \
    --val_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.validation.csv \
    --test_csv  $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.test.csv \
    --out_dir   results/schnet_pbc/kvrh/index/seed17 \
    --y_norm --readout mean --seed 17
"""

import argparse
import ast
import contextlib
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch_geometric
from pymatgen.core import Structure
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn, optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import SchNet

NON_TARGET_COLS = {"mat_index", "structure", "composition"}


def parse_args():
    p = argparse.ArgumentParser(description="Periodic SchNet regression on OOD splits")
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", required=True, help="Validation CSV (early stopping + predictions)")
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_dir", required=True)
    # Model
    p.add_argument("--hidden_channels", type=int, default=128)
    p.add_argument("--num_filters", type=int, default=128)
    p.add_argument("--num_interactions", type=int, default=4)
    p.add_argument("--num_gaussians", type=int, default=25)
    p.add_argument(
        "--gauss_sigma",
        type=float,
        default=0.4,
        help="Gaussian width in A (kgcnn: 0.4; PyG default would be cutoff/(n-1))",
    )
    p.add_argument("--cutoff", type=float, default=5.0, help="Neighbour cutoff in Angstrom")
    p.add_argument(
        "--max_num_neighbors",
        type=int,
        default=0,
        help="Keep at most this many nearest neighbours per atom; 0 = no cap (Matbench)",
    )
    p.add_argument("--readout", default="mean", choices=["add", "mean"])
    # Training
    p.add_argument(
        "--protocol",
        default="matbench",
        choices=["matbench", "early_stopping"],
        help="matbench: fixed epochs, linear lr decay, final-epoch model; "
        "early_stopping: best-val checkpoint + ReduceLROnPlateau",
    )
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate")
    p.add_argument("--lr_final", type=float, default=1e-5, help="[matbench] final learning rate")
    p.add_argument(
        "--lr_decay_start",
        type=int,
        default=100,
        help="[matbench] epoch after which lr decays linearly to --lr_final",
    )
    p.add_argument(
        "--val_every",
        type=int,
        default=10,
        help="[matbench] evaluate val MAE every N epochs (monitoring only)",
    )
    p.add_argument("--patience", type=int, default=50, help="[early_stopping] patience (epochs)")
    p.add_argument(
        "--lr_patience", type=int, default=25, help="[early_stopping] ReduceLROnPlateau patience"
    )
    p.add_argument(
        "--y_norm",
        action="store_true",
        help="Standardize y with train-split statistics; metrics in original units",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--target_col", default=None, help="Override target column (default: auto-detect)"
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        help="Processes for structure parsing / neighbour lists",
    )
    p.add_argument(
        "--cache_dir",
        default="cache/graphs_pbc",
        help="Dataset-level graph cache (one .npz per dataset folder, cutoff and cap)",
    )
    p.add_argument("--no_cache", action="store_true", help="Build graphs in memory only")
    p.add_argument(
        "--build_cache_only",
        action="store_true",
        help="Build/extend the graph cache for this split's CSVs and exit (CPU job)",
    )
    p.add_argument(
        "--lock_timeout_h",
        type=float,
        default=12.0,
        help="Treat a cache lock older than this as stale (also stale once its SLURM job ends)",
    )
    p.add_argument("--keep_checkpoint", action="store_true", help="Keep best_model.pt")
    p.add_argument(
        "--time_test",
        type=int,
        default=0,
        metavar="N",
        help="Timing run: train N epochs, print the projected wall time for --epochs, "
        "write only timing.json (no metrics.json/predictions, so the run is not "
        "marked done). Graphs are still built and cached.",
    )
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_target_col(columns, path, override=None):
    if override is not None:
        if override not in columns:
            raise ValueError(f"--target_col '{override}' not in {path}; columns={list(columns)}")
        return override
    cands = [c for c in columns if c not in NON_TARGET_COLS]
    if len(cands) != 1:
        raise ValueError(f"Cannot identify target column in {path}: candidates={cands}")
    return cands[0]


# ---------------------------------------------------------------------------
# Periodic graph construction
# ---------------------------------------------------------------------------
def periodic_edges(struct, cutoff, max_nbrs):
    """Directed edges (neighbour -> centre) to all periodic images within `cutoff`
    (self-images of the same site included, zero distance excluded), truncated to
    the `max_nbrs` nearest per centre atom if `max_nbrs` > 0."""
    centre, nbr, _, dist = struct.get_neighbor_list(r=cutoff)
    n_sites = len(struct)
    n_within = np.bincount(centre, minlength=n_sites)
    order = np.lexsort((dist, centre))  # by centre, then distance
    centre, nbr, dist = centre[order], nbr[order], dist[order]
    if max_nbrs > 0:
        rank = np.arange(len(centre)) - np.searchsorted(centre, centre, side="left")
        keep = rank < max_nbrs
    else:
        keep = np.ones(len(centre), dtype=bool)
        max_nbrs = np.inf
    # PyG flow is source_to_target: row 0 = neighbour (message source), row 1 = centre.
    edge_index = np.vstack([nbr[keep], centre[keep]]).astype(np.int64)
    stats = (int((n_within > max_nbrs).sum()), int((n_within == 0).sum()))
    return edge_index, dist[keep].astype(np.float32), stats


def _build_one(task):
    """Worker: structure string -> (z, pos, edge_index[int32], edge_weight, stats)."""
    mat_index, struct_str, cutoff, max_nbrs = task
    try:
        struct = Structure.from_dict(ast.literal_eval(struct_str))
        z = np.array([site.specie.Z for site in struct], dtype=np.int16)
        ei, ew, stats = periodic_edges(struct, cutoff, max_nbrs)
        return z, struct.cart_coords.astype(np.float32), ei.astype(np.int32), ew, stats
    except Exception as e:
        raise RuntimeError(f"mat_index={mat_index} failed: {e}") from e


def build_graphs(ids, structs, cutoff, max_nbrs, num_workers):
    """Build periodic graphs; returns {mat_index: (z, pos, edge_index, edge_weight, stats)}."""
    tasks = ((m, s, cutoff, max_nbrs) for m, s in zip(ids, structs, strict=True))
    t0 = time.time()
    if num_workers > 1:
        # Workers get the default SIGTERM action (main process converts SIGTERM to SystemExit).
        with Pool(
            num_workers, initializer=signal.signal, initargs=(signal.SIGTERM, signal.SIG_DFL)
        ) as pool:
            out = list(pool.imap(_build_one, tasks, chunksize=64))
    else:
        out = [_build_one(t) for t in tasks]
    print(f"  built {len(out)} periodic graphs in {time.time() - t0:.0f}s ({num_workers} workers)")
    return dict(zip(ids, out, strict=True))


def struct_hash(s):
    """Hash of species, lattice matrix and fractional coordinates (rounded to 1e-6).
    Ignores float noise and derived fields (xyz, angles): the mp_* composition/chemsys CSVs
    re-serialise identical structures with last-digit differences."""
    d = ast.literal_eval(s)
    sites = d["sites"]
    species = ";".join(
        ",".join(
            f"{sp['element']}:{float(sp['occu']):.6g}:{sp.get('oxidation_state', '')}"
            for sp in site["species"]
        )
        for site in sites
    )
    num = np.concatenate(
        [np.ravel(d["lattice"]["matrix"]), np.ravel([site["abc"] for site in sites])]
    )
    h = hashlib.sha1(species.encode())
    h.update((np.round(num.astype(float), 6) + 0.0).tobytes())  # + 0.0: -0.0 -> 0.0
    return h.hexdigest()[:16]


def _hash_one(task):
    mat_index, struct_str = task
    try:
        return struct_hash(struct_str)
    except Exception as e:
        raise RuntimeError(f"mat_index={mat_index} failed: {e}") from e


def struct_hashes(ids, structs, num_workers):
    tasks = list(zip(ids, structs, strict=True))
    if num_workers > 1:
        with Pool(
            num_workers, initializer=signal.signal, initargs=(signal.SIGTERM, signal.SIG_DFL)
        ) as pool:
            return dict(zip(ids, pool.imap(_hash_one, tasks, chunksize=256), strict=True))
    return dict(zip(ids, map(_hash_one, tasks), strict=True))


# ---------------------------------------------------------------------------
# Dataset-level graph cache
# ---------------------------------------------------------------------------
# One .npz per (dataset folder, cutoff, neighbour cap), keyed by mat_index, shared by all
# splits and seeds of that dataset. Each entry stores struct_hash() of its structure; a
# mismatch for the same mat_index aborts the run instead of silently using a stale graph.
def cache_path_for(cache_dir, csv_paths, cutoff, max_nbrs):
    dirs = sorted({os.path.dirname(os.path.abspath(p)) for p in csv_paths})
    # "canon1": new file names for caches with the canonical struct_hash; older ones are ignored.
    key = hashlib.sha1(("canon1|" + "|".join(dirs)).encode()).hexdigest()[:10]
    return os.path.join(cache_dir, f"graphs.{key}.c{cutoff:g}.k{max_nbrs}.npz")


def save_cache(path, entries, hashes, cutoff, max_nbrs):
    ids = list(entries)
    zs, poss, eis, ews, stats = zip(*(entries[m] for m in ids), strict=True)
    node_ptr = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
    edge_ptr = np.concatenate([[0], np.cumsum([ew.shape[0] for ew in ews])])
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(
        tmp,
        mat_index=np.array(ids),
        struct_hash=np.array([hashes[m] for m in ids]),
        z=np.concatenate(zs),
        pos=np.concatenate(poss),
        node_ptr=node_ptr,
        edge_index=np.concatenate(eis, axis=1),
        edge_weight=np.concatenate(ews),
        edge_ptr=edge_ptr,
        stats=np.array(stats, dtype=np.int32).reshape(-1, 2),
        cutoff=cutoff,
        max_nbrs=max_nbrs,
    )
    os.replace(tmp, path)


def load_cache(path, cutoff, max_nbrs):
    """-> (entries, hashes), or ({}, {}) if absent.

    Raises RuntimeError if the cache was built with other graph settings.
    """
    if not os.path.exists(path):
        return {}, {}
    with np.load(path) as f:
        if float(f["cutoff"]) != cutoff or int(f["max_nbrs"]) != max_nbrs:
            raise RuntimeError(f"{path} was built with other graph settings")
        z, pos, ei, ew, st = f["z"], f["pos"], f["edge_index"], f["edge_weight"], f["stats"]
        npt, ept = f["node_ptr"], f["edge_ptr"]
        ids = [str(m) for m in f["mat_index"]]
        hashes = dict(zip(ids, (str(h) for h in f["struct_hash"]), strict=True))
    entries = {
        m: (
            z[npt[i] : npt[i + 1]],
            pos[npt[i] : npt[i + 1]],
            ei[:, ept[i] : ept[i + 1]],
            ew[ept[i] : ept[i + 1]],
            tuple(st[i]),
        )
        for i, m in enumerate(ids)
    }
    return entries, hashes


class CacheLock:
    """Exclusive lock file so only one job builds/extends a cache at a time. Waiters poll;
    a lock is treated as stale if its SLURM job is gone or it is older than `timeout_h`."""

    def __init__(self, path, timeout_h):
        self.path, self.timeout = path + ".lock", timeout_h * 3600

    def _stale(self):
        try:
            age = time.time() - os.path.getmtime(self.path)
            with open(self.path) as fh:
                holder = fh.read().split()
        except OSError:
            return False
        if age > self.timeout:
            return True
        jid = holder[2] if len(holder) > 2 else "none"
        if jid != "none" and shutil.which("squeue"):
            r = subprocess.run(["squeue", "-h", "-j", jid], capture_output=True, text=True)
            if r.returncode == 0:
                return not r.stdout.strip()  # empty: holder job finished or was cancelled
            return "invalid job id" in r.stderr.lower()  # purged id; other errors: not stale
        return False

    def __enter__(self):
        announced = False
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(
                    fd,
                    f"{platform.node()} {os.getpid()} "
                    f"{os.environ.get('SLURM_JOB_ID', 'none')}\n".encode(),
                )
                os.close(fd)
                return self
            except FileExistsError:
                if self._stale():
                    print(f"  removing stale lock {self.path}")
                    with contextlib.suppress(OSError):
                        os.remove(self.path)
                    continue
                if not announced:
                    print(f"  waiting for another job building the cache ({self.path})")
                    announced = True
                time.sleep(30)

    def __exit__(self, *exc):
        with contextlib.suppress(OSError):
            os.remove(self.path)


def get_graphs(ids, structs, cutoff, max_nbrs, cache_file, num_workers, lock_timeout_h):
    """Graphs for `ids` (structure strings `structs`), from/into the dataset cache.
    Raises RuntimeError if a cached mat_index has a different structure hash."""
    if cache_file is None:
        return build_graphs(ids, structs, cutoff, max_nbrs, num_workers)
    hashes = struct_hashes(ids, structs, num_workers)

    def check(cached_hashes):
        bad = [m for m in ids if m in cached_hashes and cached_hashes[m] != hashes[m]]
        if bad:
            raise RuntimeError(
                f"{len(bad)} structures differ from cache {cache_file} "
                f"(e.g. {bad[:3]}); delete it if the input data changed"
            )
        return [i for i, m in enumerate(ids) if m not in cached_hashes]

    entries, cached = load_cache(cache_file, cutoff, max_nbrs)
    missing = check(cached)
    if missing:
        with CacheLock(cache_file, lock_timeout_h):
            entries, cached = load_cache(cache_file, cutoff, max_nbrs)  # may have been filled
            missing = check(cached)
            if missing:
                print(f"  cache {cache_file}: {len(entries)} cached, building {len(missing)}")
                entries.update(
                    build_graphs(
                        [ids[i] for i in missing],
                        [structs[i] for i in missing],
                        cutoff,
                        max_nbrs,
                        num_workers,
                    )
                )
                cached.update(hashes)
                save_cache(cache_file, entries, cached, cutoff, max_nbrs)
                print(f"  cache saved: {len(entries)} graphs")
    else:
        print(f"  all {len(ids)} graphs loaded from cache {cache_file}")
    return {m: entries[m] for m in ids}


def to_data(mat_index, entry, y):
    z, pos, ei, ew, (n_trunc, n_iso) = entry
    return Data(
        z=torch.from_numpy(z.astype(np.int64)),
        pos=torch.from_numpy(np.array(pos)),
        edge_index=torch.from_numpy(ei.astype(np.int64)),
        edge_weight=torch.from_numpy(np.array(ew)),
        y=torch.tensor([y], dtype=torch.float),
        natoms=torch.tensor([len(z)], dtype=torch.long),
        n_truncated=torch.tensor([int(n_trunc)], dtype=torch.long),
        n_isolated=torch.tensor([int(n_iso)], dtype=torch.long),
        mat_index=mat_index,
        num_nodes=len(z),
    )


def load_split(args):
    """Read train/val/test CSVs, get graphs via the cache -> ({set: [Data]}, target_col)."""
    paths = {"train": args.train_csv, "val": args.val_csv, "test": args.test_csv}
    frames, target_col = {}, None
    for name, path in paths.items():
        tcol = detect_target_col(pd.read_csv(path, nrows=0).columns, path, args.target_col)
        if target_col not in (None, tcol):
            raise ValueError(f"Target mismatch: '{target_col}' vs '{tcol}' in {path}")
        target_col = tcol
        frames[name] = pd.read_csv(path, usecols=["mat_index", "structure", tcol])
        print(f"  {name}: {len(frames[name])} rows from {path}")
    ids = [str(m) for f in frames.values() for m in f["mat_index"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate mat_index across train/val/test")
    structs = [s for f in frames.values() for s in f["structure"]]
    cache_file = None
    if not args.no_cache:
        os.makedirs(args.cache_dir, exist_ok=True)
        cache_file = cache_path_for(
            args.cache_dir, paths.values(), args.cutoff, args.max_num_neighbors
        )
    graphs = get_graphs(
        ids,
        structs,
        args.cutoff,
        args.max_num_neighbors,
        cache_file,
        args.num_workers,
        args.lock_timeout_h,
    )
    sets = {
        name: [
            to_data(str(m), graphs[str(m)], float(y))
            for m, y in zip(f["mat_index"], f[target_col], strict=True)
        ]
        for name, f in frames.items()
    }
    return sets, target_col


def graph_stats(graphs):
    atoms = sum(int(g.natoms) for g in graphs)
    edges = sum(int(g.edge_index.shape[1]) for g in graphs)
    return {
        "n_graphs": len(graphs),
        "edges_per_atom": edges / max(atoms, 1),
        "frac_atoms_truncated": sum(int(g.n_truncated) for g in graphs) / max(atoms, 1),
        "frac_atoms_isolated": sum(int(g.n_isolated) for g in graphs) / max(atoms, 1),
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class PrecomputedGraph:
    """`interaction_graph` hook for PyG SchNet: returns the periodic edges of the
    current batch instead of calling radius_graph, which ignores periodic images."""

    def __init__(self):
        self.edge_index = None
        self.edge_weight = None

    def __call__(self, pos, batch):
        return self.edge_index, self.edge_weight


def build_model(args, device):
    graph = PrecomputedGraph()
    # cutoff must match the neighbour list: SchNet uses it for the Gaussian
    # expansion range and the cosine envelope in each CFConv.
    model = SchNet(
        hidden_channels=args.hidden_channels,
        num_filters=args.num_filters,
        num_interactions=args.num_interactions,
        num_gaussians=args.num_gaussians,
        cutoff=args.cutoff,
        interaction_graph=graph,
        readout=args.readout,
    ).to(device)
    if model.interaction_graph is not graph:
        raise RuntimeError("PyG SchNet ignored interaction_graph; need torch_geometric >= 2.3")
    # GaussianSmearing computes exp(coeff * (d - mu)^2) with coeff = -0.5 / width^2.
    model.distance_expansion.coeff = -0.5 / args.gauss_sigma**2
    return model, graph


def forward(model, graph, batch):
    graph.edge_index, graph.edge_weight = batch.edge_index, batch.edge_weight
    return model(batch.z, batch.pos, batch.batch).reshape(-1)


def train_one_epoch(model, graph, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = nn.functional.l1_loss(forward(model, graph, batch), batch.y.reshape(-1))
        loss.backward()
        optimizer.step()
        total += loss.item() * batch.num_graphs
        n += batch.num_graphs
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, graph, loader, device, y_mean=0.0, y_std=1.0):
    """(y_true, y_pred, n_atoms, mat_index) in original units, in loader order."""
    model.eval()
    ys, ps, ns, ids = [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        ps.append(forward(model, graph, batch).cpu().numpy() * y_std + y_mean)
        ys.append(batch.y.reshape(-1).cpu().numpy() * y_std + y_mean)
        ns.append(batch.natoms.reshape(-1).cpu().numpy())
        ids.extend(batch.mat_index)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ns), ids


def compute_metrics(y_true, y_pred, label):
    m = {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "n": len(y_true),
    }
    print(f"  {label:5s}: R2={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  (n={m['n']})")
    return m


def report_timing(args, early, t_graphs, t_train, t_val, sets, ckpt):
    """Project the full run's wall time from a --time_test run and write timing.json."""
    steady = t_train[1:] or t_train  # epoch 1 includes CUDA warm-up
    per_train, per_val = float(np.mean(steady)), float(np.mean(t_val[1:] or t_val))
    n_val_evals = args.epochs if early else args.epochs // args.val_every + 2
    n_all = sum(len(v) for v in sets.values())
    final_eval = per_val * n_all / max(len(sets["val"]), 1)  # train+val+test predictions
    total = args.epochs * per_train + n_val_evals * per_val + final_eval
    out = {
        "epochs_timed": len(t_train),
        "train_epoch_s": per_train,
        "val_eval_s": per_val,
        "graph_build_or_load_s": t_graphs,
        "projected_epochs": args.epochs,
        "projected_training_h": total / 3600,
        "projected_h_without_cache": (total + t_graphs) / 3600,
        "protocol": args.protocol,
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    with open(os.path.join(args.out_dir, "timing.json"), "w") as f:
        json.dump(out, f, indent=2)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    bound = " (upper bound: early stopping usually ends sooner)" if early else ""
    print(
        f"\nTiming test ({len(t_train)} epochs): {per_train:.1f} s/epoch train, {per_val:.1f} s "
        "per val pass, "
        f"graphs {t_graphs:.0f} s.\nProjected for {args.epochs} epochs: {total / 3600:.2f} "
        f"h{bound}; "
        f"add {t_graphs / 3600:.2f} h if graphs are not cached yet.\n"
        f"Wrote {os.path.join(args.out_dir, 'timing.json')} (no metrics.json, run not marked done)."
    )


def main():
    args = parse_args()
    # SLURM sends SIGTERM on scancel/timeout; exiting via SystemExit releases a held cache lock.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"Device: {device} | seed={args.seed} | torch {torch.__version__} | "
        f"PyG {torch_geometric.__version__} | workers={args.num_workers}"
    )
    t0 = time.time()

    sets, target_col = load_split(args)
    t_graphs = time.time() - t0
    gstats = {k: graph_stats(v) for k, v in sets.items()}
    for k, v in gstats.items():
        print(
            f"  {k}: {v['n_graphs']} graphs, {v['edges_per_atom']:.1f} edges/atom, "
            f"truncated {100 * v['frac_atoms_truncated']:.1f}%, "
            f"isolated {100 * v['frac_atoms_isolated']:.2f}% of atoms"
        )
    print(f"Graphs ready in {t_graphs:.0f}s")
    if args.build_cache_only:
        return
    os.makedirs(args.out_dir, exist_ok=True)

    y_tr = np.array([float(g.y) for g in sets["train"]])
    if args.y_norm:
        y_mean, y_std = float(y_tr.mean()), float(y_tr.std())
        if not np.isfinite(y_std) or y_std < 1e-8:
            y_std = 1.0
        for graphs in sets.values():
            for g in graphs:
                g.y = (g.y - y_mean) / y_std
    else:
        y_mean, y_std = 0.0, 1.0
    print(
        f"Target '{target_col}': train mean={y_tr.mean():.4f} std={y_tr.std():.4f} "
        f"(y_norm={args.y_norm})"
    )

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        sets["train"], batch_size=args.batch_size, shuffle=True, generator=gen
    )
    eval_loaders = {
        k: DataLoader(v, batch_size=args.batch_size, shuffle=False) for k, v in sets.items()
    }

    model, graph = build_model(args, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SchNet: {n_params:,} parameters")
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    early = args.protocol == "early_stopping"
    if early:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=args.lr_patience, factor=0.5, min_lr=1e-6
        )
    else:
        # kgcnn LinearLearningRateScheduler: constant until lr_decay_start, then
        # linear to lr_final at the last epoch. Stepped once per epoch.
        span = max(args.epochs - args.lr_decay_start, 1)
        frac = args.lr_final / args.lr
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda e: (
                1.0
                if e < args.lr_decay_start
                else 1.0 - (1.0 - frac) * min(e - args.lr_decay_start, span) / span
            ),
        )

    ckpt = os.path.join(args.out_dir, "best_model.pt")
    best, best_epoch, wait, history = float("inf"), 0, 0, []
    t_train, t_val = [], []
    for epoch in range(1, args.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        te = time.time()
        train_loss = train_one_epoch(model, graph, train_loader, optimizer, device)
        t_train.append(time.time() - te)
        val_mae = float("nan")
        if early or args.time_test or epoch % args.val_every == 0 or epoch in (1, args.epochs):
            te = time.time()
            yv, pv, _, _ = evaluate(model, graph, eval_loaders["val"], device, y_mean, y_std)
            val_mae = float(mean_absolute_error(yv, pv))
            t_val.append(time.time() - te)
        history.append(
            {"epoch": epoch, "train_loss_norm": train_loss, "val_mae": val_mae, "lr": lr_now}
        )
        if epoch == 1 or epoch % 10 == 0 or args.time_test:
            print(
                f"  [epoch {epoch:03d}] train_L1(norm)={train_loss:.4f} val_MAE={val_mae:.4f} "
                f"lr={lr_now:.1e} ({t_train[-1]:.1f}s)"
            )
        if args.time_test and epoch >= args.time_test:
            report_timing(args, early, t_graphs, t_train, t_val, sets, ckpt)
            return
        if not early:
            scheduler.step()
            continue
        scheduler.step(val_mae)
        if val_mae < best:
            best, best_epoch, wait = val_mae, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  early stop at epoch {epoch} (best {best_epoch})")
                break

    if early:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print("\nBest-validation checkpoint:")
    else:
        best_epoch, best = len(history), history[-1]["val_mae"]
        print("\nFinal-epoch model:")
    results = {}
    for name in ("train", "val", "test"):
        yt, yp, na, ids = evaluate(model, graph, eval_loaders[name], device, y_mean, y_std)
        results[name] = compute_metrics(yt, yp, name)
        pd.DataFrame({"mat_index": ids, "n_atoms": na, "y_true": yt, "y_pred": yp}).to_csv(
            os.path.join(args.out_dir, f"preds_{name}.csv"), index=False
        )
    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)

    elapsed = time.time() - t0
    metrics = {
        **results,
        "target": target_col,
        "model": "schnet",
        "periodic_boundary_conditions": True,
        "seed": args.seed,
        "y_norm": bool(args.y_norm),
        "y_mean": y_mean,
        "y_std": y_std,
        "readout": args.readout,
        "hidden_channels": args.hidden_channels,
        "num_filters": args.num_filters,
        "num_interactions": args.num_interactions,
        "num_gaussians": args.num_gaussians,
        "gauss_sigma": args.gauss_sigma,
        "cutoff": args.cutoff,
        "max_num_neighbors": args.max_num_neighbors or None,
        "protocol": args.protocol,
        "lr": args.lr,
        "lr_final": args.lr_final if not early else None,
        "lr_decay_start": args.lr_decay_start if not early else None,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience if early else None,
        "lr_patience": args.lr_patience if early else None,
        "model_epoch": best_epoch,
        "model_val_mae": best,
        "epochs_run": len(history),
        "n_params": int(n_params),
        "graph_stats": gstats,
        "elapsed_seconds": round(elapsed, 1),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "host": platform.node(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "train_csv": os.path.abspath(args.train_csv),
        "val_csv": os.path.abspath(args.val_csv),
        "test_csv": os.path.abspath(args.test_csv),
    }
    # Written last: its presence marks the run as complete for the submit script.
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    if not early and args.keep_checkpoint:
        torch.save(model.state_dict(), ckpt)
    if not args.keep_checkpoint and os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"\nSaved to {args.out_dir} ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
