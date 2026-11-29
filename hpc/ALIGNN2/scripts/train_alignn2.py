#!/usr/bin/env python3
"""
ALIGNN 2.0 (pure-PyTorch ALIGNN, Lee et al., arXiv:2609.19487; package `alignn` >= 2026.x,
github.com/atomgptlab/alignn) on MatFold OOD splits.

Uses the package's own model (`ALIGNNAtomWisePure`), graph builder (`build_pure_torch_graph`),
line-graph construction, batching and optimizer grouping; this script adds only data handling,
the training loop and outputs, in the same layout as hpc/CGCNN and hpc/SchNet:
  - Structures come straight from the split CSV's `structure` column (pymatgen dict -> jarvis
    Atoms); no POSCAR/CIF intermediates.
  - Atom graphs (Z, directed edges, displacement vectors r) are cached once per dataset folder
    (keyed by mat_index, checked by a hash of species, lattice and fractional coordinates) and
    shared by all splits and seeds; a lock file lets one job build while others wait.
    `--build_cache_only` builds the cache in a CPU job. The line graph and the 92-d CGCNN atom
    features are rebuilt per batch with the package functions (the line graph is ~12x larger
    than the atom graph, so it is not cached).
  - Defaults are the Matbench v0.1 ALIGNN settings (matbench_v0.1_alignn: run.py +
    config_example.json, alignn 2021.12.27; Choudhary & DeCost, npj Comput. Mater. 7, 185 (2021)):
      graph   k-nearest, 12 neighbours within 8 A; full line graph (three-body cutoff = 8 A, as the
              ALIGNN 2.0 paper's kNN graphs); 92-d CGCNN atom features
      model   4 ALIGNN + 4 edge-gated GCN layers, hidden 256, embedding 64, 80 bond RBFs (0-8 A),
              40 angle-cosine RBFs (-1..1), mean pooling, linear head
      train   MSE on raw targets, AdamW lr 1e-3, weight decay 1e-5 (package group_decay), OneCycle
              (pct_start 0.3, stepped per batch), batch 32, 500 epochs, final-epoch model.
    Differences that come with ALIGNN 2.0 itself (not settings): LayerNorm instead of BatchNorm;
    the kNN graph keeps the 12 nearest neighbours per source atom as directed edges (no
    symmetrisation, no 12th-shell ties, no cutoff extension for atoms with < 12 neighbours
    within 8 A). Matbench validated on a copy of 25 % of its training fold; here the split's
    ID validation set is used for monitoring (and for `--select best_val`).
  - Writes preds_{train,val,test}.csv (mat_index, n_atoms, y_true, y_pred), metrics.json
    (written last = run complete), history.csv, model.pt (state dict for ALIGNNAtomWisePure)
    and model_config.json.
  - Resumable: last.pt is saved every --ckpt_every epochs and picked up by a restarted job
    (straight to the final evaluation if training had finished); --time_test neither reads nor
    writes it.
  - Any structure that fails to parse aborts the run (no silent row drops).

Usage:
  python train_alignn2.py \
    --train_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.train.csv \
    --val_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.validation.csv \
    --test_csv  $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.test.csv \
    --out_dir   results/alignn2/kvrh/index/seed17 --seed 17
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

import alignn
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from alignn.models.alignn_atomwise_pure import ALIGNNAtomWisePure, ALIGNNAtomWisePureConfig
from alignn.torch_graph_builder import (
    TorchGraph,
    _line_graph_edges,
    batch_torch_graphs,
    build_pure_torch_graph,
)
from alignn.utils import group_decay
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

NON_TARGET_COLS = {"mat_index", "structure", "composition"}
# The package's dense torch neighbour search, never matscipy (used by default when installed): same
# distances, but matscipy can keep a different atom among those tied at the 12th distance, so the
# graphs would depend on the environment.
USE_MATSCIPY = False


def parse_args():
    p = argparse.ArgumentParser(description="ALIGNN 2.0 (pure torch) regression on OOD splits")
    p.add_argument("--train_csv", required=True)
    p.add_argument(
        "--val_csv",
        required=True,
        help="Validation CSV (monitoring, --select best_val, predictions)",
    )
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_dir", required=True)
    # Graph (Matbench ALIGNN: k-nearest, cutoff 8, 12 neighbours, cgcnn features)
    p.add_argument("--cutoff", type=float, default=8.0, help="Neighbour search radius in A")
    p.add_argument("--max_neighbors", type=int, default=12, help="Nearest neighbours kept per atom")
    p.add_argument(
        "--three_body_cutoff",
        type=float,
        default=None,
        help="Only bonds <= this form angle triplets (default: = --cutoff, full line graph)",
    )
    # Model (Matbench ALIGNN)
    p.add_argument("--alignn_layers", type=int, default=4)
    p.add_argument("--gcn_layers", type=int, default=4)
    p.add_argument("--hidden_features", type=int, default=256)
    p.add_argument("--embedding_features", type=int, default=64)
    p.add_argument("--edge_input_features", type=int, default=80)
    p.add_argument("--triplet_input_features", type=int, default=40)
    # Training (Matbench ALIGNN)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="OneCycle max lr")
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--loss", choices=["mse", "l1"], default="mse")
    p.add_argument(
        "--standardize",
        action="store_true",
        help="Train on standardized y (Matbench ALIGNN uses raw targets)",
    )
    p.add_argument(
        "--select",
        choices=["final", "best_val"],
        default="final",
        help="Model for predictions: final epoch (Matbench) or best val MAE",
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
        help="Processes for graph building; DataLoader workers = min(this - 1, 6)",
    )
    p.add_argument(
        "--cache_dir",
        default="cache/graphs_alignn2",
        help="Dataset-level graph cache (one .npz per dataset folder and graph settings)",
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
    p.add_argument(
        "--ckpt_every", type=int, default=5, help="Save last.pt for resuming every N epochs"
    )
    p.add_argument("--no_resume", action="store_true", help="Ignore an existing last.pt")
    p.add_argument(
        "--time_test",
        type=int,
        default=0,
        metavar="N",
        help="Timing run: train N epochs, print the projected wall time for --epochs, "
        "write only timing.json (run not marked done). Graphs are still built and cached.",
    )
    p.add_argument(
        "--verify_graphs",
        type=int,
        default=0,
        metavar="N",
        help="Check N cached graphs + batched line graphs against the package's "
        "build_pure_torch_graph and the model's batched vs single outputs, then exit",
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
# Graph construction (package builder; atom graph only, line graph per batch)
# ---------------------------------------------------------------------------
def to_jarvis(struct_str):
    """pymatgen Structure dict string -> jarvis Atoms (ordered structures only)."""
    from jarvis.core.atoms import Atoms
    from pymatgen.core import Structure

    s = Structure.from_dict(ast.literal_eval(struct_str))
    if not s.is_ordered:
        raise ValueError("disordered structure")
    elements = [getattr(site.specie, "element", site.specie).symbol for site in s]
    return Atoms(
        lattice_mat=s.lattice.matrix, coords=s.frac_coords, elements=elements, cartesian=False
    )


def _init_worker():
    torch.set_num_threads(1)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # main process converts SIGTERM to SystemExit


def _build_one(task):
    """Worker: structure string -> (z[int16], edge_index[int32, 2xE], r[float32, Ex3], stats)."""
    mat_index, struct_str, cutoff, max_nbrs = task
    try:
        atoms = to_jarvis(struct_str)
        g = build_pure_torch_graph(
            atoms=atoms,
            two_body_cutoff=cutoff,
            max_neighbors=max_nbrs,
            atom_features="atomic_number",
            compute_line_graph=False,
            use_matscipy_topology=USE_MATSCIPY,
        )
        z = g.ndata["Z"].numpy().astype(np.int16)
        ei = torch.stack([g.src, g.dst]).numpy().astype(np.int32)
        r = g.edata["r"].detach().numpy().astype(np.float32)
        n_out = np.bincount(ei[0], minlength=len(z))
        stats = (int((n_out < max_nbrs).sum()), int((n_out == 0).sum()))
        return z, ei, r, stats
    except Exception as e:
        raise RuntimeError(f"mat_index={mat_index} failed: {e}") from e


def build_graphs(ids, structs, gcfg, num_workers):
    """Build atom graphs; returns {mat_index: (z, edge_index, r, stats)}."""
    tasks = ((m, s, *gcfg) for m, s in zip(ids, structs, strict=True))
    t0 = time.time()
    if num_workers > 1:
        with Pool(num_workers, initializer=_init_worker) as pool:
            out = list(pool.imap(_build_one, tasks, chunksize=32))
    else:
        out = [_build_one(t) for t in tasks]
    print(f"  built {len(out)} graphs in {time.time() - t0:.0f}s ({num_workers} workers)")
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
        with Pool(num_workers, initializer=_init_worker) as pool:
            return dict(zip(ids, pool.imap(_hash_one, tasks, chunksize=256), strict=True))
    return dict(zip(ids, map(_hash_one, tasks), strict=True))


# ---------------------------------------------------------------------------
# Dataset-level graph cache (same scheme as hpc/CGCNN/scripts/train_cgcnn.py)
# ---------------------------------------------------------------------------
def cache_path_for(cache_dir, csv_paths, gcfg):
    cutoff, max_nbrs = gcfg
    dirs = sorted({os.path.dirname(os.path.abspath(p)) for p in csv_paths})
    key = hashlib.sha1(("canon1|" + "|".join(dirs)).encode()).hexdigest()[:10]
    return os.path.join(cache_dir, f"graphs.{key}.c{cutoff:g}.k{max_nbrs}.npz")


def save_cache(path, entries, hashes, gcfg):
    ids = list(entries)
    zs, eis, rs, stats = zip(*(entries[m] for m in ids), strict=True)
    node_ptr = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
    edge_ptr = np.concatenate([[0], np.cumsum([r.shape[0] for r in rs])])
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(
        tmp,
        mat_index=np.array(ids),
        struct_hash=np.array([hashes[m] for m in ids]),
        z=np.concatenate(zs),
        node_ptr=node_ptr,
        edge_index=np.concatenate(eis, axis=1),
        r=np.concatenate(rs),
        edge_ptr=edge_ptr,
        stats=np.array(stats, dtype=np.int32).reshape(-1, 2),
        gcfg=np.array(gcfg, dtype=float),
        alignn_version=np.array(alignn.__version__),
    )
    os.replace(tmp, path)


def load_cache(path, gcfg):
    """-> (entries, hashes), or ({}, {}) if absent.

    Raises RuntimeError if the cache was built with other graph settings.
    """
    if not os.path.exists(path):
        return {}, {}
    with np.load(path) as f:
        if not np.allclose(f["gcfg"], np.array(gcfg, dtype=float)):
            raise RuntimeError(f"{path} was built with other graph settings")
        if str(f["alignn_version"]) != alignn.__version__:
            print(
                f"  WARNING: {path} was built with alignn {f['alignn_version']}, running "
                f"{alignn.__version__}; "
                f"delete it if the graph builder changed"
            )
        z, ei, r, st = f["z"], f["edge_index"], f["r"], f["stats"]
        npt, ept = f["node_ptr"], f["edge_ptr"]
        ids = [str(m) for m in f["mat_index"]]
        hashes = dict(zip(ids, (str(h) for h in f["struct_hash"]), strict=True))
    entries = {
        m: (
            z[npt[i] : npt[i + 1]],
            ei[:, ept[i] : ept[i + 1]],
            r[ept[i] : ept[i + 1]],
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


def get_graphs(ids, structs, gcfg, cache_file, num_workers, lock_timeout_h):
    """Graphs for `ids` (structure strings `structs`), from/into the dataset cache.
    Raises RuntimeError if a cached mat_index has a different structure hash."""
    if cache_file is None:
        return build_graphs(ids, structs, gcfg, num_workers)
    hashes = struct_hashes(ids, structs, num_workers)

    def check(cached_hashes):
        bad = [m for m in ids if m in cached_hashes and cached_hashes[m] != hashes[m]]
        if bad:
            raise RuntimeError(
                f"{len(bad)} structures differ from cache {cache_file} "
                f"(e.g. {bad[:3]}); delete it if the input data changed"
            )
        return [i for i, m in enumerate(ids) if m not in cached_hashes]

    entries, cached = load_cache(cache_file, gcfg)
    missing = check(cached)
    if missing:
        with CacheLock(cache_file, lock_timeout_h):
            entries, cached = load_cache(cache_file, gcfg)  # may have been filled meanwhile
            missing = check(cached)
            if missing:
                print(f"  cache {cache_file}: {len(entries)} cached, building {len(missing)}")
                entries.update(
                    build_graphs(
                        [ids[i] for i in missing], [structs[i] for i in missing], gcfg, num_workers
                    )
                )
                cached.update(hashes)
                save_cache(cache_file, entries, cached, gcfg)
                print(f"  cache saved: {len(entries)} graphs")
    else:
        print(f"  all {len(ids)} graphs loaded from cache {cache_file}")
    return {m: entries[m] for m in ids}


class GraphSet(torch.utils.data.Dataset):
    """One split set as flat arrays (cheap to share with forked DataLoader workers)."""

    def __init__(self, ids, graphs, y):
        self.ids = list(ids)
        zs, eis, rs, st = zip(*(graphs[m] for m in self.ids), strict=True)
        self.z = np.concatenate(zs).astype(np.int64)
        self.node_ptr = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
        self.ei = np.concatenate(eis, axis=1).astype(np.int64)
        self.r = np.concatenate(rs).astype(np.float32)
        self.edge_ptr = np.concatenate([[0], np.cumsum([r.shape[0] for r in rs])])
        self.stats = np.array(st, dtype=np.int64).reshape(-1, 2)
        self.y = np.asarray(y, dtype=np.float64)  # exact y_true in the outputs; cast for training

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return i

    def n_atoms(self, i):
        return int(self.node_ptr[i + 1] - self.node_ptr[i])

    def stats_summary(self):
        atoms = int(self.node_ptr[-1])
        return {
            "n_graphs": len(self),
            "mean_atoms": atoms / max(len(self), 1),
            "mean_edges_per_atom": float(self.edge_ptr[-1]) / max(atoms, 1),
            "frac_atoms_lt_k_neighbours": int(self.stats[:, 0].sum()) / max(atoms, 1),
            "frac_atoms_isolated": int(self.stats[:, 1].sum()) / max(atoms, 1),
        }


class Collate:
    """Indices -> (g, lg, idx, y) with the package's batching and line-graph construction."""

    def __init__(self, ds, feat_table, three_body_cutoff):
        self.ds, self.feat, self.tbc = ds, feat_table, three_body_cutoff

    def __call__(self, idx):
        ds, gs = self.ds, []
        for i in idx:
            n0, n1, e0, e1 = ds.node_ptr[i], ds.node_ptr[i + 1], ds.edge_ptr[i], ds.edge_ptr[i + 1]
            z = torch.from_numpy(ds.z[n0:n1])
            ei = torch.from_numpy(ds.ei[:, e0:e1])
            gs.append(
                TorchGraph(
                    num_nodes=int(n1 - n0),
                    src=ei[0],
                    dst=ei[1],
                    ndata={"atom_features": self.feat[z], "Z": z},
                    edata={"r": torch.from_numpy(ds.r[e0:e1])},
                )
            )
        g = batch_torch_graphs(gs)
        r = g.edata["r"]
        # Same as build_pure_torch_graph; on the batched graph (edges never cross graphs).
        allowed = r.norm(dim=1) <= self.tbc if self.tbc is not None else None
        lg_src, lg_dst = _line_graph_edges(g.src, g.dst, g.num_nodes, allowed=allowed)
        lg = TorchGraph(num_nodes=g.num_edges, src=lg_src, dst=lg_dst, ndata={"r": r}, edata={})
        return g, lg, torch.as_tensor(np.asarray(idx)), torch.from_numpy(ds.y[np.asarray(idx)])


def cgcnn_table():
    """(101, 92) CGCNN feature table from jarvis (as atom_features='cgcnn'), Z = 1..100
    (jarvis substitutes Z = 103's features above Fm, so heavier elements are rejected)."""
    from jarvis.core.specie import get_node_attributes
    from pymatgen.core import Element

    feats = {
        z: np.asarray(get_node_attributes(Element.from_Z(z).symbol, atom_features="cgcnn"), float)
        for z in range(1, 101)
    }
    table = np.zeros((101, len(feats[1])), dtype=np.float32)
    for z, v in feats.items():
        table[z] = v
    return torch.from_numpy(table), set(feats)


def load_split(args, gcfg):
    """Read train/val/test CSVs and get graphs via the cache.

    Returns ({set: GraphSet}, target_col, {set: DataFrame}).
    """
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
        cache_file = cache_path_for(args.cache_dir, paths.values(), gcfg)
    graphs = get_graphs(ids, structs, gcfg, cache_file, args.num_workers, args.lock_timeout_h)
    sets = {
        name: GraphSet([str(m) for m in f["mat_index"]], graphs, f[target_col].astype(float))
        for name, f in frames.items()
    }
    return sets, target_col, frames


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def to_device(g, lg, device):
    return g.to(device), lg.to(device)


def predict(model, g, lg):
    return model((g, lg, None))["out"].reshape(-1)


def train_one_epoch(model, loader, optimizer, scheduler, device, loss_fn, y_mean, y_std):
    model.train()
    total, n = 0.0, 0
    for g, lg, _, y in loader:
        g, lg = to_device(g, lg, device)
        y = ((y - y_mean) / y_std).float().to(device)
        optimizer.zero_grad()
        loss = loss_fn(predict(model, g, lg), y)
        loss.backward()
        optimizer.step()
        scheduler.step()  # OneCycle: per batch
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, y_mean, y_std):
    """(y_true, y_pred, n_atoms, mat_index) in original units, in loader order."""
    model.eval()
    ds = loader.dataset
    ys, ps, idx = [], [], []
    for g, lg, i, y in loader:
        g, lg = to_device(g, lg, device)
        ps.append(predict(model, g, lg).cpu().numpy() * y_std + y_mean)
        ys.append(y.numpy())
        idx.append(i.numpy())
    idx = np.concatenate(idx)
    return (
        np.concatenate(ys).astype(float),
        np.concatenate(ps).astype(float),
        np.array([ds.n_atoms(i) for i in idx]),
        [ds.ids[i] for i in idx],
    )


def compute_metrics(y_true, y_pred, label):
    m = {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "n": len(y_true),
    }
    print(f"  {label:5s}: R2={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  (n={m['n']})")
    return m


def verify_graphs(args, sets, frames, model, collate_for, n):
    """Cached graph + per-batch line graph == package build_pure_torch_graph (cgcnn features,
    same three-body cutoff), and batched model outputs == single-structure outputs."""
    ds, f = sets["train"], frames["train"]
    n = min(n, len(ds))
    worst = 0.0
    for i in range(n):
        atoms = to_jarvis(f["structure"].iloc[i])
        g_ref, lg_ref = build_pure_torch_graph(
            atoms=atoms,
            two_body_cutoff=args.cutoff,
            three_body_cutoff=args.three_body_cutoff,
            max_neighbors=args.max_neighbors,
            atom_features="cgcnn",
            use_matscipy_topology=USE_MATSCIPY,
        )
        g, lg, _, _ = collate_for(ds)([i])
        same_topology = (
            torch.equal(g.src, g_ref.src)
            and torch.equal(g.dst, g_ref.dst)
            and torch.equal(lg.src, lg_ref.src)
            and torch.equal(lg.dst, lg_ref.dst)
        )
        if not same_topology:
            raise RuntimeError(f"{ds.ids[i]}: graph/line graph differs from build_pure_torch_graph")
        d_feat = (g.ndata["atom_features"] - g_ref.ndata["atom_features"]).abs().max().item()
        d_r = (g.edata["r"] - g_ref.edata["r"]).abs().max().item() if g.num_edges else 0.0
        worst = max(worst, d_feat, d_r)
    print(
        f"  {n} graphs: topology identical to build_pure_torch_graph; max |feature/r diff| = "
        f"{worst:.2e}"
    )
    if worst > 1e-4:
        raise RuntimeError("cached graphs deviate from the package builder")
    model.eval()
    with torch.no_grad():
        g, lg, _, _ = collate_for(ds)(list(range(n)))
        batched = predict(model, g, lg)
        single = torch.cat([predict(model, *collate_for(ds)([i])[:2]) for i in range(n)])
    d = (batched - single).abs().max().item()
    print(f"  model: max |batched - single| = {d:.2e} over {n} structures")
    if d > 1e-4:
        raise RuntimeError("batched and single-structure predictions differ")
    print("  graphs and batching match the alignn package.")


def report_timing(args, t_graphs, t_train, t_val, sets):
    """Project the full run's wall time from a --time_test run and write timing.json."""
    per_train = float(np.mean(t_train[1:] or t_train))  # epoch 1 includes CUDA warm-up
    per_val = float(np.mean(t_val[1:] or t_val))
    n_all = sum(len(v) for v in sets.values())
    final_eval = per_val * n_all / max(len(sets["val"]), 1)
    total = args.epochs * (per_train + per_val) + final_eval
    out = {
        "epochs_timed": len(t_train),
        "train_epoch_s": per_train,
        "val_eval_s": per_val,
        "graph_build_or_load_s": t_graphs,
        "projected_epochs": args.epochs,
        "projected_training_h": total / 3600,
        "projected_h_without_cache": (total + t_graphs) / 3600,
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    with open(os.path.join(args.out_dir, "timing.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"\nTiming test ({len(t_train)} epochs): {per_train:.1f} s/epoch train, {per_val:.1f} s "
        "per val pass, "
        f"graphs {t_graphs:.0f} s.\nProjected for {args.epochs} epochs: {total / 3600:.2f} h; "
        f"add {t_graphs / 3600:.2f} h if graphs are not cached yet.\n"
        f"Wrote {os.path.join(args.out_dir, 'timing.json')} (no metrics.json, run not marked done)."
    )


def main():
    args = parse_args()
    if args.three_body_cutoff is None:
        args.three_body_cutoff = args.cutoff
    # SLURM sends SIGTERM on scancel/timeout; exiting via SystemExit releases a held cache lock.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"Device: {device} | seed={args.seed} | torch {torch.__version__} | alignn "
        f"{alignn.__version__} | "
        f"workers={args.num_workers}"
    )
    t0 = time.time()

    gcfg = (args.cutoff, args.max_neighbors)
    sets, target_col, frames = load_split(args, gcfg)
    t_graphs = time.time() - t0
    gstats = {k: v.stats_summary() for k, v in sets.items()}
    for k, v in gstats.items():
        print(
            f"  {k}: {v['n_graphs']} graphs, {v['mean_atoms']:.1f} atoms/graph, "
            f"{v['mean_edges_per_atom']:.2f} edges/atom, <{args.max_neighbors} neighbours within "
            f"{args.cutoff:g} A: {100 * v['frac_atoms_lt_k_neighbours']:.2f}% of atoms, "
            f"isolated {100 * v['frac_atoms_isolated']:.2f}%"
        )
    print(f"Graphs ready in {t_graphs:.0f}s")
    if args.build_cache_only:
        return

    feat_table, known_z = cgcnn_table()
    all_z = set(np.unique(np.concatenate([v.z for v in sets.values()])).tolist())
    if all_z - known_z:
        raise ValueError(f"elements without CGCNN features: Z={sorted(all_z - known_z)}")

    y_tr = sets["train"].y.astype(float)
    if args.standardize:
        y_mean, y_std = float(y_tr.mean()), float(y_tr.std(ddof=1))
        if not np.isfinite(y_std) or y_std < 1e-8:
            y_std = 1.0
    else:
        y_mean, y_std = 0.0, 1.0
    print(
        f"Target '{target_col}': train mean={y_tr.mean():.4f} std={y_tr.std(ddof=1):.4f} "
        f"({'standardized' if args.standardize else 'raw, as Matbench ALIGNN'})"
    )

    def collate_for(ds):
        return Collate(ds, feat_table, args.three_body_cutoff)

    n_loader_workers = max(0, min(args.num_workers - 1, 6))
    gen = torch.Generator().manual_seed(args.seed)
    # Collation (feature lookup + line graph) runs in worker processes; the train and val loaders
    # are used every epoch, so their workers persist.
    loader_kw = dict(batch_size=args.batch_size, num_workers=n_loader_workers)
    train_loader = DataLoader(
        sets["train"],
        shuffle=True,
        generator=gen,
        collate_fn=collate_for(sets["train"]),
        persistent_workers=n_loader_workers > 0,
        **loader_kw,
    )
    eval_loaders = {
        k: DataLoader(
            v,
            shuffle=False,
            collate_fn=collate_for(v),
            persistent_workers=k == "val" and n_loader_workers > 0,
            **loader_kw,
        )
        for k, v in sets.items()
    }

    mcfg = ALIGNNAtomWisePureConfig(
        name="alignn_atomwise_pure",
        alignn_layers=args.alignn_layers,
        gcn_layers=args.gcn_layers,
        atom_input_features=int(feat_table.shape[1]),
        edge_input_features=args.edge_input_features,
        triplet_input_features=args.triplet_input_features,
        embedding_features=args.embedding_features,
        hidden_features=args.hidden_features,
        output_features=1,
        # scalar property: no forces/stress, energy scaling, short-bond penalty or ZBL
        calculate_gradient=False,
        gradwise_weight=0.0,
        stresswise_weight=0.0,
        atomwise_weight=0.0,
        energy_mult_natoms=False,
        use_penalty=False,
        use_zbl=False,
        three_body_cutoff=args.three_body_cutoff,
        lg_on_fly=True,
    )
    model = ALIGNNAtomWisePure(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ALIGNN 2.0 (ALIGNNAtomWisePure): {n_params:,} parameters")
    if args.verify_graphs:
        verify_graphs(args, sets, frames, model.cpu(), collate_for, args.verify_graphs)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    optimizer = torch.optim.AdamW(group_decay(model), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
    )
    loss_fn = F.mse_loss if args.loss == "mse" else F.l1_loss

    last_ckpt = os.path.join(args.out_dir, "last.pt")
    best, best_epoch, start, history, best_state = float("inf"), 0, 1, [], None
    if os.path.exists(last_ckpt) and not args.no_resume and not args.time_test:
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        best, best_epoch, history, best_state = (
            ck["best"],
            ck["best_epoch"],
            ck["history"],
            ck["best_state"],
        )
        start = args.epochs + 1 if ck.get("done") else ck["epoch"] + 1
        gen.set_state(ck["gen_state"])
        torch.set_rng_state(ck["torch_rng"])
        print(
            f"Resumed from {last_ckpt} after epoch {ck['epoch']} (best val MAE {best:.4f} @ "
            f"{best_epoch}"
            f"{'; training finished' if ck.get('done') else ''})"
        )

    t_train, t_val = [], []
    for epoch in range(start, args.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        te = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, loss_fn, y_mean, y_std
        )
        t_train.append(time.time() - te)
        te = time.time()
        yv, pv, _, _ = evaluate(model, eval_loaders["val"], device, y_mean, y_std)
        val_mae = float(mean_absolute_error(yv, pv))
        t_val.append(time.time() - te)
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            if args.select == "best_val":
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(
            {
                "epoch": epoch,
                f"train_{args.loss}{'_norm' if args.standardize else ''}": train_loss,
                "val_mae": val_mae,
                "lr": lr_now,
            }
        )
        if epoch == start or epoch % 10 == 0 or args.time_test:
            print(
                f"  [epoch {epoch:04d}] train_{args.loss}={train_loss:.4g} val_MAE={val_mae:.4f} "
                f"best={best:.4f}@{best_epoch} lr={lr_now:.1e} ({t_train[-1]:.1f}s)",
                flush=True,
            )
        if args.time_test and len(t_train) >= args.time_test:
            report_timing(args, t_graphs, t_train, t_val, sets)
            return
        if not args.time_test and (epoch % args.ckpt_every == 0 or epoch == args.epochs):
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best": best,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "history": history,
                    "gen_state": gen.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "done": epoch == args.epochs,
                },
                last_ckpt + ".tmp",
            )
            os.replace(last_ckpt + ".tmp", last_ckpt)

    if args.select == "best_val":
        if (
            best_state is None
        ):  # e.g. resumed from a --select final checkpoint, or val MAE always NaN
            raise RuntimeError(
                "--select best_val: no best-validation state saved; rerun with --no_resume"
            )
        model.load_state_dict(best_state)
        model_epoch, label = (
            best_epoch,
            f"best-validation checkpoint (epoch {best_epoch}, val MAE {best:.4f})",
        )
    else:
        model_epoch, label = (
            len(history),
            f"final-epoch model (epoch {len(history)}; best val MAE {best:.4f} @ {best_epoch})",
        )
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        os.path.join(args.out_dir, "model.pt"),
    )
    with open(os.path.join(args.out_dir, "model_config.json"), "w") as f:
        json.dump(mcfg.model_dump() if hasattr(mcfg, "model_dump") else mcfg.dict(), f, indent=2)
    print(f"\n{label}:")
    results = {}
    for name in ("train", "val", "test"):
        yt, yp, na, ids = evaluate(model, eval_loaders[name], device, y_mean, y_std)
        results[name] = compute_metrics(yt, yp, name)
        pd.DataFrame({"mat_index": ids, "n_atoms": na, "y_true": yt, "y_pred": yp}).to_csv(
            os.path.join(args.out_dir, f"preds_{name}.csv"), index=False
        )
    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)

    elapsed = time.time() - t0
    metrics = {
        **results,
        "target": target_col,
        "model": "alignn2",
        "implementation": "alignn package ALIGNNAtomWisePure (pure torch, ALIGNN 2.0)",
        "seed": args.seed,
        "standardized": args.standardize,
        "y_mean": y_mean,
        "y_std": y_std,
        "cutoff": args.cutoff,
        "max_neighbors": args.max_neighbors,
        "neighbor_strategy": "pure_torch kNN",
        "three_body_cutoff": args.three_body_cutoff,
        "atom_features": "cgcnn",
        "alignn_layers": args.alignn_layers,
        "gcn_layers": args.gcn_layers,
        "hidden_features": args.hidden_features,
        "embedding_features": args.embedding_features,
        "edge_input_features": args.edge_input_features,
        "triplet_input_features": args.triplet_input_features,
        "optimizer": "AdamW (group_decay)",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "OneCycleLR pct_start 0.3, per batch",
        "loss": args.loss.upper(),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "select": args.select,
        "model_epoch": model_epoch,
        "best_val_mae": best,
        "best_val_epoch": best_epoch,
        "epochs_run": len(history),
        "n_params": int(n_params),
        "graph_stats": gstats,
        "elapsed_seconds_last_job": round(elapsed, 1),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "host": platform.node(),
        "torch": torch.__version__,
        "alignn": alignn.__version__,
        "train_csv": os.path.abspath(args.train_csv),
        "val_csv": os.path.abspath(args.val_csv),
        "test_csv": os.path.abspath(args.test_csv),
    }
    # Written last: its presence marks the run as complete for the submit script.
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    if os.path.exists(last_ckpt):
        os.remove(last_ckpt)
    print(f"\nSaved to {args.out_dir} ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
