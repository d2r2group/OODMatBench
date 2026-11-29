#!/usr/bin/env python3
"""
CGCNN (Xie & Grossman, PRL 120, 145301, 2018) in PyTorch Geometric on MatFold OOD splits.

Design:
  - Structures come straight from the split CSV's `structure` column (pymatgen dict);
    no CIF intermediates.
  - Graphs are cached once per dataset folder (keyed by mat_index, checked by a hash of species,
    lattice and fractional coordinates) and shared by all splits and seeds; a lock file lets one
    job build while others wait. `--build_cache_only` builds the cache in a CPU job.
  - Same layers and parameter names as the original `cgcnn/model.py` (`--verify_original`
    checks this numerically against that code).
  - Defaults are the Matbench `CGCNN v2019` settings (Dunn et al., npj Comput. Mater. 6, 138
    (2020), Methods + SI Table S3.1; the architecture matches the state-dict shapes stored in
    matbench_v0.1_cgcnnv2019/results.json.gz, 96,641 parameters):
      graph   12 nearest neighbours within 8 A, Gaussian expansion 0..8 A, step 0.2 (41 bins);
              atoms with fewer than 12 neighbours are padded as in the original (index 0, d = 9 A)
      model   92-d atom_init.json features -> 64, 4 conv layers, hidden 32, 1 hidden layer,
              mean pool
      train   MSE on standardized y, SGD lr 0.02 momentum 0.9, no weight decay,
              lr x0.1 at epoch 800, batch 128, 1000 epochs, val MAE every epoch, best-val
              checkpoint, early stop after 500 epochs without improvement. Same settings for
              every task.
    Deviations: y is standardized with the full training set (original: 500 random samples);
    neighbours tied at the 12th distance may be picked differently (pymatgen version/ordering);
    the training loader drops a final batch of a single structure (BatchNorm cannot train on one
    sample; log_gvrh/pointgroup has such a batch).
  - Writes preds_{train,val,test}.csv (mat_index, n_atoms, y_true, y_pred) from the best-val
    checkpoint, metrics.json (written last = run complete), history.csv and best_model.pt.
  - Resumable: last.pt is saved every --ckpt_every epochs and picked up by a restarted job
    (straight to the final evaluation if training had finished); --time_test neither reads nor
    writes it.
  - Any structure that fails to parse aborts the run (no silent row drops).

Usage:
  python train_cgcnn.py \
    --train_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.train.csv \
    --val_csv $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.validation.csv \
    --test_csv  $OOD_DIR/kvrh/validated/mf.index-val_index-test_0.7-0.1-0.2.test.csv \
    --out_dir   results/cgcnn/kvrh/index/seed17 --seed 17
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
import torch.nn.functional as F
import torch_geometric
from pymatgen.core import Structure
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn, optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter

NON_TARGET_COLS = {"mat_index", "structure", "composition"}
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="CGCNN (PyG) regression on OOD splits")
    p.add_argument("--train_csv", required=True)
    p.add_argument(
        "--val_csv", required=True, help="Validation CSV (model selection + predictions)"
    )
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_dir", required=True)
    # Graph (original CGCNNData defaults)
    p.add_argument("--radius", type=float, default=8.0, help="Neighbour search radius in A")
    p.add_argument("--max_num_nbr", type=int, default=12, help="Nearest neighbours kept per atom")
    p.add_argument("--dmin", type=float, default=0.0, help="First Gaussian centre in A")
    p.add_argument("--step", type=float, default=0.2, help="Gaussian spacing and width in A")
    p.add_argument(
        "--no_pad",
        action="store_true",
        help="Do not pad atoms with < max_num_nbr neighbours "
        "(original pads with index 0, d = radius + 1)",
    )
    p.add_argument(
        "--atom_init",
        default=os.path.join(SCRIPT_DIR, "atom_init.json"),
        help="Element embedding file of the original repo (92 features, Z = 1..100)",
    )
    # Model (Matbench CGCNN v2019)
    p.add_argument("--atom_fea_len", type=int, default=64)
    p.add_argument("--n_conv", type=int, default=4)
    p.add_argument("--h_fea_len", type=int, default=32)
    p.add_argument("--n_h", type=int, default=1)
    # Training (Matbench CGCNN v2019)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--lr_milestones", type=int, nargs="+", default=[800])
    p.add_argument("--lr_gamma", type=float, default=0.1)
    p.add_argument(
        "--patience",
        type=int,
        default=500,
        help="Stop after this many epochs without val-MAE improvement; 0 = never",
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
        default="cache/graphs_cgcnn",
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
        "--ckpt_every", type=int, default=10, help="Save last.pt for resuming every N epochs"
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
        "--verify_original",
        metavar="CGCNN_REPO",
        help="Check this model against the original cgcnn/model.py in CGCNN_REPO on the "
        "first training batch (same weights) and exit",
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
# Crystal graph construction (as cgcnn/data.py CIFData.__getitem__)
# ---------------------------------------------------------------------------
def crystal_edges(struct, radius, max_nbrs, pad):
    """Directed edges (neighbour -> centre), the `max_nbrs` nearest periodic neighbours within
    `radius` per centre atom (periodic self-images included, zero distance excluded). If `pad`,
    centres with fewer neighbours get edges from atom 0 at distance radius + 1, as the original.
    Edges are ordered by centre, then distance."""
    centre, nbr, _, dist = struct.get_neighbor_list(r=radius)
    n_sites = len(struct)
    order = np.lexsort((dist, centre))
    centre, nbr, dist = centre[order], nbr[order], dist[order]
    rank = np.arange(len(centre)) - np.searchsorted(centre, centre, side="left")
    keep = rank < max_nbrs
    centre, nbr, dist = centre[keep], nbr[keep], dist[keep]
    n_found = np.bincount(centre, minlength=n_sites)
    if pad and (n_found < max_nbrs).any():
        n_pad = max_nbrs - n_found
        pc = np.repeat(np.arange(n_sites), n_pad)
        centre = np.concatenate([centre, pc])
        nbr = np.concatenate([nbr, np.zeros_like(pc)])
        dist = np.concatenate([dist, np.full(len(pc), radius + 1.0)])
        order = np.argsort(centre, kind="stable")  # padding after real neighbours, as original
        centre, nbr, dist = centre[order], nbr[order], dist[order]
    # PyG flow is source_to_target: row 0 = neighbour (message source), row 1 = centre.
    edge_index = np.vstack([nbr, centre]).astype(np.int32)
    stats = (int((n_found < max_nbrs).sum()), int((n_found == 0).sum()))
    return edge_index, dist.astype(np.float32), stats


def _build_one(task):
    """Worker: structure string -> (z, edge_index[int32], edge_dist, stats)."""
    mat_index, struct_str, radius, max_nbrs, pad = task
    try:
        struct = Structure.from_dict(ast.literal_eval(struct_str))
        z = np.array([site.specie.Z for site in struct], dtype=np.int16)
        ei, d, stats = crystal_edges(struct, radius, max_nbrs, pad)
        return z, ei, d, stats
    except Exception as e:
        raise RuntimeError(f"mat_index={mat_index} failed: {e}") from e


def build_graphs(ids, structs, gcfg, num_workers):
    """Build crystal graphs; returns {mat_index: (z, edge_index, edge_dist, stats)}."""
    tasks = ((m, s, *gcfg) for m, s in zip(ids, structs, strict=True))
    t0 = time.time()
    if num_workers > 1:
        # Workers get the default SIGTERM action (main process converts SIGTERM to SystemExit).
        with Pool(
            num_workers, initializer=signal.signal, initargs=(signal.SIGTERM, signal.SIG_DFL)
        ) as pool:
            out = list(pool.imap(_build_one, tasks, chunksize=64))
    else:
        out = [_build_one(t) for t in tasks]
    print(f"  built {len(out)} crystal graphs in {time.time() - t0:.0f}s ({num_workers} workers)")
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
# Dataset-level graph cache (same scheme as hpc/SchNet/scripts/train_schnet_pbc.py)
# ---------------------------------------------------------------------------
# One .npz per (dataset folder, graph settings), keyed by mat_index, shared by all splits and
# seeds of that dataset. Each entry stores struct_hash() of its structure; a mismatch for the
# same mat_index aborts the run instead of silently using a stale graph.
def cache_path_for(cache_dir, csv_paths, gcfg):
    radius, max_nbrs, pad = gcfg
    dirs = sorted({os.path.dirname(os.path.abspath(p)) for p in csv_paths})
    # "canon1": new file names for caches with the canonical struct_hash; older ones are ignored.
    key = hashlib.sha1(("canon1|" + "|".join(dirs)).encode()).hexdigest()[:10]
    return os.path.join(
        cache_dir, f"graphs.{key}.r{radius:g}.k{max_nbrs}.{'pad' if pad else 'nopad'}.npz"
    )


def save_cache(path, entries, hashes, gcfg):
    ids = list(entries)
    zs, eis, ds, stats = zip(*(entries[m] for m in ids), strict=True)
    node_ptr = np.concatenate([[0], np.cumsum([len(z) for z in zs])])
    edge_ptr = np.concatenate([[0], np.cumsum([d.shape[0] for d in ds])])
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(
        tmp,
        mat_index=np.array(ids),
        struct_hash=np.array([hashes[m] for m in ids]),
        z=np.concatenate(zs),
        node_ptr=node_ptr,
        edge_index=np.concatenate(eis, axis=1),
        edge_dist=np.concatenate(ds),
        edge_ptr=edge_ptr,
        stats=np.array(stats, dtype=np.int32).reshape(-1, 2),
        gcfg=np.array(gcfg, dtype=float),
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
        z, ei, d, st = f["z"], f["edge_index"], f["edge_dist"], f["stats"]
        npt, ept = f["node_ptr"], f["edge_ptr"]
        ids = [str(m) for m in f["mat_index"]]
        hashes = dict(zip(ids, (str(h) for h in f["struct_hash"]), strict=True))
    entries = {
        m: (
            z[npt[i] : npt[i + 1]],
            ei[:, ept[i] : ept[i + 1]],
            d[ept[i] : ept[i + 1]],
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


def to_data(mat_index, entry, y):
    z, ei, d, (n_short, n_iso) = entry
    return Data(
        z=torch.from_numpy(z.astype(np.int64)),
        edge_index=torch.from_numpy(ei.astype(np.int64)),
        edge_dist=torch.from_numpy(np.array(d)),
        y=torch.tensor([y], dtype=torch.float),
        natoms=torch.tensor([len(z)], dtype=torch.long),
        n_short=torch.tensor([int(n_short)], dtype=torch.long),
        n_isolated=torch.tensor([int(n_iso)], dtype=torch.long),
        mat_index=mat_index,
        num_nodes=len(z),
    )


def load_split(args, gcfg):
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
        cache_file = cache_path_for(args.cache_dir, paths.values(), gcfg)
    graphs = get_graphs(ids, structs, gcfg, cache_file, args.num_workers, args.lock_timeout_h)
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
    return {
        "n_graphs": len(graphs),
        "mean_atoms": atoms / max(len(graphs), 1),
        "frac_atoms_padded": sum(int(g.n_short) for g in graphs) / max(atoms, 1),
        "frac_atoms_isolated": sum(int(g.n_isolated) for g in graphs) / max(atoms, 1),
    }


# ---------------------------------------------------------------------------
# Model (layer and parameter names as in the original cgcnn/model.py)
# ---------------------------------------------------------------------------
class ConvLayer(nn.Module):
    """Original CGCNN convolution: z_ij = [v_i, v_j, u_ij]; BatchNorm over edges;
    v_i' = softplus(v_i + BN(sum_j sigmoid(z W_f) * softplus(z W_s)))."""

    def __init__(self, atom_fea_len, nbr_fea_len):
        super().__init__()
        self.atom_fea_len = atom_fea_len
        self.fc_full = nn.Linear(2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len)
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)

    def forward(self, x, edge_index, edge_fea):
        src, dst = edge_index
        gated = self.bn1(self.fc_full(torch.cat([x[dst], x[src], edge_fea], dim=1)))
        nbr_filter, nbr_core = gated.chunk(2, dim=1)
        msg = torch.sigmoid(nbr_filter) * F.softplus(nbr_core)
        summed = scatter(msg, dst, dim=0, dim_size=x.size(0), reduce="sum")
        return F.softplus(x + self.bn2(summed))


class CGCNN(nn.Module):
    def __init__(
        self,
        atom_table,
        radius=8.0,
        dmin=0.0,
        step=0.2,
        atom_fea_len=64,
        n_conv=4,
        h_fea_len=32,
        n_h=1,
    ):
        super().__init__()
        # Lookup tables are non-persistent so the state dict matches the original model.
        self.register_buffer("atom_table", atom_table, persistent=False)
        centres = torch.tensor(
            np.arange(dmin, radius + step, step), dtype=torch.float
        )  # as GaussianDistance
        self.register_buffer("gauss_centres", centres, persistent=False)
        self.gauss_var = step
        self.embedding = nn.Linear(atom_table.shape[1], atom_fea_len)
        self.convs = nn.ModuleList([ConvLayer(atom_fea_len, len(centres)) for _ in range(n_conv)])
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        if n_h > 1:
            self.fcs = nn.ModuleList([nn.Linear(h_fea_len, h_fea_len) for _ in range(n_h - 1)])
        self.fc_out = nn.Linear(h_fea_len, 1)

    def edge_features(self, dist):
        return torch.exp(-((dist[:, None] - self.gauss_centres) ** 2) / self.gauss_var**2)

    def forward(self, z, edge_index, edge_dist, batch, num_graphs):
        x = self.embedding(self.atom_table[z])
        edge_fea = self.edge_features(edge_dist)
        for conv in self.convs:
            x = conv(x, edge_index, edge_fea)
        crys = global_mean_pool(x, batch, num_graphs)
        crys = F.softplus(self.conv_to_fc(F.softplus(crys)))
        for fc in getattr(self, "fcs", []):
            crys = F.softplus(fc(crys))
        return self.fc_out(crys).reshape(-1)


def load_atom_table(path):
    with open(path) as f:
        emb = {int(k): v for k, v in json.load(f).items()}
    table = torch.zeros(max(emb) + 1, len(next(iter(emb.values()))))
    for k, v in emb.items():
        table[k] = torch.tensor(v, dtype=torch.float)
    return table, set(emb)


def forward(model, batch):
    return model(batch.z, batch.edge_index, batch.edge_dist, batch.batch, batch.num_graphs)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = F.mse_loss(forward(model, batch), batch.y.reshape(-1))
        loss.backward()
        optimizer.step()
        total += loss.item() * batch.num_graphs
        n += batch.num_graphs
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, y_mean, y_std):
    """(y_true, y_pred, n_atoms, mat_index) in original units, in loader order."""
    model.eval()
    ys, ps, ns, ids = [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        ps.append(forward(model, batch).cpu().numpy() * y_std + y_mean)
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


def verify_original(model, batch, repo):
    """Compare with the original cgcnn/model.py (same weights, same neighbour lists) in eval
    and train mode. Requires every atom to have exactly max_num_nbr edges (padding on)."""
    sys.path.insert(0, os.path.abspath(repo))
    from cgcnn.model import CrystalGraphConvNet

    counts = torch.bincount(batch.edge_index[1], minlength=batch.num_nodes)
    if not (counts == counts[0]).all():
        raise RuntimeError(
            "--verify_original needs a fixed neighbour count per atom (do not use --no_pad)"
        )
    m_nbr = int(counts[0])
    order = torch.argsort(batch.edge_index[1], stable=True)
    nbr_idx = batch.edge_index[0][order].reshape(-1, m_nbr)
    nbr_fea = model.edge_features(batch.edge_dist[order]).reshape(
        -1, m_nbr, len(model.gauss_centres)
    )
    atom_fea = model.atom_table[batch.z]
    crystal_atom_idx = [
        torch.nonzero(batch.batch == i).reshape(-1) for i in range(batch.num_graphs)
    ]
    a = model.convs[0].atom_fea_len
    orig = CrystalGraphConvNet(
        atom_fea.shape[1],
        nbr_fea.shape[2],
        atom_fea_len=a,
        n_conv=len(model.convs),
        h_fea_len=model.conv_to_fc.out_features,
        n_h=1 + len(getattr(model, "fcs", [])),
    )
    missing = orig.load_state_dict(model.state_dict(), strict=True)
    print(f"  original model loaded our state dict (strict): {missing}")
    for mode in ("eval", "train"):
        for m in (model, orig):
            getattr(m, mode)()
        with torch.no_grad():
            ours = forward(model, batch)
            theirs = orig(atom_fea, nbr_fea, nbr_idx, crystal_atom_idx).reshape(-1)
        d = (ours - theirs).abs().max().item()
        print(f"  {mode:5s} mode: max |ours - original| = {d:.2e} over {batch.num_graphs} crystals")
        if d > 1e-4:
            raise RuntimeError("PyG CGCNN deviates from the original implementation")
    print("  PyG CGCNN matches the original implementation.")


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
        f"graphs {t_graphs:.0f} s.\nProjected for {args.epochs} epochs: {total / 3600:.2f} h "
        "(upper bound: "
        f"early stopping may end sooner); add {t_graphs / 3600:.2f} h if graphs are not cached "
        "yet.\n"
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

    gcfg = (args.radius, args.max_num_nbr, not args.no_pad)
    sets, target_col = load_split(args, gcfg)
    t_graphs = time.time() - t0
    gstats = {k: graph_stats(v) for k, v in sets.items()}
    for k, v in gstats.items():
        print(
            f"  {k}: {v['n_graphs']} graphs, {v['mean_atoms']:.1f} atoms/graph, "
            f"<{args.max_num_nbr} neighbours: {100 * v['frac_atoms_padded']:.2f}% of atoms, "
            f"isolated {100 * v['frac_atoms_isolated']:.2f}%"
        )
    print(f"Graphs ready in {t_graphs:.0f}s")
    if args.build_cache_only:
        return

    atom_table, known_z = load_atom_table(args.atom_init)
    all_z = set(torch.cat([g.z for v in sets.values() for g in v]).unique().tolist())
    if all_z - known_z:
        raise ValueError(f"elements without atom_init features: Z={sorted(all_z - known_z)}")

    y_tr = np.array([float(g.y) for g in sets["train"]])
    y_mean, y_std = (
        float(y_tr.mean()),
        float(y_tr.std(ddof=1)),
    )  # torch.std is unbiased, as Normalizer
    if not np.isfinite(y_std) or y_std < 1e-8:
        y_std = 1.0
    for graphs in sets.values():
        for g in graphs:
            g.y = (g.y - y_mean) / y_std
    print(f"Target '{target_col}': train mean={y_mean:.4f} std={y_std:.4f} (standardized)")

    gen = torch.Generator().manual_seed(args.seed)
    # BatchNorm cannot train on a final batch of one single-atom structure; drop a size-1 tail.
    drop_last = len(sets["train"]) % args.batch_size == 1
    train_loader = DataLoader(
        sets["train"], batch_size=args.batch_size, shuffle=True, generator=gen, drop_last=drop_last
    )
    eval_loaders = {
        k: DataLoader(v, batch_size=args.batch_size, shuffle=False) for k, v in sets.items()
    }

    model = CGCNN(
        atom_table,
        radius=args.radius,
        dmin=args.dmin,
        step=args.step,
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_h,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CGCNN: {n_params:,} parameters ({len(model.gauss_centres)} Gaussian bins)")
    if args.verify_original:
        verify_original(model.cpu(), next(iter(train_loader)), args.verify_original)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.lr_milestones, gamma=args.lr_gamma
    )

    last_ckpt = os.path.join(args.out_dir, "last.pt")
    best_path = os.path.join(args.out_dir, "best_model.pt")
    best, best_epoch, start, history = float("inf"), 0, 1, []
    best_state = None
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
        # Training already finished (early stop or last epoch): go straight to the final evaluation.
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
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        t_train.append(time.time() - te)
        te = time.time()
        yv, pv, _, _ = evaluate(model, eval_loaders["val"], device, y_mean, y_std)
        val_mae = float(mean_absolute_error(yv, pv))
        t_val.append(time.time() - te)
        scheduler.step()
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(
            {"epoch": epoch, "train_mse_norm": train_loss, "val_mae": val_mae, "lr": lr_now}
        )
        if epoch == start or epoch % 10 == 0 or args.time_test:
            print(
                f"  [epoch {epoch:04d}] train_MSE(norm)={train_loss:.4f} val_MAE={val_mae:.4f} "
                f"best={best:.4f}@{best_epoch} lr={lr_now:.1e} ({t_train[-1]:.1f}s)"
            )
        if args.time_test and len(t_train) >= args.time_test:
            report_timing(args, t_graphs, t_train, t_val, sets)
            return
        stop = args.patience > 0 and epoch - best_epoch >= args.patience
        if not args.time_test and (epoch % args.ckpt_every == 0 or stop or epoch == args.epochs):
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
                    "done": stop or epoch == args.epochs,
                },
                last_ckpt + ".tmp",
            )
            os.replace(last_ckpt + ".tmp", last_ckpt)
        if stop:
            print(f"  early stop at epoch {epoch} (best {best_epoch}, patience {args.patience})")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, best_path)
    print(f"\nBest-validation checkpoint (epoch {best_epoch}, val MAE {best:.4f}):")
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
        "model": "cgcnn",
        "implementation": "PyG port of txie-93/cgcnn",
        "seed": args.seed,
        "y_mean": y_mean,
        "y_std": y_std,
        "radius": args.radius,
        "max_num_nbr": args.max_num_nbr,
        "dmin": args.dmin,
        "step": args.step,
        "pad_missing_neighbours": not args.no_pad,
        "atom_fea_len": args.atom_fea_len,
        "n_conv": args.n_conv,
        "h_fea_len": args.h_fea_len,
        "n_h": args.n_h,
        "optimizer": "SGD",
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "lr_milestones": args.lr_milestones,
        "lr_gamma": args.lr_gamma,
        "loss": "MSE",
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "model_epoch": best_epoch,
        "model_val_mae": best,
        "epochs_run": len(history),
        "n_params": int(n_params),
        "graph_stats": gstats,
        "elapsed_seconds_last_job": round(elapsed, 1),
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
    if os.path.exists(last_ckpt):
        os.remove(last_ckpt)
    print(f"\nSaved to {args.out_dir} ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
