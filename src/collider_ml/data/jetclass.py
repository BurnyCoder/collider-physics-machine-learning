"""Stream the prescribed JetClass subset directly from a verified uncompressed tar.

Read truth only from the official one-hot label branches. Ignore generator-level
auxiliary fields. The physical inputs and class order follow the public reader.
https://zenodo.org/records/6619768
https://github.com/jet-universe/particle_transformer/blob/2925bdb249e8ef78560cc2b9b651eda3615da8c7/data/JetClass/JetClass_full.yaml
"""

import tarfile
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import uproot

from collider_ml.evaluation.metrics import JETCLASS_CLASSES

LABELS = tuple("label_" + name for name in JETCLASS_CLASSES)
FIELDS = (
    "part_energy",
    "part_px",
    "part_py",
    "part_pz",
    "part_charge",
    "part_isChargedHadron",
    "part_isNeutralHadron",
    "part_isPhoton",
    "part_isElectron",
    "part_isMuon",
    "part_d0val",
    "part_d0err",
    "part_dzval",
    "part_dzerr",
)


@dataclass(frozen=True)
class Layout:
    """Full file count per signal, rows on disk per file and retained prefix per file."""

    split: str
    per_class: int
    entries: int
    take: int

    @property
    def size(self):
        return len(LABELS) * self.per_class * self.take


# Each archive is a different panel. Validation takes the same prefix within every file.
PANELS = {
    "train": ("JetClass_Pythia_train_100M_part0.tar", Layout("train", 10, 100_000, 100_000)),
    "val": ("JetClass_Pythia_val_5M.tar", Layout("val", 5, 100_000, 10_000)),
    "test": ("JetClass_Pythia_test_20M.tar", Layout("test", 20, 100_000, 100_000)),
}


def group_members(archive, layout):
    """Check all event labels, including unused validation rows, independently of filenames."""
    members = [m for m in archive if m.isfile() and m.name.endswith(".root")]
    if len(members) != len(LABELS) * layout.per_class or len({m.name for m in members}) != len(
        members
    ):
        raise ValueError(f"Missing, duplicate or extra files in {layout.split}")
    groups = [[] for _ in LABELS]
    # Uproot accepts seekable binary readers, so an interrupted directory extraction
    # cannot be mistaken for a complete split. https://uproot.readthedocs.io/en/latest/uproot.reading.open.html
    for member in sorted(members, key=lambda x: x.name):
        with archive.extractfile(member) as stream, uproot.open(stream) as f:
            tree = f["tree"]
            if tree.num_entries != layout.entries or not set(
                (*LABELS, *FIELDS, "jet_nparticles")
            ) <= set(tree.keys()):
                raise ValueError(f"Unexpected ROOT schema or row count in {member.name}")
            arrays = tree.arrays(list(LABELS), library="np")
            labels = np.column_stack([arrays[name] for name in LABELS])
            category = int(labels[0].argmax())
            if not np.all(labels == np.eye(len(LABELS))[category]):
                raise ValueError(f"Invalid or mixed one-hot labels in {member.name}")
            groups[category].append(member)
    if any(len(group) != layout.per_class for group in groups):
        raise ValueError(f"Unbalanced {layout.split} source files")
    return groups


def read_batch(archive, members, first, last):
    """Gather the same entry range from one file per class and interleave classes."""
    data = []
    for member in members:
        with archive.extractfile(member) as stream, uproot.open(stream) as f:
            data.append(
                f["tree"].arrays([*FIELDS, "jet_nparticles"], entry_start=first, entry_stop=last)
            )
    # zip(*) over ROOT members is ordered by the branch-derived category above.
    # This round-robin avoids single-class prefixes in the training validation loader.
    order = np.arange((last - first) * len(LABELS)).reshape(len(LABELS), -1).T.ravel()
    batch = ak.concatenate(data, axis=0)[order]
    counts = ak.to_numpy(batch.jet_nparticles)
    if np.any(counts <= 0):
        raise ValueError("A jet has no particles")
    # Check each event boundary independently. Equal totals need not imply aligned particles.
    # https://awkward-array.org/doc/main/reference/generated/ak.num.html
    columns = []
    for name in FIELDS:
        if not np.array_equal(ak.to_numpy(ak.num(batch[name], axis=1)), counts):
            raise ValueError(f"Misaligned JetClass particles in {name}")
        values = ak.to_numpy(ak.flatten(batch[name], axis=1), allow_missing=False).astype(
            np.float32
        )
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite input in {name}")
        if name in ("part_d0val", "part_dzval"):
            np.tanh(values, out=values)
        if name in ("part_d0err", "part_dzerr"):
            np.clip(values, 0, 1, out=values)
        columns.append(values)
    return counts.astype(np.int64), np.column_stack(columns[:4]), np.column_stack(columns[4:])


def validate_cache(path: Path, layout: Layout, md5: str):
    """Reject incomplete caches and legacy files built using filename-derived labels."""
    with h5py.File(path) as src:
        sizes = np.arange(len(LABELS))
        y = src["labels"]
        offsets = src["offsets"][:]
        if (
            src.attrs.get("source_md5") != md5
            or src.attrs.get("split") != layout.split
            or tuple(src.attrs.get("classes", ())) != JETCLASS_CLASSES
            or y.shape != (layout.size,)
            or offsets.shape != (layout.size + 1,)
            or offsets[0] != 0
            or np.any(np.diff(offsets) <= 0)
            or src["p4"].shape != (offsets[-1], 4)
            or src["extra_scalars"].shape != (offsets[-1], 10)
        ):
            raise ValueError(f"Unexpected source or incomplete JetClass cache {path}")
        for start in range(0, layout.size, 100_000):
            if not np.all(y[start : start + 100_000].reshape(-1, len(LABELS)) == sizes):
                raise ValueError(f"Unbalanced JetClass rows in {path}")


def convert_archive(source: Path, dest: Path, layout: Layout, md5: str):
    """Write all expected files into a temporary cache before publishing it atomically.

    The caller checks the archive against the Zenodo MD5. No archive member is
    extracted to disk. https://docs.python.org/3/library/tarfile.html#tarfile.TarFile.extractfile
    """
    if dest.exists():
        validate_cache(dest, layout, md5)
        return dest
    if not 0 < layout.take <= layout.entries or layout.per_class < 1:
        raise ValueError("Invalid JetClass layout")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".building.h5")
    with tarfile.open(source, "r:") as archive, h5py.File(tmp, "w") as out:
        groups = group_members(archive, layout)
        out.attrs["source_md5"] = md5
        out.attrs["split"] = layout.split
        out.attrs["classes"] = list(JETCLASS_CLASSES)
        out.attrs["files_by_class"] = [m.name for group in groups for m in group]
        offsets = out.create_dataset("offsets", (layout.size + 1,), dtype="i8")
        labels = out.create_dataset("labels", (layout.size,), dtype="i8")
        rows = out.create_dataset("p4", (0, 4), maxshape=(None, 4), dtype="f4", chunks=(65_536, 4))
        extra = out.create_dataset(
            "extra_scalars", (0, 10), maxshape=(None, 10), dtype="f4", chunks=(65_536, 10)
        )
        offsets[0] = start = part = 0
        for members in zip(*groups, strict=True):
            for first in range(0, layout.take, 10_000):
                last = min(first + 10_000, layout.take)
                sizes, momenta, features = read_batch(archive, members, first, last)
                stop = start + len(sizes)
                end = part + len(momenta)
                # Source labels were checked for every row of each group member.
                labels[start:stop] = np.tile(np.arange(len(LABELS)), last - first)
                offsets[start + 1 : stop + 1] = part + sizes.cumsum()
                rows.resize(end, axis=0)
                extra.resize(end, axis=0)
                rows[part:end] = momenta
                extra[part:end] = features
                start, part = stop, end
        if start != layout.size:
            raise ValueError("Unexpected number of JetClass rows")
    validate_cache(tmp, layout, md5)
    tmp.replace(dest)
    return dest
