"""Frozen blocked two-by-two design for early training. See reports/reviews/early-factorial-plan.md."""

import numpy as np
import yaml

from collider_ml.publication.data import RESULTS, ROOT

DIRECTORY = RESULTS / "early_top"
PLAN = ROOT / "reports/reviews/early-factorial-plan.md"
WEIGHTS = "BurnyCoder/collider-ml-top-early-factorial"
TEMPLATE = ROOT / "configs/t1_m2_c3_top_muon_reg.yaml"
# The draw and rotation were specified before fitting. Check the actual integers in tests.
SEEDS = tuple(map(int, np.random.default_rng(20261225).integers(0, 2**31, size=8)))
CODES = ("11", "00", "10", "01")
START = 102_400
SIZE = 32_000
UPDATES = 2500
VISITS = 320_000


def schedule():
    """Rotate the first position across seeds, balancing execution order over the four arms."""
    return [
        (seed, CODES[(i+j) % len(CODES)])
        for i, seed in enumerate(SEEDS)
        for j in range(len(CODES))
    ]


def cell_spec(cell):
    """The public experiment numbering starts at one, independent of validation outcomes."""
    if type(cell) is not int or not 1 <= cell <= len(schedule()):
        raise ValueError("Invalid factorial cell")
    return schedule()[cell-1]


def config(cell):
    """Keep the original learning rate trajectory and disable data reordering after the draw."""
    seed, code = cell_spec(cell)
    cfg = yaml.safe_load(TEMPLATE.read_bytes())
    train = cfg["training"]
    if (
        cfg["run_id"] != "t1_m2_c3_top_muon_reg_s42" or cfg["dataset"] != "top"
        or cfg["data"]["max_constituents"] != 128 or not cfg["data"]["include_spurions"]
        or cfg["model"]["type"] != "extended_lgatr_slim"
        or not all(cfg["model"][k] for k in ("use_pair_bias", "pair_smooth_floors", "use_coupled_glu"))
        or cfg["model"]["use_class_attn"] or cfg["loss"]["pauc_weight"] != 0
        or train["max_steps"] != 100_000 or train["warmup_steps"] != 1000
        or train["batch_size"] != 32 or train["grad_accum_steps"] != 4
        or train["batch_size"] * train["grad_accum_steps"] * UPDATES != VISITS
        or train["eval_batch_size"] != 64 or train["use_amp"] or not train["use_cuda_graphs"]
    ):
        raise ValueError("Unexpected Top model or training recipe")
    cfg.update(
        run_id=f"top_early_{seed}_{code}", seed=seed, category="ablation",
        display_name=f"Early Top · seed {seed} · C={code[0]}, P={code[1]}",
        factorial={"coupling": int(code[0]), "pair": int(code[1])},
    )
    cfg["data"]["within_macrobatch_sort"] = False
    train.update(
        schedule_steps=train["max_steps"], max_steps=UPDATES,
        val_interval_steps=UPDATES, max_val_batches=SIZE//train["eval_batch_size"],
    )
    # Intentionally use the validation endpoint only. Never invoke the test pipeline here.
    cfg["evaluation"] = {"validation_only": True, "start": START, "size": SIZE}
    return cfg
