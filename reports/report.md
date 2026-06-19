# Beyond Flat Tables: Anatomy of the Relational Advantage

*A step-by-step investigation on the RelBench `rel-f1` benchmark.*

**The one-line story.** A graph neural network over the full relational database
beats flat tabular models on F1 prediction — the expected result. But by turning
the relational structure into a *dial* and ablating it piece by piece, we find the
entire advantage is carried by a tiny, shallow corner of the database: **a single
linked table, one hop away**. A GNN that sees only `drivers + results` matches the
GNN that sees all nine tables across two hops. The lesson is not "structure
matters" (it does) but *where* it matters — and that the full RDL machinery is
overkill here.

We answer one question per act, and **each result raises the next question.**

---

## The setup

- **Benchmark:** RelBench `rel-f1` (9 interlinked tables, PK/FK relationships).
- **Tasks:** `driver-top3` (will a driver qualify top-3 in the next 30 days?) and
  `driver-dnf` (will a driver fail to finish?). Binary classification.
- **Evaluation:** the same `task.evaluate(...)` for every model; primary metric
  **AUROC** (rank-based, robust to class balance and label polarity).
- **Models:** flat baselines = XGBoost / LightGBM on entity-table features
  (Optuna-tuned); relational = RelBench's reference `HeteroGraphSAGE` (per-table
  encoder + temporal encoding + message passing on the PK/FK graph).

---

## Act 0 — The obvious experiment (and why I didn't trust it)

**Q:** Does the relational GNN beat flat tabular models?

![Flat vs full GNN](figures/fig1_main_comparison.png)

| | XGBoost | LightGBM | **Full GNN** |
|---|---:|---:|---:|
| top3 AUROC | 0.609 | 0.689 | **0.797** |
| dnf AUROC | 0.607 | 0.662 | **0.726** |

**A:** Yes — +10.8 (top3) and +6.4 (dnf) AUROC over the best flat model, with no
hand-crafted features.

**…but this comparison changes two things at once** — the *model family*
(tree → neural net) **and** *whether relational structure is used*. So it cannot,
on its own, tell us that *structure* is what helped. **This is where most write-ups
stop. The rest of this report is the part that doesn't.**

---

## Act 1 — Turn structure into a dial *(how far?)*

**Q:** If I hold the model fixed (always the GNN) and only change how many
relational **hops** it may see, how does accuracy move? `0-hop` = no message
passing at all (entity table only) — a clean *no-structure* control that keeps the
same architecture.

![Depth dose curve](figures/fig2_structure_dose.png)

| hops | top3 AUROC | dnf AUROC |
|---|---:|---:|
| 0 (no structure) | 0.564 ± 0.106 | 0.582 ± 0.064 |
| **1** | **0.823 ± 0.031** | **0.743 ± 0.010** |
| 2 (full default) | 0.786 ± 0.016 | 0.726 ± 0.040 |

**A — two surprises:**
1. **Structure really is the cause.** Same model, same features; remove the
   neighbors and it collapses to chance (0.56 / 0.58, one seed even below 0.5).
   Add one hop → it leaps above the flat baselines. So the Act-0 win was
   structure, not the neural net.
2. **The signal is *shallow*.** A second hop adds nothing — and on `dnf` it
   actively *hurts*: 1-hop (0.743 ± 0.010) beats 2-hop (0.726 ± 0.040) and is 4×
   more stable. Less graph, better and steadier.

**→ Next question:** if a single hop is all it takes, *what is inside that hop?*

---

## Act 2 — Which relation carries it? *(which table?)*

A driver is one hop from exactly three tables: `results`, `qualifying`,
`standings`. So I restricted the GNN to the entity table **plus one neighbor
table at a time**.

![Relation ablation](figures/fig3_relation_ablation_driver-top3.png)

| GNN sees | top3 AUROC |
|---|---:|
| entity only | 0.564 ± 0.106 |
| + `qualifying` | 0.816 ± 0.022 |
| + `results` | **0.842 ± 0.001** |
| + `standings` | 0.844 ± 0.017 |
| + all three (full 1-hop) | 0.841 ± 0.021 |

**A:** The advantage is **sparse**. *Any single* linked table recovers essentially
the whole gain; adding all three is no better than the best one. `+results` is
remarkably stable (±0.001).

**→ Next question:** within that one table, is the GNN doing clever relational
reasoning — or just reading off recent numbers?

---

## Act 3 — Reasoning, or just reading recent rows? *(what kind of signal?)*

The 1-hop neighbors carry two things: the **content** of recent linked rows (a
driver's recent finishing positions, points, grid) and the explicit **timing** of
those rows (the temporal encoding of *when* they happened). I removed the temporal
encoder from the full 1-hop model — keeping the linked rows, dropping the "when".

| full 1-hop GNN | top3 AUROC |
|---|---:|
| with temporal encoding | 0.841 ± 0.021 |
| **without temporal encoding** | **0.767 ± 0.030** |

**A:** Timing matters, but it is **not** the secret. Without any time information
the model still scores 0.767 — well above flat LightGBM (0.689) and far above
entity-only (0.564). So most of the advantage is **aggregating the content of
directly-linked recent rows**; the explicit "when" adds a moderate +0.074. There
is no deep, multi-hop relational reasoning here — the GNN is, in effect, doing
automatic temporal aggregation over one table.

---

## Act 4 — The payoff: minimal ≥ maximal

Putting the three axes together, the smallest possible relational model —
**`drivers` + `results`, one hop, with temporal encoding** — already matches or
beats the full GNN that consumes the entire nine-table database over two hops:

| model | tables used | hops | top3 AUROC |
|---|---|---:|---:|
| LightGBM (flat) | 1 (entity) | 0 | 0.689 |
| **Minimal RDL** (`+results`) | **2** | **1** | **0.842 ± 0.001** |
| Full GNN (default) | 9 | 2 | 0.786 ± 0.016 |

**The minimal model wins — and is an order of magnitude more stable.** The full
heterogeneous-graph apparatus is, for these tasks, solving a problem that lives in
a two-table, one-hop neighborhood.

---

## What this means

- **Structure matters — but locally.** The relational advantage on `rel-f1` is
  sparse (one table), shallow (one hop), and mostly a temporal aggregate of
  linked-row content. Deep, whole-database message passing is not what's driving
  the numbers.
- **Practical upshot.** You can identify a *minimal predictive sub-schema* and get
  the full accuracy from a far smaller, faster, more stable, more interpretable
  model — or even reproduce most of it with one well-chosen aggregate feature on
  flat tooling.
- **Caveat / scope.** This is two driver-level tasks on one dataset. The method —
  *dial the structure, then ablate by depth, table, and content* — is the
  transferable contribution; whether the advantage stays this shallow on tasks
  where long PK/FK paths are intuitively important (e.g. recommendation) is the
  natural next question.

## Reproduce

```
python notebooks/structure_dose.py    --task driver-top3   # Act 1 (depth)
python notebooks/relation_ablation.py --task driver-top3   # Acts 2-4 (table, time)
python notebooks/plot_structure_dose.py
python notebooks/plot_relation_ablation.py --task driver-top3
```
