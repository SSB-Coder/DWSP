# Checking the evidence

Run from the repository root in Python 3.12 with NumPy 2.5.5. No downloads or model calls occur during replay. Keep assertions enabled.

~~~bash
python -B replay/reproduce.py
python -B replay/supplement/reproduce.py
~~~

The [primary script](reproduce.py) reads the paired margin signs, seed and relation identifiers in paired.npz, reclassifies 8,000 edits, repeats 20,000 paired bootstrap draws and checks the original interval in [results.json](results.json). It also checks 2,100 subject × condition records in [generation.csv](tables/generation.csv) describing 21,000 continuations. The unit of resampling includes training pairs, relations and subjects. Repeated measurements of a subject are linked.

The [second script](supplement/reproduce.py) verifies the panel, three blocks of answer flags and nine tables against archived hashes. It also repeats the original contrast. All further contrasts and the shorter scoring boundary are retrospective and exploratory. It recomputes results from recorded flags. Raw answers, fresh scoring by humans and a new training run are outside this replay.

## Data map

- [Study plan](PLAN.md) and [supplement](supplement/PLAN.md) are local design records. Internal references to external proposals, manifests, private datasets and checkpoint logs describe the original workspace.
- [Measurement rows](edit_measurements.csv.gz) join F and G by seed and panel index. The layer is zero-based. Entry counts reflect actual writes. Norms compare requested and realized changes. Margin signs are preferences, not decoded text.
- [Controller totals](tables/controllers.csv), [per-seed contrasts](tables/contrasts.csv), [weight changes](tables/weights.csv) and [generated text counts](tables/text_summary.csv) support the primary results.
- [Resources](tables/resources.csv) tracks the 28-stage revision including interrupted attempts. [Cooling](thermal_change.md) and [checkpoint](checkpoint_io_change.md) changes occurred during the study.
- [Prior controls](prior_ablations.csv) and [training prefix flags](training_prefixes.csv) document earlier diagnostic comparisons. Version labels vary by milestone.
- [Exploratory contrasts](supplement/tables/contrasts.csv) and [answer boundaries](supplement/tables/stop.csv) help check sensitivity to overlap and scoring.

For the public package, table names and input files follow the original replay scripts. Each script locates its own inputs. Neither requires the private research directory. For the chronology and the distinction between earlier and final endpoints, see the [guide](../index.html).
