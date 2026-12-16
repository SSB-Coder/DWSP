[All phases](README.md) · Milestone 2 · Phase 20

# Does pretrained d1 contribute?

**Question.** Does the pretrained decision head help when request information and numerical evidence are held fixed?

Qwen3.5-2B-Base supplied unmodified activations and full-answer gradients. The d1-Omni-600M encoder produced a request vector in a separate pass. We adapted the two-block d1 decision head, including a rank-eight residual inside the last feed-forward layer. The native and randomly initialized heads used the same d1 request vectors, inputs, edit executor, training cases and seeds. The numerical control uses a smaller network without the text representation.

We trained on four randomized trials per subject from 400 earlier training subjects and selected checkpoints on 80 validation subjects. We screened out cases where the base checkpoint already passed the source test. We required compatible answer tokenization and distinct first tokens for the new and old targets. The new tests contain 200 CounterFact and 100 zsRE subjects plus 20 separate multi-hop cases. After case and whitespace normalization the 320 names were disjoint from 1,320 historical subjects. Aliases may escape this test. Each controller selected 100 of the 200 CounterFact subjects before measuring any changes. A strict edit must win on the original wording, newly win on a hidden rephrasing and keep all previously correct answers to eight hidden neighbors. A harmful edit loses at least one such answer. Lost counts individual answers.

The randomly initialized head averaged **21 strict successes**, compared with **14** for the pretrained head. The paired difference for pretrained minus random was **-7.0 [-12.7, -1.3]**. Both averaged 10.3 harmful edits. The random head was trained on the same labels and made deterministic choices at test time. The interval describes uncertainty across subjects for these trained models. Both models retain the pretrained request encoder. The comparison isolates the starting decision head within this design.

Counts are means across the same three seeds. Source, rephrase and neighboring accuracies include skipped cases. Request removal, within-split shuffling and rotation by 11 layer slots are inference interventions on the same supervised checkpoints.

*Historical record. Labels and evaluation panels can change between milestones.*
