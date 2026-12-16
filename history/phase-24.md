[All phases](README.md) · Milestone 2 · Phase 24

# Does reinforcement improve the policy?

We compared supervised training, offline reward-weighted updates, a stronger penalty on neighboring losses and online feedback. The offline approaches initialized from the same supervised model within each seed. Their four additional epochs used the logged outcomes. The online policy sampled one action on each of 64 training subjects per seed, observed the complete answer and neighborhood scores and updated after every action.

The offline bandit reduced harmful edits from 10.3 to 6.3 per 100 edits. The paired change was −4.0 [−8.3, −0.7]. Its change in strict successes was +1.0 [−4.0, +6.0]. Evidence for reduced harm is stronger than evidence for increased success.

The online arm also changes the available edit operations and sparsity, so differences include more than the training objective. The selection rule maximized the average validation reward of the preferred logged layer minus mean squared forecast error. **Supervised d1** won among the four direct policies. We used the first predetermined seed, 2101, for focused tests. A logged layer’s randomized parameters can differ from the generated ones.

The random-head control is outside this four-way choice. Free thresholds used each checkpoint’s median validation score. A lower count of harmful edits at low coverage can result from skipping difficult subjects.

*Historical record. Labels and evaluation panels can change between milestones.*
