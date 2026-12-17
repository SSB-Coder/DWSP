[All phases](README.md) · Milestone 5 · Phase 48

# What changed after a group was suppressed?

We separately zeroed the eight groups at the last prompt token on eight training subjects per layer. Each batch had two unmodified rows for an equality check. The causal graph uses the mean relative change in downstream MLP inputs. It can include indirect effects through other layers. The last layer has no downstream MLP. Its groups can still change the answer.

The left plot shows the change in the logit gap between requested and original first tokens. We report absolute magnitudes, so a large effect can help or hurt. A zero means no change at the measurement precision.

*Historical record. Labels and evaluation panels can change between milestones.*
