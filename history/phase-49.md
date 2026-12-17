[All phases](README.md) · Milestone 5 · Phase 49

# How the twelve controllers learned

A and B reuse Milestone 4 adapters. C ranks a fixed layer-zero edit by the starting margin. D uses a numerical network. E through J each get a single relation, while K and L get all six. The graph aggregates neighbors using fixed weights. A learned projection feeds these messages into d1’s decision transformer. L starts with a randomly initialized decision head and shares the pretrained request encoder.

For D through L we trained three seeds for eight epochs on 5,196 prior edit trials including 20 clean controls. We reused 1,200 intervention labels and four-depth observations from 1,000 of those edits. K and L then received 64 actual feedback trials each per seed. We increased the loss for neighbor damage relative to Milestone 4. The comparison with A changes both training and inputs. Phase 54 isolates the wiring at inference.

*Historical record. Labels and evaluation panels can change between milestones.*
