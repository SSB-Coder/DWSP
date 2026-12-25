# Strategy B cooling amendment

Requested on 20 December 2026 during stage 5. The user changed only the temperature for resuming after a full cooling break from 69°C to 71°C. The existing worker finishes unchanged. The new setting is scheduled at the next verified boundary, before stage 6. The original frozen plan remains intact. No changes to samples, models or evaluation.

New workers still start at or below 69°C, pace from 73°C, suspend at 78°C and abort at 80°C or loss of thermal readings. Keep the 5 GiB cgroup, no worker swap and existing memory and write checks. Compare run times with the changed resume setting in mind.

The temporary PAUSE marker belongs to the handoff until the current fit finishes. To request a user pause during this handoff, touch PAUSE again. The switch checks the marker timestamp and will leave the queue stopped if it changes. After the handoff the active unit is dwsp-rev-b-resume71.service. Standard checkpoint and resume instructions still apply.

Original guard archived as guard_through_stage05.py with SHA-256 90c114f277c90c770397392213faaf8d633bfd75b225192104d786943ca0bfc5.
Revised guard SHA-256 d64e967f5e02a4cd998b670123f6d5accdd40c87a8abc9ab9d0899485c89715b. Check thermal_change.json and the resume_c field in the monitor for activation.
