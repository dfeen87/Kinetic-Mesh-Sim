# Kinetic-Mesh-Sim V5 Engineering Summary (`36187f285b7f1e19`)

- **Qualification Status:** `SHORT_HORIZON_INITIAL_CHARGE_DRAINED`
- **Notice:** Model uses assumed/literature parameters & synthetic fixtures (`measured=0`). NOT physical hardware certification.
- **Selected Zones:** `['piezo:heel', 'piezo:lateral_forefoot', 'piezo:metatarsal_head']` (`42.5 g`, wearable `0.1352 mW`)
- **Optimization Status:** `FEASIBLE` (Checked finite realizations: `96`)
- **Nominal Optimum:** `('piezo:heel', 'piezo:lateral_forefoot', 'piezo:metatarsal_head')` (Fails under uncertainty: `True`)
- **Uncertainty-Qualified Design:** `('piezo:heel', 'piezo:lateral_forefoot', 'piezo:metatarsal_head', 'teng:inner_knee')` (`SHORT_HORIZON_INITIAL_CHARGE_DRAINED`)
- **Differential Replay (Python vs C17):** `delta_completed=0`, `C17 mean admission=1759.92 ns`, `MCU=UNAVAILABLE`