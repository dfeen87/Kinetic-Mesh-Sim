# Concept Reference: *A Concept for Nike: A Distributed Human-Motion Energy System*

- **Author:** Don Michael Feeney, Jr. ([ORCID: 0009-0003-1350-4160](https://orcid.org/0009-0003-1350-4160), GitHub: [`dfeen87`](https://github.com/dfeen87))
- **Date:** June 30, 2026
- **Source Article:** [A Concept for Nike: A Distributed Human-Motion Energy System (LinkedIn Pulse)](https://www.linkedin.com/pulse/concept-nike-distributed-human-motion-energy-system-feeney-jr--futpe/)
- **Disclaimer:** Independent systems-engineering research concept, source-available under the PolyForm Noncommercial License 1.0.0 (noncommercial research, education, and personal use permitted; commercial rights reserved). This repository is not affiliated with, sponsored by, or endorsed by Nike, Inc.

---

## Executive Overview

The source paper models an athlete not as a single concentrated generator, but as a **distributed, full-body mechanical input source** whose repeated low-power motion events are harvested across apparel and footwear, conditioned locally, routed via fault-tolerant textile buses, buffered in shoe-integrated hybrid storage, and offloaded through a ground transfer board into stable low-voltage power.

The core thesis is one of strict engineering realism: wearable motion harvesters produce **milliwatt-scale, intermittent electrical output** intended for self-powered sensing, IMU logging, BLE communication bursts, indicator LEDs, and incremental off-grid utility—never high-wattage consumer or grid-scale power.

---

## Section-by-Section Summary (Sections 1–13)

### 1. Core System Architecture
- Frames the wearable platform as a **5-layer energy network** rather than an isolated transducer material:
  1. **Mechanical input capture** (broad, low-force jumpsuit motion + high-force, repeatable footwear impacts)
  2. **Charge generation** (triboelectric textile panels + flexible piezoelectric harvesters)
  3. **Current collection & conditioning** (local rectification/buffering + conductive micro-channel bus routing)
  4. **Local storage** (shoe-integrated hybrid supercapacitor/solid-state micro-battery hub)
  5. **External energy transfer** (ground transfer board converting stored charge into regulated output)
- Optimizing the full end-to-end chain is essential because irregular motion, low instantaneous current, and athlete comfort constrain every stage.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/simulator.py`](../src/kinetic_mesh/simulator.py), [`src/kinetic_mesh/models.py`](../src/kinetic_mesh/models.py).

### 2. Triboelectric Mesh Architecture
- Targets zones with natural sliding, compression, and contact-separation: **upper arms, thighs, torso side panels, inner knee regions, and shoulder seams**.
- Pairs negative triboelectric fibers (fluoropolymer-based) with positive triboelectric fibers (nylon, TPU, or treated polyester), enhanced by micro-textured contact surfaces.
- Rejects a single monolithic TENG sheet in favor of **modular generator cell panels** with individual collector traces and moisture-resistant encapsulation, isolating faults without disabling the entire garment.
- Decouples TENG zones from the highest tensile-stretch regions and addresses sweat/wash degradation through hydrophobic surface treatments and breathable encapsulation.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/triboelectric.py`](../src/kinetic_mesh/layers/triboelectric.py).

### 3. Piezoelectric Harvesting in High-Impact Zones
- Concentrates piezoelectric elements where compression, bending, or impact is predictable:
  - **Suit:** knees, hips, shoulders, elbows, and lower back.
  - **Footwear:** heel, metatarsal head region, and lateral forefoot.
- Prefers flexible, lead-free **PVDF films and electrospun PVDF nanofiber composites** over rigid/toxic PZT ceramics for comfort, washability, and safety.
- Wires elements into **localized series-parallel clusters** (series raises voltage; parallel branches preserve current and isolate single-element failures) feeding local rectification and smoothing circuits to tame irregular impact spikes.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/piezoelectric.py`](../src/kinetic_mesh/layers/piezoelectric.py).

### 4. Conductive Routing and Power Management
- Identifies the conductive routing network as the **most failure-sensitive subsystem** (evaluating silver nanowire traces, graphene-infused yarns, carbon nanotube coatings, and hybrid inks across conductivity vs. wash/flex crack resistance).
- Adopts a **distributed dual-bus topology**: regional harvesting nodes perform local rectification, surge protection, and temporary capacitance before feeding two or more main leg buses down to the shoe connectors.
- Emphasizes ultra-low-power rectifiers, charge pumps, voltage clamps, and buffer capacitors to convert high-voltage, low-current transient pulses while limiting leakage and impedance-mismatch losses.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/routing.py`](../src/kinetic_mesh/layers/routing.py).

### 5. Footwear as the Energy Storage and Stabilization Hub
- Places energy storage in the shoe midsole/collar structure, buffered from direct impact by cushioning layers so upper-body mobility stays uncompromised.
- Recommends a **hybrid supercapacitor + solid-state micro-battery** module: supercapacitors absorb rapid heel-strike and fabric-motion bursts, while the solid-state battery stores accumulated charge safely with thermal stability.
- Includes PMU decision logic (charge capacitor, top up battery, or bypass storage for immediate low-power sensing) and **sealed, fail-safe magnetic ankle/shoe-collar couplers** immune to sweat, corrosion, and debris shorts.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/storage.py`](../src/kinetic_mesh/layers/storage.py).

### 6. Ground Transfer Board: Direct Contact vs. Inductive Transfer
- Compares two offload mechanisms between shoe hub and ground board:
  - **Direct-Contact Board:** conductive pads aligning with shoe terminals; higher efficiency, simpler, cheaper, best for controlled labs/gyms, but vulnerable to dirt, moisture, wear, and misalignment.
  - **Inductive Board:** sealed resonant coils eliminating exposed contacts and improving outdoor durability, at the cost of higher conversion loss, alignment constraints, mass, and circuit complexity.
- Specifies charge-intake protection, a DC-DC converter, an optional micro-inverter (only if AC is required), and a regulated low-voltage output rail for realistic low-draw loads (LEDs, sensors, BLE beacons, MCUs, asset tags).
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/offload.py`](../src/kinetic_mesh/layers/offload.py).

### 7. Energy Flow and Control Logic
- Defines the canonical system chain:
  `body motion -> textile friction & joint deformation -> triboelectric & piezoelectric charge generation -> local rectification & buffering -> conductive bus routing -> shoe-based storage -> transfer board intake -> regulated output`.
- Specifies **energy-aware PMU firmware** monitoring incoming voltage, storage state, temperature, and connector status to clamp abnormal spikes, isolate faulted generator cells, prevent overcharge, and export anatomical yield diagnostics.
- **V1 Simulator Mapping:** [`src/kinetic_mesh/layers/storage.py`](../src/kinetic_mesh/layers/storage.py), [`src/kinetic_mesh/failure_modes.py`](../src/kinetic_mesh/failure_modes.py), [`src/kinetic_mesh/visualize.py`](../src/kinetic_mesh/visualize.py).

### 8. Expected Performance Boundaries
- Establishes strict realism: output is **intermittent and small-scale**, governed by motion intensity, garment fit, humidity, aging, and conversion chain efficiency.
- Sets credible near-term targets (self-powered sensors, IMU data logging, low-energy BLE bursts, indicator LEDs, small buffer trickle charging)—explicitly rejecting phones or household appliances.
- **V1 Simulator Mapping:** `LoadTarget` / `LoadCheck` evaluation in [`src/kinetic_mesh/models.py`](../src/kinetic_mesh/models.py) and [`src/kinetic_mesh/simulator.py`](../src/kinetic_mesh/simulator.py).

### 9. Engineering Risks and Mitigation Strategies
- Prioritizes durability (sweat, washing, abrasion, folding, high-impact loading, trace cracking, surface wear) and **athlete comfort as a first-class requirement** (no mobility restriction, heat trapping, pressure points, or noticeable mass).
- Mitigations: modular replaceable panels, washable hydrophobic encapsulation, strain-relief routing, replaceable shoe storage modules, and redundant buses.
- **V1 Simulator Mapping:** [`configs/sweat_degraded.yaml`](../configs/sweat_degraded.yaml), [`src/kinetic_mesh/failure_modes.py`](../src/kinetic_mesh/failure_modes.py).

### 10. Prototype Validation Plan
- Outlines a three-stage experimental validation pipeline:
  1. **Isolated material testing** (TENG swatches under humidity/wash cycles; PVDF inserts under gait/cut/jump loads; conductive traces under bend/stretch/wash cycles).
  2. **Integrated bench testing** via robotic gait/impact rigs logging energy *before rectification, after rectification, after bus transfer, after storage, and after board offload* to pinpoint bottlenecks.
  3. **Athlete trials** across walking, sprinting, jumping, basketball cutting, soccer, and gym training to construct an anatomical energy map guiding V2 simplification.
- **V1 Simulator Mapping:** Stage-by-stage `LayerMetrics` waterfall & zone energy maps in [`src/kinetic_mesh/simulator.py`](../src/kinetic_mesh/simulator.py) and [`src/kinetic_mesh/visualize.py`](../src/kinetic_mesh/visualize.py).

### 11. Why Nike Is a Logical R&D Candidate
- Notes the natural alignment with performance textiles, footwear biomechanics, athlete telemetry labs, and scalable manufacturing.
- Identifies **athlete analytics** (self-powered motion sensing, impact mapping, fatigue tracking, training-load estimation, smart facility integration) as the strongest initial product wedge before consumer energy features.

### 12. Development Roadmap
- Five phased milestones:
  - **Phase 1:** Material feasibility (TENG pairs, PVDF films, conductive yarns, encapsulation, storage media).
  - **Phase 2:** Subsystem prototypes (suit panels, shoe inserts, micro-battery modules, transfer-board electronics).
  - **Phase 3:** Integrated prototype demonstrator powering sensors, LEDs, or low-power wireless bursts.
  - **Phase 4:** Athlete trials (comfort, durability, energy yield, safety, data quality across sport profiles).
  - **Phase 5:** Product refinement (mass reduction, fewer high-yield zones, washability, ruggedized connectors).

### 13. Strategic Conclusion
- Concludes that the platform is most credible as an **early-stage wearable energy and self-powered sensing architecture**, where full-system integration—not single-material peak voltage—determines viability.

---

*Read the full original paper on LinkedIn Pulse:* [A Concept for Nike: A Distributed Human-Motion Energy System](https://www.linkedin.com/pulse/concept-nike-distributed-human-motion-energy-system-feeney-jr--futpe/)
