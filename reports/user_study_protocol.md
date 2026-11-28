# User Study Experimental Design & Clinical Validation Protocol

## 1. Study Overview & Hypotheses
This study evaluates the real-world navigation efficacy, collision reduction, and cognitive workload of the wearable AI Navigation Assistant in individuals with severe visual impairment (BVA $\le 20/400$ or visual field $\le 10^\circ$).

### Hypotheses
1. **$H_1$ (Collision Reduction)**: Using the AI Navigation Assistant alongside standard mobility aids (white cane) reduces physical collisions with elevated and ground hazards by $\ge 75\%$ compared to cane-only navigation.
2. **$H_2$ (Walking Velocity)**: Multi-tiered spatial audio and haptic cues increase average walking speed by $\ge 20\%$ by providing forward situational awareness ($1.5\text{m} - 4.0\text{m}$).
3. **$H_3$ (Cognitive Workload)**: The anti-fatigue cooldown state and in-RAM spatial alerts maintain NASA-TLX cognitive workload scores comparable to or lower than cane-only navigation.

---

## 2. Participant Cohort & Inclusion Criteria

- **Sample Size**: $N = 20$ legally blind adult participants (10 male, 10 female; ages 18–65).
- **Inclusion Criteria**:
  - Confirmed irreversible visual impairment (WHO Category 3, 4, or 5).
  - Minimum of 1 year of independent white cane travel experience.
  - Normal binaural hearing (tested via pure-tone audiometry at 250 Hz – 8000 Hz).
  - Able to walk continuously for 30 minutes.
- **Exclusion Criteria**:
  - Vestibular disorders, uncorrected hearing loss, or severe upper-body tactile neuropathy.

---

## 3. Experimental Design & Methodology

A within-subject randomized crossover design ($2 \times 2$) is employed:
- **Baseline Condition (C)**: White Cane Only.
- **Assisted Condition (C + AI)**: White Cane + Wearable AI Navigation Assistant.
- The presentation order is randomized using balanced Latin Square permutation to eliminate fatigue or learning bias.

```mermaid
sequenceDiagram
    participant User as Participant
    participant Guide as Safety Spotter
    participant System as Wearable Assistant
    participant Telemetry as Flight Logger (CSV)

    User->>System: 1. Put on Chest Harness & Bone-Conduction Headphones
    System->>User: 2. "Stand still for 3 seconds..." (Auto-Calibration)
    System->>Telemetry: Record H_c & Baseline Pitch
    Guide->>User: 3. Initiate Indoor Obstacle Maze Trial
    loop Walking Trial
        System->>System: Fast-Path Safety Loop (30 FPS)
        alt Drop-Off or Imminent Obstacle (<1.5m)
            System->>User: Tier 1 Immediate Spatial Beep + Dual Haptic Burst
            System->>Telemetry: Log Event (Timestamp, Latency, XYZ)
        else Landmark Ahead (1.5m - 4.0m)
            System->>User: Tier 2 Directional Cue ("Door on right, 2.5m")
        end
    end
    Guide->>User: 4. Administer NASA-TLX & SUS Surveys
```

---

## 4. Testing Environments

### Course 1: Indoor Obstacle Maze (50-meter Course)
Constructed in an accessible gymnasium with controlled ambient illumination:
1. **Drop-offs**: 18 cm downward step-down platform simulated via ramps and stages.
2. **Hollow & Thin Obstacles**: Office chairs with open leg frames, thin microphone stands ($2.5\text{ cm}$ diameter), and partially open doors ($30^\circ$ angle).
3. **Head-Level Hazards**: Suspended foam signs at $1.55\text{ m}$ elevation (undetectable by a cane).

### Course 2: Outdoor Urban Sidewalk (100-meter Course)
A real-world urban pedestrian loop with sunny and shaded segments:
1. Sidewalk curbs ($15\text{ cm}$ vertical drop).
2. Tree branches at chest/head level.
3. Parked bicycles and waste containers.
4. Moving pedestrians crossing the trajectory.

---

## 5. Quantitative & Qualitative Metrics

| Dimension | Metric | Measurement Tool | Target Threshold |
|---|---|---|---|
| **Safety** | Number of Obstacle Contacts / Collisions | Video motion capture & safety spotter tally | $\ge 75\%$ reduction |
| **Drop-Off Safety** | Step-down stops before drop edge | Distance sensor at curb edge | 100% stop success |
| **Mobility** | Preferred Walking Speed (PWS) | Laser timing gates (m/s) | $\ge 20\%$ increase |
| **System Latency** | Camera-to-Audio dispatch time | `telemetry_flight_log.csv` hardware logs | P99 $< 100\text{ ms}$ |
| **Cognitive Load** | Subjective Workload Index | NASA-TLX 6-subscale survey | Score $\le 45 / 100$ |
| **Usability** | Usability and user satisfaction | System Usability Scale (SUS) | Score $\ge 80 / 100$ |

---

## 6. NASA-TLX Evaluation Rubric

Each participant completes the computerized NASA Task Load Index immediately following each condition across 6 dimensions (0 to 100 scale):
1. **Mental Demand**: How much mental and perceptual activity was required?
2. **Physical Demand**: How much physical activity was required?
3. **Temporal Demand**: How hurried or rushed was the pace of the task?
4. **Performance**: How successful do you think you were in avoiding hazards?
5. **Effort**: How hard did you have to work to maintain your level of performance?
6. **Frustration**: How insecure, discouraged, irritated, or fatigued did you feel?

---

## 7. Safety Protocol & Risk Mitigation

- **Tethered Spotter Harness**: Participants wear a lightweight safety harness attached to an experienced mobility orientation specialist walking 1 meter behind. If a participant fails to stop within $0.5\text{ m}$ of a drop-off, the spotter halts forward movement.
- **Bone-Conduction Audio**: Shokz bone-conduction transducers leave the ear canal completely unobstructed, preserving critical ambient acoustic cues (traffic noise, footstep echoes).
- **Institutional Review Board (IRB)**: All protocols comply with the Declaration of Helsinki and undergo full institutional ethical review. Informed consent is provided in large print, Braille, and accessible screen-reader digital audio.
