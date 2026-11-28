# Implementation Plan: AI Navigation Assistant (Human-in-the-Loop Edge Wearable)

An end-to-end, egocentric wearable navigation system for visually impaired users. Incorporates real-time safety processing (<100ms camera-to-audio latency), human-centered sensory UX, IMU walking-bob stabilization, decimation-optimized RANSAC floor estimation, on-VPU spatial detection, thermal duty cycling, and zero-copy mmap shared memory.

---

## Complete System Architecture

```mermaid
flowchart TD
    subgraph OAKD ["1. Luxonis OAK-D Pro (Sensors & VPU Edge)"]
        STEREO["Hardware Stereo Disparity (Active/Passive IR Auto-Toggle)"]
        YOLO_VPU["YOLOv11n (OpenVINO on Myriad X / RVC2)"]
        IMU["9-Axis IMU (100Hz Gravity Vector & Pitch/Roll)"]
        LIGHT["Ambient Light & Exposure Sensor (Indoor/Outdoor Detector)"]
        SPATIAL_CALC["SpatialLocationCalculator (3D Bounding Vectors)"]
        RGB["1080p Wide RGB Stream"]
        
        LIGHT -->|Lux > Threshold| STEREO
        STEREO --> SPATIAL_CALC
        YOLO_VPU --> SPATIAL_CALC
    end

    subgraph RING_BUF ["2. Zero-Copy mmap Triple-Buffer Shared Memory"]
        SHM["multiprocessing.shared_memory (3 Slots + Atomic Index Header)"]
        RGB -->|Zero-Copy mmap Write| SHM
    end

    subgraph FAST_PROC ["3. Fast-Path Process (Real-Time Safety Loop, 30 FPS)"]
        GRAVITY["Dynamic IMU Gravity Alignment R(θ_imu, φ_imu)"]
        DECIMATE["Bottom 30% ROI & Decimation (300k -> 4k pts)"]
        RANSAC["Decimated RANSAC (<3ms) Floor Plane & Drop-Off (>15cm)"]
        PERCENTILE["10th-20th Percentile Nearest Depth Sampler"]
        HYSTERESIS["Temporal Smoothing & Hysteresis (3-5 Frame Window)"]
        COOLDOWN["Obstacle Tracking & Anti-Fatigue Cooldown State"]
        SAFETY_DECISION["Instant Safety Evaluator (<100ms Latency Budget)"]
        
        IMU --> GRAVITY
        STEREO --> DECIMATE
        DECIMATE --> GRAVITY
        GRAVITY --> RANSAC
        SPATIAL_CALC --> PERCENTILE
        PERCENTILE --> GRAVITY
        RANSAC --> HYSTERESIS
        GRAVITY --> HYSTERESIS
        HYSTERESIS --> COOLDOWN
        COOLDOWN --> SAFETY_DECISION
    end

    subgraph AUDIO_PROC ["4. Dedicated Audio & Haptic Feedback Process"]
        RAM_WAV["In-RAM Pre-loaded WAVs & Pure Sine Synthesizer (<5ms)"]
        HAPTIC["Dual PWM Micro-Vibration Motors (Left/Right Chest)"]
        BINAURAL["Binaural Spatial Panner (Azimuth Interaural Intensity)"]
        PRIORITY_QUEUE["Preemptive Priority Queue (Instant Flush on T1)"]
        
        RAM_WAV --> PRIORITY_QUEUE
        BINAURAL --> PRIORITY_QUEUE
        PRIORITY_QUEUE --> HAPTIC
    end

    subgraph SLOW_PROC ["5. Slow-Path Reasoning Process (Thermal Duty-Cycled)"]
        TRIGGER["Push-to-Talk / Significant Scene-Change Trigger"]
        STALENESS["VLM Staleness Window & Temporal Delta Filter (<1.5s)"]
        VLM["TensorRT-LLM / Qwen2-VL-2B (Ampere GPU VRAM)"]
        TTS["Streaming Natural Language TTS (Tier 3)"]
        
        TRIGGER --> SHM
        SHM --> VLM
        VLM --> STALENESS
        STALENESS -->|Valid & Non-Stale| TTS
    end

    SAFETY_DECISION -->|Tier 1 Preemptive Alert| PRIORITY_QUEUE
    SAFETY_DECISION -->|Tier 2 Periodic Spatial Cues| PRIORITY_QUEUE
    TTS -->|Tier 3 Descriptive Response| PRIORITY_QUEUE
```

---

## 5 Human-in-the-Loop & Hardware Refinements

### 1. VLM Staleness Window & Temporal Delta Filter
- Every frame written to the triple buffer is stamped with hardware monotonic timestamp $T_{\text{capture}}$.
- When the Slow-Path completes VLM inference at $T_{\text{dispatch}}$, it computes $\Delta T = T_{\text{dispatch}} - T_{\text{capture}}$.
- If $\Delta T > 1.5\text{s}$ or user walking displacement $> 1.8\text{m}$ (tracked via IMU integration):
  - High-priority/safety statements are discarded (Fast-Path already protects the user).
  - Scene descriptions dynamically adjust frame of reference or prepend temporal qualifiers (*"Just behind on your left..."*).

### 2. Sensory Overload Prevention & Hysteresis
- **Temporal Filter**: Obstacles and drop-offs must persist for $N = 3\text{ to }4$ consecutive frames ($\sim 100\text{ ms}$) before sounding an alert, rejecting depth noise flutter.
- **Distance Hysteresis**: Obstacle alert triggers at $d \le 1.5\text{m}$ and only deactivates when $d > 1.8\text{m}$.
- **Wall Following Cooldown**: Walking alongside a continuous wall or railing does not trigger repeated alarms; after the initial alert, the system transitions to a subdued, low-frequency subtle ambient pulse unless the user converges closer.

### 3. Thermal & Power Duty-Cycling (Jetson Orin Nano)
- VLM runs exclusively **on-demand** (Push-to-Talk button or voice query) or upon a **major scene shift** (e.g., doorway entry / transition detected by spatial depth histogram).
- Avoids high continuous GPU TDP (keeps Jetson Orin Nano within a stable 7W–10W thermal envelope), enabling 4+ hours of runtime on a 10,000 mAh battery bank.

### 4. Outdoor vs. Indoor Adaptive Stereo (OAK-D Pro IR Washout)
- Camera node monitors exposure time and sensor gain.
- **Indoor Mode (Low/Moderate Ambient Lux)**: Engages OAK-D active IR dot projector ($800\text{ mA}$) to resolve textureless walls, floors, and doors.
- **Outdoor Mode (High Lux / Direct Sunlight)**: Automatically disengages IR projector ($0\text{ mA}$), preventing IR washout and saving $\sim 1.2\text{W}$ of battery power.

### 5. Zero-Copy mmap Shared Memory Ring Buffer
- Backed by `multiprocessing.shared_memory.SharedMemory` with OS `mmap`.
- NumPy views wrap the shared memory slices (`np.ndarray(..., buffer=shm.buf)`) with zero Python heap allocation.
- Reader and writer synchronization uses atomic slot index pointers; buffer reads and writes happen outside of locks to prevent any fast-path stalling.

---

## Implementation Directory & Files

```
c:/Users/rajar/Documents/III_sem_Project/ai_navigation_assistant/
├── config/
│   └── system_config.yaml         # Camera extrinsics, IMU rates, thresholds, power modes, audio params
├── hardware/
│   ├── oakd_pipeline.py          # DepthAI pipeline: on-VPU YOLO + Stereo + IMU + IR Auto-Toggle
│   ├── triple_buffer.py          # Zero-copy mmap SharedMemory ring buffer with atomic header
│   ├── haptic_driver.py          # Dual PWM vibration driver (GPIO / mock fallback)
│   └── audio_engine.py           # In-RAM PCM sound generator, binaural panner, TTS fallback
├── spatial_engine/
│   ├── imu_stabilizer.py         # Dynamic gravity alignment R(θ_imu, φ_imu)
│   ├── ground_plane_ransac.py    # Decimated RANSAC (<3ms) ground plane & >15cm drop-off detector
│   ├── percentile_depth.py       # 10th-20th percentile nearest depth sampler for hollow objects
│   └── sensory_filter.py         # Temporal hysteresis, state machine & anti-fatigue cooldown
├── data_pipeline/
│   ├── yolo_dataset_curator.py   # Curates EgoObjects, ORBIT, Sidewalk (positive textured classes)
│   └── depth_eval_loader.py      # NYU Depth V2 / KITTI metric alignment tool
├── pipeline/
│   ├── fast_path_process.py      # High-priority 30 FPS safety process with IMU + RANSAC + Nearest Depth
│   ├── slow_path_process.py      # Thermal duty-cycled VLM process with staleness temporal filter
│   ├── ipc_channels.py           # Multi-processing queues, atomic events, data structures
│   └── system_orchestrator.py    # Process supervisor managing lifecycle and graceful shutdown
├── optimization/
│   ├── compile_openvino_blob.py  # YOLOv11n ONNX to OpenVINO Blob for OAK-D Myriad X/RVC2
│   ├── jetson_vlm_setup.py       # TensorRT-LLM / MLC-LLM setup & configuration for Jetson Orin Nano
│   └── latency_profiler.py       # Sub-100ms camera-to-audio latency profiler
├── tests/
│   ├── test_percentile_depth.py  # Tests hollow chairs and thin poles depth extraction
│   ├── test_ground_plane.py      # Tests decimated RANSAC drop-off (>15cm step) detection
│   ├── test_imu_stabilizer.py    # Tests dynamic gravity compensation under ±15° torso pitch/roll
│   ├── test_sensory_filter.py    # Tests temporal hysteresis and wall-following cooldown
│   ├── test_triple_buffer.py     # Tests mmap zero-copy ring buffer with atomic concurrency
│   └── test_staleness_filter.py  # Tests VLM temporal staleness dropping / qualifying
├── reports/
│   ├── hardware_architecture.md  # Comprehensive hardware BOM, power budget, thermal profiles, wiring
│   └── user_study_protocol.md    # 20-participant clinical trial protocol, obstacle courses, NASA-TLX
├── requirements.txt
└── run_assistant.py              # CLI entry point supporting live OAK-D, simulation, and benchmark modes
```

---

## Verification Plan

### Automated Tests
1. `pytest tests/test_percentile_depth.py`: Verifies hollow chair/open door depth calculation accurately rejects background wall.
2. `pytest tests/test_ground_plane.py`: Verifies decimated RANSAC identifies 20cm drop-off in $< 3\text{ ms}$.
3. `pytest tests/test_imu_stabilizer.py`: Verifies gravity-aligned floor plane stability under dynamic pitch/roll changes.
4. `pytest tests/test_sensory_filter.py`: Verifies hysteresis suppresses single-frame spikes and cooldown prevents alarm fatigue.
5. `pytest tests/test_triple_buffer.py`: Verifies concurrent reader/writer zero-copy data integrity without frame tearing.
6. `pytest tests/test_staleness_filter.py`: Verifies responses older than 1.5s are dropped or qualified.
7. `python optimization/latency_profiler.py`: Verifies fast-path execution budget remains $< 100\text{ ms}$.

### Manual Verification
- Execute `python run_assistant.py --mode simulation` verifying real-time console telemetry, simulated camera feeds, and spatial audio feedback.
