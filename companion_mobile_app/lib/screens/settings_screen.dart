import 'package:flutter/material.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  bool hapticsEnabled = true;
  bool autoIrEnabled = true;
  double tier1Distance = 1.5;
  String powerMode = 'Jetson 15W Balanced';

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('System Settings'),
        backgroundColor: const Color(0xFF1E1E1E),
      ),
      body: ListView(
        padding: const EdgeInsets.all(20.0),
        children: [
          // Safety Thresholds
          const Text('Safety & Latency Thresholds',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: Color(0xFFFFB300))),
          const SizedBox(height: 10),
          Card(
            color: const Color(0xFF1E1E1E),
            child: Padding(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text('Tier-1 Stop Alert Distance', style: TextStyle(fontSize: 16)),
                      Text('${tier1Distance.toStringAsFixed(1)} m',
                          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                    ],
                  ),
                  Slider(
                    value: tier1Distance,
                    min: 1.0,
                    max: 2.5,
                    divisions: 15,
                    activeColor: const Color(0xFFFFB300),
                    onChanged: (val) => setState(() => tier1Distance = val),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 20),

          // Feedback Actuators
          const Text('Actuators & Sensors',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: Color(0xFFFFB300))),
          const SizedBox(height: 10),
          Card(
            color: const Color(0xFF1E1E1E),
            child: Column(
              children: [
                SwitchListTile(
                  title: const Text('Dual Chest Haptic Motors'),
                  subtitle: const Text('Vibrates left/right chest harness on hazards'),
                  value: hapticsEnabled,
                  activeColor: const Color(0xFFFFB300),
                  onChanged: (val) => setState(() => hapticsEnabled = val),
                ),
                const Divider(),
                SwitchListTile(
                  title: const Text('Adaptive IR Stereo (Auto-Washout Filter)'),
                  subtitle: const Text('Disables OAK-D IR laser in direct sunlight to save 1.2W'),
                  value: autoIrEnabled,
                  activeColor: const Color(0xFFFFB300),
                  onChanged: (val) => setState(() => autoIrEnabled = val),
                ),
              ],
            ),
          ),
          const SizedBox(height: 20),

          // Power Profiles
          const Text('Thermal & Power Duty Cycling',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: Color(0xFFFFB300))),
          const SizedBox(height: 10),
          Card(
            color: const Color(0xFF1E1E1E),
            child: Padding(
              padding: const EdgeInsets.all(16.0),
              child: DropdownButtonFormField<String>(
                value: powerMode,
                dropdownColor: const Color(0xFF2A2A2A),
                decoration: const InputDecoration(labelText: 'Jetson Orin Nano Power Profile'),
                items: const [
                  DropdownMenuItem(value: 'Jetson 7W Eco', child: Text('Jetson 7W Eco (5+ Hours)')),
                  DropdownMenuItem(value: 'Jetson 15W Balanced', child: Text('Jetson 15W Balanced (3.5 Hours)')),
                  DropdownMenuItem(value: 'Unconstrained MAXN', child: Text('Unconstrained MAXN (Benchmarking)')),
                ],
                onChanged: (val) {
                  if (val != null) setState(() => powerMode = val);
                },
              ),
            ),
          ),
        ],
      ),
    );
  }
}
