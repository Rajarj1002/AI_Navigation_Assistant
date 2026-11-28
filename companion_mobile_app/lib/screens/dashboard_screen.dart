import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';

class DashboardScreen extends StatefulWidget {
  const DashboardScreen({super.key});

  @override
  State<DashboardScreen> createState() => _DashboardScreenState();
}

class _DashboardScreenState extends State<DashboardScreen> {
  bool isConnected = true;
  bool isSystemActive = true;
  int batteryPercent = 86;
  double volumeLevel = 0.8;
  bool isVlmProcessing = false;

  void _triggerVlmQuery() {
    setState(() => isVlmProcessing = true);
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Push-to-Talk query sent. Analyzing scene...')),
    );
    Future.delayed(const Duration(milliseconds: 1500), () {
      if (mounted) {
        setState(() => isVlmProcessing = false);
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('VLM: Clear corridor ahead with door on right.')),
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Nav Assistant'),
        backgroundColor: const Color(0xFF1E1E1E),
        actions: [
          IconButton(
            icon: const Icon(Icons.show_chart),
            tooltip: 'Telemetry Log',
            onPressed: () => context.push('/telemetry'),
          ),
          IconButton(
            icon: const Icon(Icons.settings),
            tooltip: 'Settings',
            onPressed: () => context.push('/settings'),
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Status Card
            Card(
              color: const Color(0xFF1E1E1E),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              child: Padding(
                padding: const EdgeInsets.all(20.0),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Icon(
                              Icons.bluetooth_connected,
                              color: isConnected ? const Color(0xFF00E5FF) : Colors.grey,
                            ),
                            const SizedBox(width: 8),
                            Text(
                              isConnected ? 'Orin Nano Connected' : 'Disconnected',
                              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          '30 FPS | Fast-Path Active',
                          style: TextStyle(color: Colors.greenAccent[400], fontSize: 16),
                        ),
                      ],
                    ),
                    Column(
                      children: [
                        const Icon(Icons.battery_charging_full, color: Color(0xFFFFB300), size: 36),
                        Text('$batteryPercent%', style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 20),

            // Large Push-to-Talk Button for Visually Impaired Users
            Semantics(
              label: 'Push to talk button. Tap to ask what is in front of you.',
              button: true,
              child: SizedBox(
                height: 160,
                child: ElevatedButton.icon(
                  style: ElevatedButton.styleFrom(
                    backgroundColor: isVlmProcessing ? const Color(0xFF00E5FF) : const Color(0xFFFFB300),
                    foregroundColor: Colors.black,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
                  ),
                  icon: isVlmProcessing
                      ? const SizedBox(
                          width: 32,
                          height: 32,
                          child: CircularProgressIndicator(color: Colors.black, strokeWidth: 3),
                        )
                      : const Icon(Icons.mic, size: 48),
                  label: Text(
                    isVlmProcessing ? 'REASONING...' : 'PUSH TO TALK\n"Describe Scene"',
                    textAlign: TextAlign.center,
                    style: const TextStyle(fontSize: 22, fontWeight: FontWeight.w900),
                  ),
                  onPressed: isVlmProcessing ? null : _triggerVlmQuery,
                ),
              ),
            ),
            const SizedBox(height: 20),

            // Quick Calibration Action
            Card(
              color: const Color(0xFF1E1E1E),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              child: ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 10),
                leading: const Icon(Icons.accessibility_new, color: Color(0xFFFFB300), size: 36),
                title: const Text('Mount Calibration', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                subtitle: const Text('3-second standing routine for height & pitch calibration'),
                trailing: const Icon(Icons.arrow_forward_ios),
                onTap: () => context.push('/calibration'),
              ),
            ),
            const SizedBox(height: 20),

            // Volume Control
            Card(
              color: const Color(0xFF1E1E1E),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              child: Padding(
                padding: const EdgeInsets.all(20.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text('Spatial Audio Volume', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                        Text('${(volumeLevel * 100).toInt()}%', style: const TextStyle(fontSize: 18)),
                      ],
                    ),
                    Slider(
                      value: volumeLevel,
                      activeColor: const Color(0xFFFFB300),
                      onChanged: (val) => setState(() => volumeLevel = val),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
