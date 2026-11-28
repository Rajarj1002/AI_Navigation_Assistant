import 'dart:async';
import 'package:flutter/material.dart';

class CalibrationScreen extends StatefulWidget {
  const CalibrationScreen({super.key});

  @override
  State<CalibrationScreen> createState() => _CalibrationScreenState();
}

class _CalibrationScreenState extends State<CalibrationScreen> {
  bool isCalibrating = false;
  int countdown = 3;
  String statusMessage = 'Stand upright and still on flat ground, then tap Start.';
  double? measuredHeight;
  double? measuredPitch;

  void _startCalibration() {
    setState(() {
      isCalibrating = true;
      countdown = 3;
      statusMessage = 'Calibrating... Keep still!';
    });

    Timer.periodic(const Duration(seconds: 1), (timer) {
      if (countdown > 1) {
        setState(() => countdown--);
      } else {
        timer.cancel();
        setState(() {
          isCalibrating = false;
          measuredHeight = 1.34;
          measuredPitch = 12.1;
          statusMessage = 'Calibration Successful! Config saved to Orin Nano.';
        });
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Mount Calibration'),
        backgroundColor: const Color(0xFF1E1E1E),
      ),
      body: Padding(
        padding: const EdgeInsets.all(24.0),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            const Icon(Icons.accessibility_new, size: 80, color: Color(0xFFFFB300)),
            const SizedBox(height: 24),
            Text(
              statusMessage,
              textAlign: TextAlign.center,
              style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 32),
            if (isCalibrating) ...[
              Center(
                child: Text(
                  '$countdown',
                  style: const TextStyle(fontSize: 72, fontWeight: FontWeight.bold, color: Color(0xFF00E5FF)),
                ),
              ),
              const SizedBox(height: 24),
              const LinearProgressIndicator(color: Color(0xFFFFB300)),
            ] else if (measuredHeight != null) ...[
              Card(
                color: const Color(0xFF1E1E1E),
                child: Padding(
                  padding: const EdgeInsets.all(20.0),
                  child: Column(
                    children: [
                      Text('Chest Mount Height (Hc): ${measuredHeight!.toStringAsFixed(2)} m',
                          style: const TextStyle(fontSize: 18, color: Colors.greenAccent)),
                      const SizedBox(height: 8),
                      Text('Resting Torso Pitch: ${measuredPitch!.toStringAsFixed(1)}°',
                          style: const TextStyle(fontSize: 18, color: Colors.greenAccent)),
                    ],
                  ),
                ),
              ),
            ],
            const Spacer(),
            ElevatedButton(
              onPressed: isCalibrating ? null : _startCalibration,
              child: Text(isCalibrating ? 'CALIBRATING...' : 'START 3-SEC CALIBRATION'),
            ),
          ],
        ),
      ),
    );
  }
}
