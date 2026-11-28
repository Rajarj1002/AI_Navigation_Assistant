import 'package:flutter/material.dart';

class TelemetryScreen extends StatelessWidget {
  const TelemetryScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final List<Map<String, dynamic>> records = [
      {
        'tier': 'Tier1_DropOff',
        'label': 'Drop-off (Stairs Down)',
        'latency_ms': 22.4,
        'dist': '1.20 m',
        'time': '10:04:12',
        'color': Colors.redAccent
      },
      {
        'tier': 'Tier1_Obstacle',
        'label': 'Hollow Chair (Center)',
        'latency_ms': 18.6,
        'dist': '1.15 m',
        'time': '10:04:08',
        'color': Colors.redAccent
      },
      {
        'tier': 'Tier2_SpatialCue',
        'label': 'Doorway (Right)',
        'latency_ms': 19.2,
        'dist': '2.80 m',
        'time': '10:03:55',
        'color': Colors.amberAccent
      },
      {
        'tier': 'Tier3_VLM',
        'label': 'Qwen2-VL Scene Query',
        'latency_ms': 740.0,
        'dist': 'N/A',
        'time': '10:03:30',
        'color': Colors.cyanAccent
      },
    ];

    return Scaffold(
      appBar: AppBar(
        title: const Text('Flight Telemetry (<100ms Verifier)'),
        backgroundColor: const Color(0xFF1E1E1E),
      ),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Card(
              color: const Color(0xFF1E1E1E),
              child: const Padding(
                padding: EdgeInsets.all(16.0),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceAround,
                  children: [
                    Column(
                      children: [
                        Text('Fast-Path Mean', style: TextStyle(color: Colors.white70)),
                        SizedBox(height: 4),
                        Text('21.8 ms', style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.greenAccent)),
                      ],
                    ),
                    Column(
                      children: [
                        Text('P99 Latency', style: TextStyle(color: Colors.white70)),
                        SizedBox(height: 4),
                        Text('34.2 ms', style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.greenAccent)),
                      ],
                    ),
                    Column(
                      children: [
                        Text('Budget Target', style: TextStyle(color: Colors.white70)),
                        SizedBox(height: 4),
                        Text('< 100 ms', style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.amber)),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),
            const Text('Event Stream Log', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
            const SizedBox(height: 8),
            Expanded(
              child: ListView.builder(
                itemCount: records.length,
                itemBuilder: (context, idx) {
                  final r = records[idx];
                  return Card(
                    color: const Color(0xFF222222),
                    margin: const EdgeInsets.symmetric(vertical: 6),
                    child: ListTile(
                      leading: Icon(
                        r['tier'].toString().startsWith('Tier1') ? Icons.warning : Icons.info,
                        color: r['color'] as Color,
                      ),
                      title: Text('${r['label']} - ${r['dist']}', style: const TextStyle(fontWeight: FontWeight.bold)),
                      subtitle: Text('${r['tier']} | Total Latency: ${r['latency_ms']} ms'),
                      trailing: Text('${r['time']}', style: const TextStyle(color: Colors.white54)),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
