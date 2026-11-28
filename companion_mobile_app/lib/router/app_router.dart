import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';
import '../screens/dashboard_screen.dart';
import '../screens/calibration_screen.dart';
import '../screens/settings_screen.dart';
import '../screens/telemetry_screen.dart';

final GoRouter appRouter = GoRouter(
  initialLocation: '/',
  routes: <RouteBase>[
    GoRoute(
      path: '/',
      name: 'dashboard',
      builder: (BuildContext context, GoRouterState state) {
        return const DashboardScreen();
      },
    ),
    GoRoute(
      path: '/calibration',
      name: 'calibration',
      builder: (BuildContext context, GoRouterState state) {
        return const CalibrationScreen();
      },
    ),
    GoRoute(
      path: '/settings',
      name: 'settings',
      builder: (BuildContext context, GoRouterState state) {
        return const SettingsScreen();
      },
    ),
    GoRoute(
      path: '/telemetry',
      name: 'telemetry',
      builder: (BuildContext context, GoRouterState state) {
        return const TelemetryScreen();
      },
    ),
  ],
);
