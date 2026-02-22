import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../home_screen.dart';
import '../model_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const BreatheCheckApp());
}

class BreatheCheckApp extends StatelessWidget {
  const BreatheCheckApp({super.key});

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider(
      create: (_) => ModelService(),
      child: MaterialApp(
        title: 'BreatheCheck',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          useMaterial3: true,
          fontFamily: 'SF Pro Display',
          colorSchemeSeed: const Color(0xFF1A2E40),
          brightness: Brightness.dark,
        ),
        home: const HomeScreen(),
      ),
    );
  }
}
