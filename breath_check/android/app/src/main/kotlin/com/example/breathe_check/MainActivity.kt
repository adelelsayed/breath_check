// MainActivity.kt
package com.example.breathe_check

import android.content.res.AssetManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.*

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "asset_copier")
            .setMethodCallHandler { call, result ->
                if (call.method == "copyAsset") {
                    val assetName = "flutter_assets/assets/model/${call.argument<String>("asset")!!}"
                    val destPath = call.argument<String>("dest")!!
                    try {
                        val dest = File(destPath)
                        if (dest.exists()) {
                            result.success(destPath)
                            return@setMethodCallHandler
                        }

                        // Stream-based copy works whether asset is compressed or not
                        assets.open(assetName).use { input ->
                            FileOutputStream(dest).use { output ->
                                val buf = ByteArray(4 * 1024 * 1024)
                                var n: Int
                                while (input.read(buf).also { n = it } != -1) {
                                    output.write(buf, 0, n)
                                }
                            }
                        }
                        result.success(destPath)
                    } catch (e: Exception) {
                        result.error("COPY_ERROR", e.message, null)
                    }
                }
            }
    }
}