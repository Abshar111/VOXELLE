package com.example.myapplication; // <-- KEEP YOUR OWN PACKAGE NAME ON LINE 1

import android.Manifest;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothProfile;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.TextUtils;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;

import com.mcube.ms.sdk.MSSDK;
import com.mcube.ms.sdk.definitions.MSDefinition;
import com.mcube.ms.sdk.interfaces.MSCallbacks;

import org.json.JSONObject;

import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.LinkedBlockingDeque;
import java.util.concurrent.TimeUnit;

import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

/**
 * AuraLoop band bridge: wristband --Bluetooth--> this phone --USB cable--> laptop backend (server.py).
 *
 * USB setup on the laptop (once per cable plug-in):  adb reverse tcp:8000 tcp:8000
 * Then the default address http://127.0.0.1:8000/biometrics reaches the laptop through the cable.
 *
 * What it does for the backend:
 *  - asks the band for heart rate as often as the band allows (target: every few seconds), because the
 *    backend needs several readings per 30 s for RMSSD/stress, and 3 readings in a row to confirm a spike;
 *  - sends readings ONE AT A TIME, IN ORDER, with millisecond timestamps (the backend accepts ms);
 *  - keeps unsent readings in a queue while the cable/server is down and resends them (up to 60 s old);
 *  - reconnects to the band automatically and keeps the screen on so Android does not pause the app;
 *  - "Test server" calls GET /api/ping, which does NOT store a fake reading in your data.
 */
public class MainActivity extends AppCompatActivity implements MSCallbacks {

    private static final String WRISTBAND_MAC = "BA:03:9C:36:DA:87";
    private static final String DEFAULT_URL = "http://127.0.0.1:8000/biometrics";

    private static final int DEFAULT_INTERVAL_S = 5;        // wanted gap between readings (editable on screen)
    private static final long MEASURE_TIMEOUT_MS = 25000;   // band gave nothing this long after a request -> ask again
    private static final long RECONNECT_DELAY_MS = 5000;    // wait before reconnecting after a drop
    private static final long MAX_AGE_MS = 60000;           // don't send readings older than this (backend expects live data)
    private static final int MAX_QUEUE = 120;               // cap on unsent readings kept while offline
    private static final int MIN_HR = 31, MAX_HR = 219;     // backend ignores <=30 and >=220 as noise
    private static final MediaType JSON_TYPE = MediaType.parse("application/json; charset=utf-8");

    private MSSDK ms;
    private boolean sdkReady = false;

    private final OkHttpClient httpClient = new OkHttpClient.Builder()
            .connectTimeout(4, TimeUnit.SECONDS)
            .writeTimeout(4, TimeUnit.SECONDS)
            .readTimeout(4, TimeUnit.SECONDS)
            .build();
    private final Handler handler = new Handler(Looper.getMainLooper());

    // UI
    private TextView statusText, metricsText, serverText, logText;
    private EditText urlInput, intervalInput;
    private ScrollView logScroll;
    private final ArrayDeque<String> logLines = new ArrayDeque<>();

    // Band state (main thread)
    private boolean isConnected = false;
    private boolean wantConnection = false;
    private boolean setupDone = false;            // band finished its connection flow
    private long lastHrAt = 0, lastTriggerAt = 0;
    private int latestHr = 0;
    private int lastSentHr = -1;
    private long lastSentAt = 0;

    // Sending (background thread)
    private volatile String serverUrl = DEFAULT_URL;
    private volatile long intervalMs = DEFAULT_INTERVAL_S * 1000L;
    private volatile boolean running = true;
    private volatile int sentOk = 0, dropped = 0;
    private volatile boolean serverWasDown = false;
    private final LinkedBlockingDeque<long[]> queue = new LinkedBlockingDeque<>();   // {hr, timestampMs}
    private Thread senderThread;

    // Checks once a second whether to ask the band for a new measurement.
    // - If readings are flowing, it only asks again when the last one is older than the interval.
    // - If a request got no answer, it waits MEASURE_TIMEOUT_MS before asking again
    //   (re-asking too early can restart a measurement that is still running on the band).
    private final Runnable hrPollRunnable = new Runnable() {
        @Override
        public void run() {
            if (isConnected && setupDone && ms != null) {
                long now = System.currentTimeMillis();
                boolean waiting = lastTriggerAt > lastHrAt;
                if ((!waiting && now - lastHrAt >= intervalMs) || (waiting && now - lastTriggerAt >= MEASURE_TIMEOUT_MS)) {
                    lastTriggerAt = now;
                    ms.getUserModule().setHeartRateTest(MSDefinition.HEART_RATE_TEST_START);
                    log(waiting && lastHrAt > 0 ? "No new reading from the band, asking again..."
                            : "Requesting a heart-rate measurement from the band...");
                }
            }
            handler.postDelayed(this, 1000);
        }
    };

    private final Runnable reconnectRunnable = new Runnable() {
        @Override
        public void run() {
            if (wantConnection && !isConnected && sdkReady && ms != null) {
                log("Reconnecting to " + WRISTBAND_MAC + "...");
                setStatus("Status: Reconnecting...");
                ms.getBLEModule().connect(WRISTBAND_MAC);
                handler.postDelayed(this, 15000);          // try again if this attempt also fails
            }
        }
    };

    // ==================== SCREEN ====================

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);   // avoid Android pausing BLE/network

        SharedPreferences prefs = getSharedPreferences("auraloop", MODE_PRIVATE);
        serverUrl = normaliseUrl(prefs.getString("server_url", DEFAULT_URL));
        intervalMs = prefs.getLong("interval_ms", DEFAULT_INTERVAL_S * 1000L);

        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(40, 60, 40, 40);

        statusText = new TextView(this);
        statusText.setText("Status: Initializing...");
        statusText.setTextSize(18f);

        metricsText = new TextView(this);
        metricsText.setText("HR: -- bpm");
        metricsText.setTextSize(22f);
        metricsText.setPadding(0, 20, 0, 10);

        serverText = new TextView(this);
        serverText.setText("Server: not checked yet");
        serverText.setTextSize(15f);
        serverText.setPadding(0, 0, 0, 20);

        TextView urlLabel = new TextView(this);
        urlLabel.setText("Server address (USB: keep 127.0.0.1 and run adb reverse)");
        urlInput = new EditText(this);
        urlInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        urlInput.setSingleLine(true);
        urlInput.setText(serverUrl);
        urlInput.addTextChangedListener(new SimpleWatcher() {
            @Override
            public void afterTextChanged(Editable s) {
                serverUrl = normaliseUrl(s.toString());
                getSharedPreferences("auraloop", MODE_PRIVATE).edit().putString("server_url", serverUrl).apply();
            }
        });

        TextView intervalLabel = new TextView(this);
        intervalLabel.setText("Seconds between readings (1-60, lower = better HRV)");
        intervalInput = new EditText(this);
        intervalInput.setInputType(InputType.TYPE_CLASS_NUMBER);
        intervalInput.setSingleLine(true);
        intervalInput.setText(String.valueOf(intervalMs / 1000));
        intervalInput.addTextChangedListener(new SimpleWatcher() {
            @Override
            public void afterTextChanged(Editable s) {
                try {
                    long sec = Math.max(1, Math.min(60, Long.parseLong(s.toString().trim())));
                    intervalMs = sec * 1000L;
                    getSharedPreferences("auraloop", MODE_PRIVATE).edit().putLong("interval_ms", intervalMs).apply();
                } catch (NumberFormatException ignored) {
                }
            }
        });

        Button connectBtn = new Button(this);
        connectBtn.setText("Connect Wristband");
        connectBtn.setOnClickListener(v -> {
            if (!sdkReady || ms == null) {
                log("SDK not ready yet. Grant the permissions first.");
                return;
            }
            wantConnection = true;
            log("Connecting directly to " + WRISTBAND_MAC + "...");
            setStatus("Status: Connecting...");
            ms.getBLEModule().connect(WRISTBAND_MAC);
        });

        Button testBtn = new Button(this);
        testBtn.setText("Test server connection");
        testBtn.setOnClickListener(v -> pingServer());

        logScroll = new ScrollView(this);
        logText = new TextView(this);
        logText.setTextSize(12f);
        logScroll.addView(logText);

        layout.addView(statusText);
        layout.addView(metricsText);
        layout.addView(serverText);
        layout.addView(urlLabel);
        layout.addView(urlInput);
        layout.addView(intervalLabel);
        layout.addView(intervalInput);
        layout.addView(connectBtn);
        layout.addView(testBtn);
        layout.addView(logScroll);
        setContentView(layout);

        startSender();
        handler.post(hrPollRunnable);
        requestPermissionsAndInit();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        running = false;
        wantConnection = false;
        handler.removeCallbacksAndMessages(null);
        if (senderThread != null) senderThread.interrupt();
    }

    // ==================== PERMISSIONS & SDK ====================

    private void requestPermissionsAndInit() {
        List<String> perms = new ArrayList<>();
        perms.add(Manifest.permission.ACCESS_FINE_LOCATION);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            perms.add(Manifest.permission.BLUETOOTH_SCAN);
            perms.add(Manifest.permission.BLUETOOTH_CONNECT);
        }
        ActivityCompat.requestPermissions(this, perms.toArray(new String[0]), 101);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        for (int i = 0; i < permissions.length; i++) {
            if (grantResults.length > i && grantResults[i] != PackageManager.PERMISSION_GRANTED) {
                log("WARNING: permission denied: " + permissions[i] + " (Bluetooth may not work)");
            }
        }
        if (!sdkReady) initMSSDK();
    }

    private void initMSSDK() {
        ms = new MSSDK(getApplicationContext());
        ms.setMSCallbacks(this);
        ms.setDebugEnable(true);
        sdkReady = true;
        setStatus("Status: SDK Ready. Tap Connect.");
        log("MS SDK Initialized. Version: " + ms.getSDKVersion());
        pingServer();
    }

    // ==================== NETWORK ====================

    private static String normaliseUrl(String url) {
        url = url == null ? "" : url.trim();
        if (url.isEmpty()) url = DEFAULT_URL;
        if (!url.startsWith("http")) url = "http://" + url;
        if (!url.contains("/biometrics") && !url.contains("/api/")) {
            url = url.replaceAll("/+$", "") + "/biometrics";       // typed only the address -> add the path
        }
        return url;
    }

    private String pingUrl() {
        String u = serverUrl;
        int i = u.indexOf("/biometrics");
        return (i > 0 ? u.substring(0, i) : u.replaceAll("/+$", "")) + "/api/ping";
    }

    /** GET /api/ping: checks phone -> laptop without storing anything. */
    private void pingServer() {
        final String url = pingUrl();
        new Thread(() -> {
            try (Response r = httpClient.newCall(new Request.Builder().url(url).get().build()).execute()) {
                String body = r.body() != null ? r.body().string() : "";
                if (r.isSuccessful()) {
                    setServer("Server: reachable (" + time() + ")");
                    log("Ping OK -> " + body);
                } else {
                    setServer("Server: answered HTTP " + r.code() + " (old server.py? update it)");
                    log("Ping HTTP " + r.code() + " from " + url);
                }
            } catch (Exception e) {
                setServer("Server: NOT reachable - is server.py running and adb reverse done?");
                log("Ping FAIL -> " + url + " : " + e.getClass().getSimpleName() + ": " + e.getMessage());
            }
        }, "auraloop-ping").start();
    }

    /** Adds a reading to the send queue (main thread). */
    private void enqueue(int hr, long tsMs) {
        while (queue.size() >= MAX_QUEUE) {
            queue.pollFirst();
            dropped++;
        }
        queue.offerLast(new long[]{hr, tsMs});
        updateMetricsUI();
    }

    /** One background thread sends readings one by one, oldest first, and retries while offline. */
    private void startSender() {
        senderThread = new Thread(() -> {
            while (running) {
                long[] item;
                try {
                    item = queue.takeFirst();
                } catch (InterruptedException e) {
                    return;
                }
                if (System.currentTimeMillis() - item[1] > MAX_AGE_MS) {
                    dropped++;
                    updateMetricsUI();
                    continue;                                   // too old to be useful as live data
                }
                if (!sendNow((int) item[0], item[1])) {
                    queue.offerFirst(item);                     // keep order, retry after a pause
                    try {
                        Thread.sleep(2000);
                    } catch (InterruptedException e) {
                        return;
                    }
                }
            }
        }, "auraloop-sender");
        senderThread.start();
    }

    /** Returns false only when the server could not be reached (so the reading is retried). */
    private boolean sendNow(int hr, long tsMs) {
        try {
            JSONObject json = new JSONObject();
            json.put("hr", hr);
            json.put("timestamp", tsMs);                        // milliseconds; backend converts
            RequestBody body = RequestBody.create(json.toString(), JSON_TYPE);
            Request request = new Request.Builder().url(serverUrl).post(body).build();
            try (Response r = httpClient.newCall(request).execute()) {
                if (serverWasDown) {
                    serverWasDown = false;
                    log("Server reachable again; sending " + (queue.size() + 1) + " queued readings.");
                }
                if (r.isSuccessful()) {
                    sentOk++;
                    setServer("Server: OK, last sent " + hr + " bpm at " + time());
                } else {
                    String detail = r.body() != null ? r.body().string() : "";
                    log("Server rejected " + hr + " bpm: HTTP " + r.code() + " " + detail);
                }
                updateMetricsUI();
                return true;                                    // delivered (or rejected): don't retry
            }
        } catch (Exception e) {
            if (!serverWasDown) {
                serverWasDown = true;
                log("HTTP FAIL -> " + serverUrl + " : " + e.getClass().getSimpleName() + ": " + e.getMessage()
                        + " (keeping readings and retrying)");
            }
            setServer("Server: NOT reachable, " + queue.size() + " readings waiting");
            return false;
        }
    }

    // ==================== UI HELPERS ====================

    private static String time() {
        return new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date());
    }

    private void setStatus(String s) {
        runOnUiThread(() -> statusText.setText(s));
    }

    private void setServer(String s) {
        runOnUiThread(() -> serverText.setText(s));
    }

    private void log(String msg) {
        final String line = time() + "  " + msg;
        runOnUiThread(() -> {
            logLines.addLast(line);
            while (logLines.size() > 200) logLines.pollFirst();   // keep memory flat during long sessions
            logText.setText(TextUtils.join("\n", logLines));
            logScroll.post(() -> logScroll.fullScroll(ScrollView.FOCUS_DOWN));
        });
    }

    private void updateMetricsUI() {
        runOnUiThread(() -> metricsText.setText(
                "HR: " + (latestHr > 0 ? latestHr : "--") + " bpm\n"
                        + "sent " + sentOk + " | waiting " + queue.size() + " | dropped " + dropped));
    }

    private abstract static class SimpleWatcher implements TextWatcher {
        @Override
        public void beforeTextChanged(CharSequence s, int start, int count, int after) {
        }

        @Override
        public void onTextChanged(CharSequence s, int start, int before, int count) {
        }
    }

    // ==================== MSCallbacks ====================

    @Override
    public void onDeviceScanned(BluetoothDevice device) {
        log("Found device: [" + device.getAddress() + "]");
        if (WRISTBAND_MAC.equalsIgnoreCase(device.getAddress())) {     // only connect to OUR band
            ms.getBLEModule().stopScan();
            ms.getBLEModule().connect(device);
        }
    }

    @Override
    public void onConnectionStateChanged(int state) {
        if (state == BluetoothProfile.STATE_CONNECTED) {
            runOnUiThread(() -> {
                isConnected = true;
                handler.removeCallbacks(reconnectRunnable);
            });
            setStatus("Status: Connected!");
            log("Connected to wristband.");
        } else if (state == BluetoothProfile.STATE_DISCONNECTED) {
            runOnUiThread(() -> {
                isConnected = false;
                setupDone = false;
                if (wantConnection) {
                    setStatus("Status: Disconnected, reconnecting in " + (RECONNECT_DELAY_MS / 1000) + " s...");
                    handler.removeCallbacks(reconnectRunnable);
                    handler.postDelayed(reconnectRunnable, RECONNECT_DELAY_MS);
                } else {
                    setStatus("Status: Disconnected (tap Connect)");
                }
            });
            log("Disconnected.");
        }
    }

    @Override
    public void onFirmwareVersionRead(String version, boolean pair, boolean hrBp, boolean oxygen) {
        log("Firmware: " + version + " | hrBp=" + hrBp);
        ms.getBLEModule().startConnectionFlow();
        runOnUiThread(() -> {
            setupDone = true;
            lastHrAt = 0;
            lastTriggerAt = System.currentTimeMillis() - MEASURE_TIMEOUT_MS + 3000;   // first request ~3 s after setup
        });
    }

    @Override
    public void onHeartRateChanged(int hr) {
        final long now = System.currentTimeMillis();
        runOnUiThread(() -> {
            if (hr < MIN_HR || hr > MAX_HR) {
                log("Ignored implausible HR " + hr + " (band still measuring?)");
                return;
            }
            if (hr == lastSentHr && now - lastSentAt < 500) return;     // same value reported twice at once
            lastHrAt = now;
            latestHr = hr;
            lastSentHr = hr;
            lastSentAt = now;
            log("LIVE HR: " + hr + " bpm");
            enqueue(hr, now);
        });
    }

    // Remaining required interface callbacks (unused)
    @Override public void onStateAndStepsChanged(int state, int steps) {}
    @Override public void onServicesDiscovered(int state, boolean werun) {}
    @Override public void onRSSIRead(int rssi) {}
    @Override public void onBatteryRead(int percentage, int state) { log("Battery: " + percentage + "%"); }
    @Override public void onSelfieChanged() {}
    @Override public void onSedentaryChanged() {}
    @Override public void onBloodPressureChanged(int systolic, int diastolic) {}
    @Override public void onSyncHistories(String address, int state, int steps, long start) {}
    @Override public void onSyncCurrentState(String address, int state, int steps, long start, int far) {}
    @Override public void onBloodOxygenHistories(String s, int i, long l) {}
    @Override public void onSyncEnd() {}
    @Override public void onStartSync() {}
    @Override public void onHrSyncHistories(String address, int hr, long time) {}
    @Override public void onBpSyncHistories(String address, int systolic, int diastolic, long time) {}
    @Override public void onHrBpSyncEnd() {}
    @Override public void onVastAlarmNameSet(boolean b) {}
    @Override public void onVastAlarmTimeSet(boolean b) {}
    @Override public void onOTAChecked(boolean upgrade) {}
    @Override public void onWeRunConnected(boolean connected, String qr) {}
    @Override public void onMedicineSet(boolean success) {}
    @Override public void onBloodOxygen(int percent) {}
    @Override public void onOTADownloaded(boolean success) {}
    @Override public void onOTAStart() {}
    @Override public void onOTAProcess(float percent) {}
    @Override public void onOTAEnd() {}
}
