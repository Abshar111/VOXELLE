package com.example.myapplication; // <-- KEEP YOUR OWN PACKAGE NAME ON LINE 1

import android.Manifest;
import android.annotation.SuppressLint;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothProfile;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.speech.tts.TextToSpeech;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.view.View;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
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
 * AuraLoop band bridge + in-app dashboard.
 *   wristband --Bluetooth--> this phone --network--> laptop backend (server.py)
 *
 * Two tabs at the top:
 *   BAND       connect the wristband, set the server address, test the connection, send a test BPM
 *   DASHBOARD  the AuraLoop web app (index.html) in a WebView, loaded from the SAME server address
 *
 * Server address examples (type it once in the Band tab; the dashboard uses it too):
 *   USB cable + "adb reverse tcp:8000 tcp:8000"   http://127.0.0.1:8000
 *   laptop Mobile hotspot                         http://192.168.137.1:8000
 *   Cloudflare tunnel                             https://xxxx.trycloudflare.com
 * ("/biometrics" is added automatically for sending readings.)
 *
 * What it does for the backend:
 *  - asks the band for heart rate as often as the band allows;
 *  - sends readings ONE AT A TIME, IN ORDER, with millisecond timestamps, and queues them while offline;
 *  - reconnects to the band automatically and keeps the screen on;
 *  - "Test server connection" calls GET /api/ping (stores nothing);
 *  - "Send test BPM" posts one reading (labelled source "test") so you can trigger popups/alerts on demand.
 * The dashboard: helpline/ambulance buttons open the phone dialer, WhatsApp/web links open their apps,
 * and spoken alerts use the phone's text-to-speech (Android's WebView has no built-in speech).
 */
public class MainActivity extends AppCompatActivity implements MSCallbacks {

    private static final String DEFAULT_MAC = "BA:03:A4:69:4B:61";
    private static final String DEFAULT_URL = "http://127.0.0.1:8000/biometrics";

    private static final int DEFAULT_INTERVAL_S = 5;        // wanted gap between readings (editable on screen)
    private static final long MEASURE_TIMEOUT_MS = 25000;   // band gave nothing this long after a request -> ask again
    private static final long RECONNECT_DELAY_MS = 5000;    // wait before reconnecting after a drop
    private static final long MAX_AGE_MS = 60000;           // don't send readings older than this (backend expects live data)
    private static final int MAX_QUEUE = 120;               // cap on unsent readings kept while offline
    private static final int MIN_HR = 31, MAX_HR = 219;     // backend ignores <=30 and >=220 as noise
    private static final MediaType JSON_TYPE = MediaType.parse("application/json; charset=utf-8");

    /** Gives the web page a working speechSynthesis that speaks through Android's TextToSpeech. */
    private static final String SPEECH_SHIM =
            "(function(){if(!window.AndroidTTS||window.__auraTTS)return;window.__auraTTS=1;" +
            "window.SpeechSynthesisUtterance=function(t){this.text=t;this.rate=1;this.pitch=1;this.volume=1;this.voice=null};" +
            "var s={speak:function(u){AndroidTTS.speak(String(u&&u.text||''),Number(u&&u.rate||1))}," +
            "cancel:function(){AndroidTTS.stop()},getVoices:function(){return []},onvoiceschanged:null};" +
            "try{Object.defineProperty(window,'speechSynthesis',{value:s,configurable:true,writable:true})}" +
            "catch(e){window.speechSynthesis=s}})();";

    private MSSDK ms;
    private boolean sdkReady = false;

    private final OkHttpClient httpClient = new OkHttpClient.Builder()
            .connectTimeout(6, TimeUnit.SECONDS)
            .writeTimeout(6, TimeUnit.SECONDS)
            .readTimeout(6, TimeUnit.SECONDS)
            .build();
    private final Handler handler = new Handler(Looper.getMainLooper());

    // UI
    private TextView statusText, metricsText, serverText, logText;
    private EditText urlInput, intervalInput, macInput, testBpmInput;
    private ScrollView bandView;
    private WebView webView;
    private Button tabBand, tabDash, reloadBtn;
    private boolean dashboardShown = false;
    private String loadedDashUrl = null;
    private final ArrayDeque<String> logLines = new ArrayDeque<>();

    // Speech for the dashboard
    private TextToSpeech tts;
    private volatile boolean ttsReady = false;

    // Band state (main thread)
    private String wristbandMac = DEFAULT_MAC;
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
                log("Reconnecting to " + wristbandMac + "...");
                setStatus("Status: Reconnecting...");
                ms.getBLEModule().connect(wristbandMac);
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
        wristbandMac = prefs.getString("band_mac", DEFAULT_MAC);

        // ---- top tab bar
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        LinearLayout tabs = new LinearLayout(this);
        tabs.setOrientation(LinearLayout.HORIZONTAL);
        tabs.setPadding(16, 16, 16, 8);
        tabBand = new Button(this);
        tabBand.setText("Band");
        tabDash = new Button(this);
        tabDash.setText("Dashboard");
        reloadBtn = new Button(this);
        reloadBtn.setText("Reload");
        tabBand.setOnClickListener(v -> showBand());
        tabDash.setOnClickListener(v -> showDashboard(false));
        reloadBtn.setOnClickListener(v -> showDashboard(true));
        tabs.addView(tabBand, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        tabs.addView(tabDash, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        tabs.addView(reloadBtn, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        root.addView(tabs);

        // ---- Band tab (scrollable)
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(40, 20, 40, 40);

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
        urlLabel.setText("Server address (USB: http://127.0.0.1:8000 + adb reverse | laptop hotspot: http://192.168.137.1:8000 | tunnel: https://....trycloudflare.com)");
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

        // Wristband MAC (saved on the phone)
        TextView macLabel = new TextView(this);
        macLabel.setText("Wristband MAC address");
        LinearLayout macRow = new LinearLayout(this);
        macRow.setOrientation(LinearLayout.HORIZONTAL);
        macInput = new EditText(this);
        macInput.setSingleLine(true);
        macInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS);
        macInput.setText(wristbandMac);
        Button saveMacBtn = new Button(this);
        saveMacBtn.setText("Save MAC");
        saveMacBtn.setOnClickListener(v -> saveMac());
        macRow.addView(macInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        macRow.addView(saveMacBtn);

        Button connectBtn = new Button(this);
        connectBtn.setText("Connect Wristband");
        connectBtn.setOnClickListener(v -> {
            if (!sdkReady || ms == null) {
                log("SDK not ready yet. Grant the permissions first.");
                return;
            }
            wantConnection = true;
            log("Connecting directly to " + wristbandMac + "...");
            setStatus("Status: Connecting...");
            ms.getBLEModule().connect(wristbandMac);
        });

        Button testBtn = new Button(this);
        testBtn.setText("Test server connection");
        testBtn.setOnClickListener(v -> pingServer());

        // Test signal (one manual reading)
        TextView testLabel = new TextView(this);
        testLabel.setText("Test signal: BPM to send (31-219)");
        LinearLayout testRow = new LinearLayout(this);
        testRow.setOrientation(LinearLayout.HORIZONTAL);
        testBpmInput = new EditText(this);
        testBpmInput.setSingleLine(true);
        testBpmInput.setInputType(InputType.TYPE_CLASS_NUMBER);
        testBpmInput.setHint("e.g. 95");
        Button sendTestBtn = new Button(this);
        sendTestBtn.setText("Send test BPM");
        sendTestBtn.setOnClickListener(v -> sendTestBpm());
        testRow.addView(testBpmInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        testRow.addView(sendTestBtn);

        Button openDashBtn = new Button(this);
        openDashBtn.setText("Open dashboard");
        openDashBtn.setOnClickListener(v -> showDashboard(false));

        TextView logLabel = new TextView(this);
        logLabel.setText("Log (newest first)");
        logLabel.setPadding(0, 24, 0, 4);
        logText = new TextView(this);
        logText.setTextSize(12f);

        layout.addView(statusText);
        layout.addView(metricsText);
        layout.addView(serverText);
        layout.addView(urlLabel);
        layout.addView(urlInput);
        layout.addView(intervalLabel);
        layout.addView(intervalInput);
        layout.addView(macLabel);
        layout.addView(macRow);
        layout.addView(connectBtn);
        layout.addView(testBtn);
        layout.addView(testLabel);
        layout.addView(testRow);
        layout.addView(openDashBtn);
        layout.addView(logLabel);
        layout.addView(logText);

        bandView = new ScrollView(this);
        bandView.addView(layout);

        // ---- Dashboard tab (WebView)
        setupWebView();

        FrameLayout content = new FrameLayout(this);
        content.addView(bandView, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        content.addView(webView, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        root.addView(content, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
        showBand();

        tts = new TextToSpeech(this, status -> {
            ttsReady = status == TextToSpeech.SUCCESS;
            if (ttsReady) {
                tts.setLanguage(new Locale("en", "IN"));
            } else {
                log("Text-to-speech unavailable: dashboard voice alerts will be silent.");
            }
        });

        startSender();
        handler.post(hrPollRunnable);
        requestPermissionsAndInit();
    }

    @Override
    protected void onDestroy() {
        running = false;
        wantConnection = false;
        handler.removeCallbacksAndMessages(null);
        if (senderThread != null) senderThread.interrupt();
        if (tts != null) tts.shutdown();
        if (webView != null) webView.destroy();
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    @Override
    public void onBackPressed() {
        if (dashboardShown) {
            if (webView.canGoBack()) {
                webView.goBack();
            } else {
                showBand();
            }
            return;
        }
        super.onBackPressed();
    }

    // ==================== TABS & DASHBOARD ====================

    private void showBand() {
        dashboardShown = false;
        bandView.setVisibility(View.VISIBLE);
        webView.setVisibility(View.GONE);
        reloadBtn.setVisibility(View.GONE);
        tabBand.setEnabled(false);
        tabDash.setEnabled(true);
    }

    /** Opens the dashboard; loads it the first time, when the server address changed, or on Reload. */
    private void showDashboard(boolean forceReload) {
        dashboardShown = true;
        bandView.setVisibility(View.GONE);
        webView.setVisibility(View.VISIBLE);
        reloadBtn.setVisibility(View.VISIBLE);
        tabBand.setEnabled(true);
        tabDash.setEnabled(false);
        String url = baseUrl() + "/";
        if (forceReload || loadedDashUrl == null || !loadedDashUrl.equals(url)) {
            loadedDashUrl = url;
            log("Opening dashboard: " + url);
            webView.loadUrl(url);
        }
    }

    @SuppressLint({"SetJavaScriptEnabled", "JavascriptInterface"})
    private void setupWebView() {
        webView = new WebView(this);
        webView.setBackgroundColor(Color.WHITE);
        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);                    // the dashboard is a JavaScript app
        ws.setDomStorageEnabled(true);                    // remembered filters etc.
        ws.setMediaPlaybackRequiresUserGesture(false);    // calming sounds start from the "Play" tap
        ws.setLoadWithOverviewMode(true);
        ws.setUseWideViewPort(true);
        ws.setCacheMode(WebSettings.LOAD_NO_CACHE);       // always the latest index.html from the laptop
        webView.addJavascriptInterface(new SpeechBridge(), "AndroidTTS");
        webView.setWebChromeClient(new WebChromeClient());
        // CSV downloads (readings, sessions, convergence log) open in the phone's browser, which saves them
        webView.setDownloadListener((url, userAgent, contentDisposition, mimeType, length) -> {
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
            } catch (ActivityNotFoundException e) {
                log("No app can download " + url);
            }
        });
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return openOutside(request.getUrl());
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                view.evaluateJavascript(SPEECH_SHIM, null);
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) {
                    String why = error.getDescription() == null ? "" : error.getDescription().toString();
                    log("Dashboard FAIL -> " + request.getUrl() + " : " + why);
                    view.loadDataWithBaseURL(null, errorPage(request.getUrl().toString(), why), "text/html", "utf-8", null);
                    loadedDashUrl = null;                 // try again next time the tab is opened
                }
            }
        });
    }

    /** tel:, WhatsApp, maps and other websites open in their own apps; the dashboard stays in the app. */
    private boolean openOutside(Uri uri) {
        String scheme = uri.getScheme() == null ? "" : uri.getScheme();
        Uri base = Uri.parse(baseUrl());
        boolean sameServer = (scheme.equals("http") || scheme.equals("https"))
                && uri.getHost() != null && uri.getHost().equalsIgnoreCase(base.getHost()) && uri.getPort() == base.getPort();
        if (sameServer) {
            return false;
        }
        try {
            Intent i = new Intent(scheme.equals("tel") ? Intent.ACTION_DIAL : Intent.ACTION_VIEW, uri);
            startActivity(i);
        } catch (ActivityNotFoundException e) {
            log("No app can open " + uri);
        }
        return true;
    }

    private String errorPage(String url, String why) {
        return "<html><body style='font-family:sans-serif;padding:24px;color:#4a1730;background:#fff3f8'>"
                + "<h2>Can't open the dashboard</h2><p>" + TextUtils.htmlEncode(url) + "<br><small>" + TextUtils.htmlEncode(why) + "</small></p>"
                + "<ol><li>Check <b>python server.py</b> is running on the laptop.</li>"
                + "<li>Check the server address in the <b>Band</b> tab (Test server connection should say reachable).</li>"
                + "<li>Then tap <b>Reload</b>.</li></ol></body></html>";
    }

    /** Lets the web page speak (spoken alerts, elder-care voice) through Android's text-to-speech. */
    private class SpeechBridge {
        @JavascriptInterface
        public void speak(String text, double rate) {
            if (tts != null && ttsReady && text != null && !text.isEmpty()) {
                tts.setSpeechRate((float) Math.max(0.5, Math.min(1.5, rate)));
                tts.speak(text, TextToSpeech.QUEUE_ADD, null, "aura" + System.nanoTime());
            }
        }

        @JavascriptInterface
        public void stop() {
            if (tts != null) tts.stop();
        }
    }

    // ==================== PERMISSIONS & SDK ====================

    private void requestPermissionsAndInit() {
        List<String> perms = new ArrayList<>();
        perms.add(Manifest.permission.ACCESS_FINE_LOCATION);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            perms.add(Manifest.permission.BLUETOOTH_SCAN);
            perms.add(Manifest.permission.BLUETOOTH_CONNECT);
        }
        if (Build.VERSION.SDK_INT >= 37) {
            // Android 17+: apps need this to talk to the laptop on Wi-Fi/hotspot (192.168.x.x, 10.x.x.x).
            // Without it you get ERR_LOCAL_NETWORK_PERMISSION_MISSING / "NOT reachable" even though Chrome works.
            perms.add("android.permission.ACCESS_LOCAL_NETWORK");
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

    private void saveMac() {
        String mac = macInput.getText().toString().trim().toUpperCase(Locale.US);
        if (!mac.matches("([0-9A-F]{2}:){5}[0-9A-F]{2}")) {
            log("Invalid MAC address. Use the form AA:BB:CC:DD:EE:FF");
            return;
        }
        wristbandMac = mac;
        macInput.setText(mac);
        getSharedPreferences("auraloop", MODE_PRIVATE).edit().putString("band_mac", mac).apply();
        log("Saved wristband MAC: " + mac);
    }

    // ==================== NETWORK ====================

    private static String normaliseUrl(String url) {
        url = url == null ? "" : url.trim();
        if (url.isEmpty()) url = DEFAULT_URL;
        if (!url.startsWith("http")) {
            // tunnels (trycloudflare etc.) need https; local addresses (192.168.x.x, 127.0.0.1) use http
            url = (url.matches("^[0-9.]+(:[0-9]+)?(/.*)?$") || url.startsWith("localhost") ? "http://" : "https://") + url;
        }
        if (url.startsWith("http://") && url.contains(".trycloudflare.com")) {
            url = "https://" + url.substring(7);       // http here gets redirected and POSTs turn into GETs (HTTP 405)
        }
        if (!url.contains("/biometrics") && !url.contains("/api/")) {
            url = url.replaceAll("/+$", "") + "/biometrics";       // typed only the address -> add the path
        }
        return url;
    }

    /** Server address without a path, e.g. http://192.168.137.1:8000 */
    private String baseUrl() {
        String u = serverUrl;
        int i = u.indexOf("/biometrics");
        if (i < 0) i = u.indexOf("/api/");
        return (i > 0 ? u.substring(0, i) : u).replaceAll("/+$", "");
    }

    /** GET /api/ping: checks phone -> laptop without storing anything. */
    private void pingServer() {
        final String url = baseUrl() + "/api/ping";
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
                setServer("Server: NOT reachable - check server.py and the address");
                log("Ping FAIL -> " + url + " : " + e.getClass().getSimpleName() + ": " + e.getMessage());
            }
        }, "auraloop-ping").start();
    }

    /** Sends one manual reading (labelled source "test"); the backend treats it like a band reading. */
    private void sendTestBpm() {
        final int bpm;
        try {
            bpm = Integer.parseInt(testBpmInput.getText().toString().trim());
        } catch (NumberFormatException e) {
            log("Type a number between 31 and 219 first.");
            return;
        }
        if (bpm < MIN_HR || bpm > MAX_HR) {
            log("Test BPM must be between 31 and 219.");
            return;
        }
        final String url = baseUrl() + "/api/bpm";
        new Thread(() -> {
            try {
                JSONObject json = new JSONObject();
                json.put("bpm", bpm);
                json.put("ts", System.currentTimeMillis());
                json.put("source", "test");
                Request req = new Request.Builder().url(url).post(RequestBody.create(json.toString(), JSON_TYPE)).build();
                try (Response r = httpClient.newCall(req).execute()) {
                    log(r.isSuccessful() ? "Test BPM " + bpm + " sent." : "Test BPM rejected: HTTP " + r.code());
                }
            } catch (Exception e) {
                log("Test BPM FAIL -> " + url + " : " + e.getClass().getSimpleName() + ": " + e.getMessage());
            }
        }, "auraloop-test").start();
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

    /** Newest line first, so the latest result is always visible without scrolling. */
    private void log(String msg) {
        final String line = time() + "  " + msg;
        runOnUiThread(() -> {
            logLines.addFirst(line);
            while (logLines.size() > 80) logLines.pollLast();
            logText.setText(TextUtils.join("\n", logLines));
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
        if (wristbandMac.equalsIgnoreCase(device.getAddress())) {     // only connect to OUR band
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
