package jp.roomfit.capture;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.media.Image;
import android.net.Uri;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.util.Size;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.core.content.FileProvider;

import com.google.ar.core.ArCoreApk;
import com.google.ar.core.Camera;
import com.google.ar.core.CameraConfig;
import com.google.ar.core.CameraConfigFilter;
import com.google.ar.core.CameraIntrinsics;
import com.google.ar.core.Config;
import com.google.ar.core.Coordinates2d;
import com.google.ar.core.Frame;
import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingFailureReason;
import com.google.ar.core.TrackingState;
import com.google.ar.core.exceptions.CameraNotAvailableException;
import com.google.ar.core.exceptions.NotYetAvailableException;
import com.google.ar.core.exceptions.UnavailableApkTooOldException;
import com.google.ar.core.exceptions.UnavailableArcoreNotInstalledException;
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException;
import com.google.ar.core.exceptions.UnavailableSdkTooOldException;
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * RoomFit 撮影アプリ（ARCore）。
 *
 * 目的は 2 つ:
 *  1. この端末で ARCore が動くか、深度（通常・生・ハードウェア深度センサ）が取れるかを確かめる。
 *  2. 写真・カメラ姿勢・内部パラメータ・深度を、GL スレッドを止めずに同じ時刻の組として保存し、
 *     ZIP としてそのまま Web 版へ共有できるようにする。
 *
 * 保存する値の意味（座標・単位は docs/座標系と単位.md と揃える）:
 *  - 姿勢: ARCore の世界座標（右手系・Y が上＝重力の反対・単位 m）でのカメラの位置と向き。
 *          カメラ座標は OpenGL 規約（+X 右, +Y 上, -Z 前）。OpenCV 規約ではないので、取り込み側で変換する。
 *  - 内部パラメータ: 保存する画像（CPU 画像・センサーの向きのまま）に対する fx, fy, cx, cy [画素]。
 *  - 深度: uint16・リトルエンディアン・単位 mm。0 は「値なし」。画像と同じ向きで、解像度は低い。
 *  - 生深度の信頼度: uint8（0〜255）。誤差の大きさ [cm] ではない。
 */
public class MainActivity extends Activity implements GLSurfaceView.Renderer {
    private static final String TAG = "RoomFitProbe";
    private static final int MAX_KEYFRAMES = 90;
    /** 軽量版: 深度の計算を止め、ピントを固定し、写真の解像度を下げる。位置の追跡が処理の重さで乱れていないかを確かめるため。 */
    private static final boolean LITE = false;
    private static final float KEY_MOVE_M = 0.15f;
    private static final float KEY_ROT_DEG = 12f;
    private static final int MAX_CONSECUTIVE_ROT_ONLY = 2;

    // 室内での手ぶれを抑えるため、速さと回転の上限を厳しくする。
    private static final float MAX_SPEED_MPS = 0.5f;
    private static final float MAX_TURN_DPS = 35f;
    private static final float POSE_JUMP_M = 0.3f;
    private static final long MIN_SAVE_INTERVAL_NS = 300_000_000L;
    private static final long SETTLE_NS = 500_000_000L;
    /** Y 面タイル上位 25% のラプラシアン分散の下限。これ未満はぶれ・ピンボケとみなして自動保存を飛ばす。 */
    private static final double MIN_SHARPNESS = 35.0;
    private static final int HIST = 256;
    private static final long DEPTH_PROBE_INTERVAL_MS = 1500L;

    private GLSurfaceView glView;
    private TextView statusView;
    private TextView errorView;
    private Button recordButton;
    private Button shotButton;
    private Button shareButton;

    private final Object lock = new Object();
    private final Object recordLock = new Object();
    private final ExecutorService ioExecutor = Executors.newSingleThreadExecutor();
    private final AtomicInteger pendingSaves = new AtomicInteger(0);

    private Session session;
    private boolean installRequested;
    private boolean textureSet;
    private boolean depthAuto, depthRaw, hasHardwareDepth;
    private String availability = "?";
    private String cameraConfigNote = "";
    private String selectedCameraId;
    private int sensorOrientation = -1;
    private float[] lensDistortion;

    private int texId = -1, program, aPos, aUv;
    private final FloatBuffer ndc = floats(new float[]{-1, -1, 1, -1, -1, 1, 1, 1});
    private final FloatBuffer uv = floats(new float[8]);
    private int viewW, viewH;

    private long lastStatusMs, lastLogMs, lastDepthProbeMs;
    private String cachedDepthLine = "深度: 確認中…";
    private String cachedRawLine = "生の深度: 確認中…";

    private volatile boolean recording;
    private volatile boolean forceShot;
    private volatile CaptureSession activeSession;
    private volatile File lastCompletedDir;

    private volatile int saved;
    private volatile float totalTranslationM;
    private volatile boolean tooFast;
    private volatile boolean needWalkHint;
    private volatile long blurryHintUntilMs;

    private Pose lastKeyPose;
    private Pose lastTransKeyPose;
    private int consecutiveRotOnly;

    private final long[] histTs = new long[HIST];
    private final Pose[] histPose = new Pose[HIST];
    private long histN;
    private Pose prevPose;
    private long prevTs, lastSaveTs, stableSinceTs, lastBlurSkipTs;
    private int skippedFast, skippedBlurry, droppedBusy, jumps, segmentId;
    private boolean jumpSinceLastSave, hadTrackingLoss;

    /** 1 回の記録セッションを表す不変の保存先と、IO スレッド専用の書き出し済み ID 一覧。 */
    private static final class CaptureSession {
        final File dir;
        final List<String> writtenIds = new ArrayList<>();

        CaptureSession(File dir) {
            this.dir = dir;
        }
    }

    /** GL スレッドから高速コピーした YUV 420 888 の生バッファ。NV21 変換と JPEG 圧縮は IO スレッドで行う。 */
    private static final class YuvSnapshot {
        final int w, h;
        final byte[] y, u, v;
        final int yRowStride, uRowStride, uPixelStride, vRowStride, vPixelStride;

        YuvSnapshot(int w, int h, byte[] y, int yRowStride,
                    byte[] u, int uRowStride, int uPixelStride,
                    byte[] v, int vRowStride, int vPixelStride) {
            this.w = w;
            this.h = h;
            this.y = y;
            this.yRowStride = yRowStride;
            this.u = u;
            this.uRowStride = uRowStride;
            this.uPixelStride = uPixelStride;
            this.v = v;
            this.vRowStride = vRowStride;
            this.vPixelStride = vPixelStride;
        }
    }

    /** IO スレッドへ渡す 1 フレーム分の書き出しデータ。 */
    private static final class SaveTask {
        final CaptureSession session;
        final String id;
        final YuvSnapshot yuv;
        final byte[] depth16;
        final byte[] rawDepth16;
        final byte[] conf8;
        final String metaJson;

        SaveTask(CaptureSession session, String id, YuvSnapshot yuv,
                 byte[] depth16, byte[] rawDepth16, byte[] conf8, String metaJson) {
            this.session = session;
            this.id = id;
            this.yuv = yuv;
            this.depth16 = depth16;
            this.rawDepth16 = rawDepth16;
            this.conf8 = conf8;
            this.metaJson = metaJson;
        }
    }

    /** 履歴から補間（または最近傍）で求めた姿勢。 */
    private static final class InterpPose {
        final float[] t;
        final float[] q;
        final double diffMs;
        final double gapMs;
        final boolean interpolated;

        InterpPose(float[] t, float[] q, double diffMs, double gapMs, boolean interpolated) {
            this.t = t;
            this.q = q;
            this.diffMs = diffMs;
            this.gapMs = gapMs;
            this.interpolated = interpolated;
        }
    }

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        FrameLayout root = new FrameLayout(this);
        glView = new GLSurfaceView(this);
        glView.setPreserveEGLContextOnPause(true);
        glView.setEGLContextClientVersion(2);
        glView.setRenderer(this);
        glView.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        root.addView(glView, new FrameLayout.LayoutParams(-1, -1));

        // 状態表示は行数を固定し、文字量でカメラの表示領域が伸び縮みしないようにする
        statusView = new TextView(this);
        statusView.setLines(7);
        statusView.setTextSize(13);
        statusView.setTextColor(Color.WHITE);
        statusView.setBackgroundColor(0xB0000000);
        statusView.setPadding(24, 72, 24, 16);
        statusView.setText("準備しています…");
        root.addView(statusView, new FrameLayout.LayoutParams(-1, -2, Gravity.TOP));

        // エラーは通常の状態表示と分け、次に成功するまで消さない
        errorView = new TextView(this);
        errorView.setTextSize(15);
        errorView.setTextColor(Color.WHITE);
        errorView.setBackgroundColor(0xE0B3261E);
        errorView.setPadding(32, 32, 32, 32);
        errorView.setVisibility(View.GONE);
        FrameLayout.LayoutParams elp = new FrameLayout.LayoutParams(-1, -2, Gravity.CENTER);
        elp.setMargins(32, 0, 32, 0);
        root.addView(errorView, elp);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setBackgroundColor(0xB0000000);
        bar.setPadding(20, 16, 20, 72);

        recordButton = new Button(this);
        recordButton.setAllCaps(false);
        recordButton.setTextSize(13);
        recordButton.setText("記録を始める");
        recordButton.setOnClickListener(v -> toggleRecording());

        shotButton = new Button(this);
        shotButton.setAllCaps(false);
        shotButton.setTextSize(13);
        shotButton.setText("手動追加");
        shotButton.setEnabled(false);
        shotButton.setOnClickListener(v -> forceShot = true);

        shareButton = new Button(this);
        shareButton.setAllCaps(false);
        shareButton.setTextSize(13);
        shareButton.setText("ZIP共有");
        shareButton.setEnabled(false);
        shareButton.setOnClickListener(v -> shareLastCaptureZip());

        bar.addView(recordButton, new LinearLayout.LayoutParams(0, -2, 1.2f));
        bar.addView(shotButton, new LinearLayout.LayoutParams(0, -2, 1f));
        bar.addView(shareButton, new LinearLayout.LayoutParams(0, -2, 1f));
        root.addView(bar, new FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM));
        setContentView(root);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
            return;
        }
        startSession();
        glView.onResume();
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        if (results.length == 0 || results[0] != PackageManager.PERMISSION_GRANTED) {
            showError("カメラを使う許可がありません。\n設定 → アプリ → RoomFit 撮影 → 権限 で「カメラ」を許可してから、もう一度開いてください。");
        }
        // 許可された場合は、この後に呼ばれる onResume で開始する
    }

    private void startSession() {
        synchronized (lock) {
            try {
                if (session == null) {
                    availability = String.valueOf(ArCoreApk.getInstance().checkAvailability(this));
                    Log.i(TAG, "{\"event\":\"availability\",\"value\":\"" + availability + "\"}");
                    if (ArCoreApk.getInstance().requestInstall(this, !installRequested) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                        installRequested = true;
                        return;
                    }
                    Session s = new Session(this);
                    if (!LITE) {
                        chooseCameraConfig(s);
                    } else {
                        hasHardwareDepth = false;
                        selectedCameraId = s.getCameraConfig().getCameraId();
                        cameraConfigNote = "lite: default camera config";
                    }
                    queryCamera2Metadata(selectedCameraId);
                    Config c = new Config(s);
                    depthAuto = !LITE && s.isDepthModeSupported(Config.DepthMode.AUTOMATIC);
                    depthRaw = !LITE && s.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY);
                    c.setDepthMode(depthAuto ? Config.DepthMode.AUTOMATIC : depthRaw ? Config.DepthMode.RAW_DEPTH_ONLY : Config.DepthMode.DISABLED);
                    c.setFocusMode(LITE ? Config.FocusMode.FIXED : Config.FocusMode.AUTO);
                    c.setUpdateMode(Config.UpdateMode.LATEST_CAMERA_IMAGE);
                    c.setPlaneFindingMode(Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL);
                    s.configure(c);
                    session = s;
                    textureSet = false;
                    histN = 0;
                    Log.i(TAG, new JSONObject().put("event", "session")
                            .put("depthAuto", depthAuto).put("depthRaw", depthRaw)
                            .put("hasHardwareDepth", hasHardwareDepth)
                            .put("sensorOrientation", sensorOrientation)
                            .put("cameraConfig", cameraConfigNote)
                            .put("model", Build.MODEL).put("android", Build.VERSION.RELEASE).toString());
                }
                session.resume();
                hideError();
            } catch (UnavailableArcoreNotInstalledException | UnavailableUserDeclinedInstallationException e) {
                fail("ARCore（Google Play Services for AR）が入っていないため、撮影を始められません。Google Play から入れてください。", e);
            } catch (UnavailableApkTooOldException e) {
                fail("ARCore（Google Play Services for AR）が古いため使えません。Google Play で更新してください。", e);
            } catch (UnavailableSdkTooOldException e) {
                fail("このアプリが古く、端末の ARCore と合いません。アプリを更新してください。", e);
            } catch (UnavailableDeviceNotCompatibleException e) {
                fail("この端末は ARCore に対応していません。写真アップロードでの復元は RoomFit の Web 版から利用できます。", e);
            } catch (CameraNotAvailableException e) {
                fail("カメラを使えませんでした。ほかのアプリがカメラを使っていないか確認し、もう一度開いてください。", e);
            } catch (Exception e) {
                fail("撮影の準備に失敗しました。アプリを開き直してください。", e);
            }
        }
    }

    /**
     * CPU 画像（保存する写真）の設定を選ぶ。
     * ハードウェア深度センサ（REQUIRE_AND_USE）に対応していればそれを優先し、無ければ通常設定へフォールバック。
     * 室内の露光を稼ぐため 30fps を優先し、その中から幅 1920 までで最大解像度の設定を選ぶ。
     */
    private void chooseCameraConfig(Session s) throws Exception {
        List<CameraConfig> allList = s.getSupportedCameraConfigs(new CameraConfigFilter(s));
        JSONArray all = new JSONArray();
        for (CameraConfig cc : allList) {
            Size im = cc.getImageSize();
            all.put(im.getWidth() + "x" + im.getHeight()
                    + "/tex" + cc.getTextureSize().getWidth() + "x" + cc.getTextureSize().getHeight()
                    + "/depthSensor=" + cc.getDepthSensorUsage()
                    + "/fps" + cc.getFpsRange());
        }
        Log.i(TAG, new JSONObject().put("event", "cameraConfigs").put("list", all).toString());

        CameraConfigFilter hwFilter = new CameraConfigFilter(s);
        hwFilter.setDepthSensorUsage(EnumSet.of(CameraConfig.DepthSensorUsage.REQUIRE_AND_USE));
        List<CameraConfig> hwDepthList = s.getSupportedCameraConfigs(hwFilter);

        CameraConfig best = pickBestConfig(hwDepthList);
        if (best == null) {
            best = pickBestConfig(allList);
        }
        if (best != null) {
            s.setCameraConfig(best);
            selectedCameraId = best.getCameraId();
            cameraConfigNote = best.getImageSize().getWidth() + "x" + best.getImageSize().getHeight()
                    + " " + best.getFpsRange().getUpper() + "fps depthSensor=" + best.getDepthSensorUsage();
        } else {
            selectedCameraId = s.getCameraConfig().getCameraId();
        }
        CameraConfig activeCfg = best != null ? best : s.getCameraConfig();
        hasHardwareDepth = activeCfg != null && activeCfg.getDepthSensorUsage() == CameraConfig.DepthSensorUsage.REQUIRE_AND_USE;
    }

    private static CameraConfig pickBestConfig(List<CameraConfig> list) {
        if (list == null || list.isEmpty()) return null;
        CameraConfig best30 = null;
        CameraConfig bestAny = null;
        for (CameraConfig cc : list) {
            Size im = cc.getImageSize();
            if (im.getWidth() > 1920) continue;
            int area = im.getWidth() * im.getHeight();
            if (bestAny == null || area > bestAny.getImageSize().getWidth() * bestAny.getImageSize().getHeight()) {
                bestAny = cc;
            }
            if (cc.getFpsRange().getUpper() <= 30) {
                if (best30 == null || area > best30.getImageSize().getWidth() * best30.getImageSize().getHeight()) {
                    best30 = cc;
                }
            }
        }
        return best30 != null ? best30 : bestAny;
    }

    /** Camera2 からセンサーの向きとレンズ歪み係数を取得する（session.json に記録するため）。 */
    private void queryCamera2Metadata(String cameraId) {
        sensorOrientation = -1;
        lensDistortion = null;
        try {
            CameraManager cm = (CameraManager) getSystemService(CAMERA_SERVICE);
            if (cm == null) return;
            String id = cameraId;
            if (id == null) {
                for (String cid : cm.getCameraIdList()) {
                    Integer facing = cm.getCameraCharacteristics(cid).get(CameraCharacteristics.LENS_FACING);
                    if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                        id = cid;
                        break;
                    }
                }
            }
            if (id == null) return;
            CameraCharacteristics chars = cm.getCameraCharacteristics(id);
            Integer ori = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
            if (ori != null) sensorOrientation = ori;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                float[] dist = chars.get(CameraCharacteristics.LENS_DISTORTION);
                if (dist != null && dist.length > 0) {
                    lensDistortion = dist.clone();
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "camera2 metadata unavailable", e);
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        // バックグラウンドへ移るときは記録を止めて、それまでの分を確実に書き出す
        if (recording) stopRecording("アプリが背面に移ったため、記録を止めました。");
        glView.onPause();
        synchronized (lock) {
            if (session != null) session.pause();
        }
    }

    @Override
    protected void onDestroy() {
        synchronized (lock) {
            if (session != null) {
                session.close();
                session = null;
            }
        }
        ioExecutor.shutdown();
        try {
            ioExecutor.awaitTermination(3, TimeUnit.SECONDS);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
        super.onDestroy();
    }

    // ------------------------------------------------------------------ 記録

    private void toggleRecording() {
        synchronized (recordLock) {
            if (recording) {
                stopRecordingLocked(null);
                return;
            }
            File base = getExternalFilesDir("captures");
            if (base == null) {
                showError("保存先を用意できませんでした。端末の空き容量を確認してください。");
                return;
            }
            File dir = new File(base, new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date()));
            if (!dir.mkdirs()) {
                showError("保存先を作れませんでした。端末の空き容量を確認してください。");
                return;
            }
            activeSession = new CaptureSession(dir);
            saved = 0;
            totalTranslationM = 0f;
            lastKeyPose = null;
            lastTransKeyPose = null;
            consecutiveRotOnly = 0;
            prevPose = null;
            prevTs = 0;
            lastSaveTs = 0;
            stableSinceTs = 0;
            lastBlurSkipTs = 0;
            skippedFast = 0;
            skippedBlurry = 0;
            droppedBusy = 0;
            jumps = 0;
            segmentId = 0;
            jumpSinceLastSave = false;
            hadTrackingLoss = false;
            tooFast = false;
            needWalkHint = false;
            blurryHintUntilMs = 0;
            forceShot = false;
            recording = true;
            recordButton.setText("記録を終える");
            shotButton.setEnabled(true);
            shareButton.setEnabled(false);
        }
    }

    private void stopRecording(String note) {
        synchronized (recordLock) {
            stopRecordingLocked(note);
        }
    }

    private void stopRecordingLocked(String note) {
        if (!recording) return;
        recording = false;
        forceShot = false;
        final CaptureSession finished = activeSession;
        activeSession = null;
        final int snapSkippedFast = skippedFast;
        final int snapSkippedBlurry = skippedBlurry;
        final int snapDroppedBusy = droppedBusy;
        final int snapJumps = jumps;
        final int snapSaved = saved;
        final float snapTotalTrans = totalTranslationM;
        final String msg = note;

        runOnUiThread(() -> {
            recordButton.setText("記録を始める");
            shotButton.setEnabled(false);
            shareButton.setEnabled(false);
        });

        if (finished == null) return;

        // 先にキューへ入れた全フレームの書き出し完了後に session.json を書く（単一スレッド Executor で順序保証）
        try {
            ioExecutor.execute(() -> {
                try {
                    JSONObject meta = new JSONObject();
                    meta.put("format", "roomfit-capture/1");
                    meta.put("device", Build.MANUFACTURER + " " + Build.MODEL);
                    meta.put("android", Build.VERSION.RELEASE);
                    meta.put("arcoreAvailability", availability);
                    meta.put("depthAuto", depthAuto).put("depthRaw", depthRaw);
                    meta.put("hasHardwareDepth", hasHardwareDepth);
                    meta.put("sensorOrientation", sensorOrientation);
                    if (lensDistortion != null) {
                        JSONArray ld = new JSONArray();
                        for (float v : lensDistortion) ld.put((double) v);
                        meta.put("lensDistortion", ld);
                    }
                    meta.put("cameraConfig", cameraConfigNote);
                    meta.put("world", "ARCore world: right-handed, +Y up (gravity), meters");
                    meta.put("cameraFrame", "OpenGL: +X right, +Y up, -Z forward (NOT OpenCV)");
                    meta.put("pose", "camera-to-world. t=[x,y,z] m, q=[x,y,z,w]");
                    meta.put("intrinsics", "pixels, for the saved JPEG (sensor orientation, not rotated for display)");
                    meta.put("depth", "uint16 little-endian, millimeters, 0=no value, same orientation as the JPEG");
                    meta.put("confidence", "uint8 0..255 for raw depth; not an error in cm");
                    meta.put("rawPose", "rawT/rawQ = pose interpolated (SLERP+linear) or nearest to rawTimestampNs (use with rawdepth16). rawPoseDiffMs = distance to nearest tracked sample");
                    meta.put("skippedTooFast", snapSkippedFast)
                            .put("skippedBlurry", snapSkippedBlurry)
                            .put("droppedBusy", snapDroppedBusy)
                            .put("poseJumps", snapJumps)
                            .put("totalTranslationM", Math.round(snapTotalTrans * 1000.0) / 1000.0);
                    JSONArray frameIndex = new JSONArray();
                    for (String id : finished.writtenIds) frameIndex.put(id);
                    meta.put("frames", frameIndex);
                    write(new File(finished.dir, "session.json"), meta.toString(1).getBytes(StandardCharsets.UTF_8));
                    final int writtenCount = finished.writtenIds.size();
                    lastCompletedDir = writtenCount > 0 ? finished.dir : null;
                    runOnUiThread(() -> {
                        if (!recording && lastCompletedDir != null) shareButton.setEnabled(true);
                        if (msg != null) showError(msg + "\n（" + writtenCount + " 枚を保存済み）");
                    });
                    Log.i(TAG, "{\"event\":\"recordingStopped\",\"saved\":" + writtenCount + ",\"dir\":\"" + finished.dir.getName() + "\"}");
                } catch (Exception e) {
                    Log.e(TAG, "session.json", e);
                    String errText = "記録のまとめを書き出せませんでした。写真は残っています。";
                    if (msg != null) errText = msg + "\n（" + snapSaved + " 枚を保存済み）\n" + errText;
                    showError(errText);
                }
            });
        } catch (RejectedExecutionException e) {
            Log.w(TAG, "ioExecutor already shut down while writing session.json", e);
        }
    }

    private void shareLastCaptureZip() {
        final File dir = lastCompletedDir;
        if (dir == null || !dir.isDirectory()) {
            showError("共有できる撮影データがありません。先に記録を終えてください。");
            return;
        }
        shareButton.setEnabled(false);
        shareButton.setText("ZIP作成中…");
        try {
            ioExecutor.execute(() -> {
                try {
                    File exportDir = new File(getCacheDir(), "exports");
                    if (!exportDir.exists() && !exportDir.mkdirs()) {
                        throw new IllegalStateException("export dir unavailable");
                    }
                    File zipFile = new File(exportDir, "roomfit_" + dir.getName() + ".zip");
                    zipDirectory(dir, zipFile);
                    Uri uri = FileProvider.getUriForFile(MainActivity.this, getPackageName() + ".fileprovider", zipFile);
                    Intent send = new Intent(Intent.ACTION_SEND);
                    send.setType("application/zip");
                    send.putExtra(Intent.EXTRA_STREAM, uri);
                    send.putExtra(Intent.EXTRA_SUBJECT, zipFile.getName());
                    send.setClipData(ClipData.newRawUri("", uri));
                    send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    runOnUiThread(() -> {
                        shareButton.setText("ZIP共有");
                        if (!recording) shareButton.setEnabled(true);
                        startActivity(Intent.createChooser(send, "撮影データ (ZIP) を共有"));
                    });
                } catch (Exception e) {
                    Log.e(TAG, "zip share failed", e);
                    runOnUiThread(() -> {
                        shareButton.setText("ZIP共有");
                        if (!recording) shareButton.setEnabled(true);
                        showError("ZIP の作成または共有に失敗しました。端末の空き容量を確認してください。");
                    });
                }
            });
        } catch (RejectedExecutionException e) {
            shareButton.setText("ZIP共有");
            if (!recording) shareButton.setEnabled(true);
        }
    }

    private static void zipDirectory(File sourceDir, File zipFile) throws Exception {
        File[] files = sourceDir.listFiles();
        if (files == null || files.length == 0) {
            throw new IllegalStateException("no files to zip");
        }
        Arrays.sort(files, (a, b) -> a.getName().compareTo(b.getName()));
        byte[] buf = new byte[65536];
        try (ZipOutputStream zos = new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(zipFile)))) {
            for (File f : files) {
                if (!f.isFile()) continue;
                zos.putNextEntry(new ZipEntry(f.getName()));
                try (BufferedInputStream bis = new BufferedInputStream(new FileInputStream(f))) {
                    int n;
                    while ((n = bis.read(buf)) > 0) {
                        zos.write(buf, 0, n);
                    }
                }
                zos.closeEntry();
            }
        }
    }

    private static float rotationDeg(Pose a, Pose b) {
        float[] q = a.inverse().compose(b).getRotationQuaternion();
        return (float) Math.toDegrees(2 * Math.acos(Math.min(1.0, Math.abs(q[3]))));
    }

    private static float distance(Pose a, Pose b) {
        float dx = a.tx() - b.tx(), dy = a.ty() - b.ty(), dz = a.tz() - b.tz();
        return (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    private void recordPoseHistory(long ts, Pose pose) {
        if (histN > 0) {
            int lastSlot = (int) ((histN - 1) % HIST);
            if (histTs[lastSlot] == ts) return;
            // 大きく位置が飛んだときは履歴をリセットし、飛びをまたいだ補間を防ぐ
            if (ts < histTs[lastSlot] || distance(histPose[lastSlot], pose) > POSE_JUMP_M) {
                histN = 0;
            }
        }
        int slot = (int) (histN % HIST);
        histTs[slot] = ts;
        histPose[slot] = pose;
        histN++;
    }

    /** 履歴から targetTs に最も近い区間を探し、並進は線形・回転は SLERP で補間した姿勢を返す。 */
    private InterpPose interpolateHistPose(long targetTs) {
        int count = (int) Math.min(histN, HIST);
        if (count == 0) return null;
        long oldestIndex = histN - count;
        int loSlot = -1;
        int hiSlot = -1;
        for (int k = 0; k < count; k++) {
            int slot = (int) ((oldestIndex + k) % HIST);
            long t = histTs[slot];
            if (t <= targetTs) loSlot = slot;
            if (t >= targetTs) {
                hiSlot = slot;
                break;
            }
        }
        if (loSlot < 0) {
            // 履歴の先頭（追跡再開・ジャンプ直後）より古い深度は別セグメントの可能性があるため補間しない
            double diffMs = Math.abs(histTs[hiSlot] - targetTs) / 1e6;
            if (count < HIST && diffMs > 5.0) return null;
            Pose p = histPose[hiSlot];
            return new InterpPose(p.getTranslation(), p.getRotationQuaternion(), diffMs, diffMs, false);
        }
        if (hiSlot < 0) {
            Pose p = histPose[loSlot];
            double diffMs = Math.abs(targetTs - histTs[loSlot]) / 1e6;
            return new InterpPose(p.getTranslation(), p.getRotationQuaternion(), diffMs, diffMs, false);
        }
        if (loSlot == hiSlot || histTs[hiSlot] == histTs[loSlot]) {
            Pose p = histPose[loSlot];
            return new InterpPose(p.getTranslation(), p.getRotationQuaternion(), 0.0, 0.0, false);
        }
        long spanNs = histTs[hiSlot] - histTs[loSlot];
        double gapMs = spanNs / 1e6;
        long dLo = targetTs - histTs[loSlot];
        long dHi = histTs[hiSlot] - targetTs;
        double nearestDiffMs = Math.min(dLo, dHi) / 1e6;
        if (gapMs > 250.0) {
            int nearSlot = dLo <= dHi ? loSlot : hiSlot;
            Pose p = histPose[nearSlot];
            return new InterpPose(p.getTranslation(), p.getRotationQuaternion(), nearestDiffMs, gapMs, false);
        }
        float alpha = (float) ((double) dLo / (double) spanNs);
        Pose p0 = histPose[loSlot];
        Pose p1 = histPose[hiSlot];
        float[] t0 = p0.getTranslation(), t1 = p1.getTranslation();
        float[] t = new float[]{
                t0[0] + (t1[0] - t0[0]) * alpha,
                t0[1] + (t1[1] - t0[1]) * alpha,
                t0[2] + (t1[2] - t0[2]) * alpha
        };
        float[] q = slerp(p0.getRotationQuaternion(), p1.getRotationQuaternion(), alpha);
        return new InterpPose(t, q, nearestDiffMs, gapMs, true);
    }

    private static float[] slerp(float[] q0, float[] q1, float alpha) {
        double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
        double s1 = 1.0;
        if (dot < 0.0) {
            dot = -dot;
            s1 = -1.0;
        }
        double w0, w1;
        if (dot > 0.9995) {
            w0 = 1.0 - alpha;
            w1 = alpha;
        } else {
            double theta = Math.acos(Math.min(1.0, dot));
            double sinT = Math.sin(theta);
            w0 = Math.sin((1.0 - alpha) * theta) / sinT;
            w1 = Math.sin(alpha * theta) / sinT;
        }
        float[] out = new float[4];
        double normSq = 0.0;
        for (int i = 0; i < 4; i++) {
            double v = w0 * q0[i] + w1 * (s1 * q1[i]);
            out[i] = (float) v;
            normSq += v * v;
        }
        float inv = (float) (1.0 / Math.sqrt(Math.max(normSq, 1e-12)));
        for (int i = 0; i < 4; i++) out[i] *= inv;
        return out;
    }

    /**
     * GL スレッド上で高速に計算する Y 面ラプラシアン分散（4×4 タイルの上位 25% 平均）。
     * 白壁が多い部屋でも扉や家具の縁がシャープなら通し、手ぶれ・ピンボケ時は全体が落ちるため除外できる。
     */
    private static double computeYSharpness(Image im) {
        int w = im.getWidth(), h = im.getHeight();
        if (w < 4 || h < 4) return MIN_SHARPNESS;
        Image.Plane yP = im.getPlanes()[0];
        ByteBuffer yb = yP.getBuffer().duplicate();
        int rs = yP.getRowStride();
        int step = Math.max(2, Math.min(w, h) / 120);
        double[] tileSum = new double[16];
        double[] tileSumSq = new double[16];
        int[] tileN = new int[16];
        for (int y = 1; y < h - 1; y += step) {
            int row = y * rs;
            int ty = Math.min(3, (y * 4) / h) * 4;
            for (int x = 1; x < w - 1; x += step) {
                int c = yb.get(row + x) & 0xFF;
                int l = yb.get(row + x - 1) & 0xFF;
                int r = yb.get(row + x + 1) & 0xFF;
                int u = yb.get(row - rs + x) & 0xFF;
                int d = yb.get(row + rs + x) & 0xFF;
                int lap = 4 * c - l - r - u - d;
                int tid = ty + Math.min(3, (x * 4) / w);
                tileSum[tid] += lap;
                tileSumSq[tid] += (double) lap * lap;
                tileN[tid]++;
            }
        }
        double[] vars = new double[16];
        int validTiles = 0;
        for (int i = 0; i < 16; i++) {
            if (tileN[i] > 0) {
                double m = tileSum[i] / tileN[i];
                vars[validTiles++] = Math.max(0.0, tileSumSq[i] / tileN[i] - m * m);
            }
        }
        if (validTiles == 0) return 0.0;
        Arrays.sort(vars, 0, validTiles);
        int topK = Math.max(1, validTiles / 4);
        double sumTop = 0.0;
        for (int i = validTiles - topK; i < validTiles; i++) sumTop += vars[i];
        return sumTop / topK;
    }

    /** 追跡できているときだけ、前の保存から十分動いた鮮明な場面をバックグラウンドで保存する。 */
    private void maybeSave(Frame frame, Camera cam) {
        if (cam.getTrackingState() != TrackingState.TRACKING) {
            // 追跡が外れたら速度・安定タイマを初期化し、復帰後に 0.5 秒落ち着くまで保存しない
            forceShot = false;
            prevPose = null;
            prevTs = 0;
            stableSinceTs = 0;
            tooFast = false;
            if (saved > 0) hadTrackingLoss = true;
            return;
        }
        Pose pose = cam.getPose();
        long ts = frame.getTimestamp();
        if (hadTrackingLoss) {
            segmentId++;
            hadTrackingLoss = false;
        }
        if (prevPose == null) {
            prevPose = pose;
            prevTs = ts;
            if (stableSinceTs == 0) stableSinceTs = ts;
            return;
        }
        if (ts <= prevTs) return;

        float dt = (ts - prevTs) / 1e9f;
        float stepDist = distance(prevPose, pose);
        float speed = stepDist / dt;
        float turn = rotationDeg(prevPose, pose) / dt;
        if (stepDist > POSE_JUMP_M) {
            jumps++;
            segmentId++;
            jumpSinceLastSave = true;
            stableSinceTs = ts;
            if (jumps == 1) {
                showError("位置の追跡が飛びました。この記録は形が崩れている可能性があります。\n「記録を終える」を押して、撮り直してください。\n（壁から 1.5m 以上離れ、模様のある所が画面に入るように、ゆっくり動かすと起きにくくなります）");
            }
        }
        prevPose = pose;
        prevTs = ts;

        if (speed > MAX_SPEED_MPS || turn > MAX_TURN_DPS) {
            stableSinceTs = ts;
            if (!tooFast) skippedFast++;
            tooFast = true;
            return;
        }
        if (stableSinceTs == 0) stableSinceTs = ts;
        if (ts - stableSinceTs < SETTLE_NS) return;
        tooFast = false;

        boolean manual = forceShot;
        float moveFromLast = lastKeyPose == null ? Float.MAX_VALUE : distance(lastKeyPose, pose);
        float rotFromLast = lastKeyPose == null ? Float.MAX_VALUE : rotationDeg(lastKeyPose, pose);
        float moveFromTrans = lastTransKeyPose == null ? Float.MAX_VALUE : distance(lastTransKeyPose, pose);
        boolean translated = lastKeyPose == null || moveFromLast >= KEY_MOVE_M || moveFromTrans >= KEY_MOVE_M;
        boolean rotated = lastKeyPose == null || rotFromLast >= KEY_ROT_DEG;

        if (!manual) {
            if (!translated && !rotated) return;
            if (!translated && consecutiveRotOnly >= MAX_CONSECUTIVE_ROT_ONLY) {
                needWalkHint = true;
                return;
            }
        }
        if (ts - lastSaveTs < MIN_SAVE_INTERVAL_NS) return;

        // IO スレッドが混雑していればキーフレームを落とし、session.update() を絶対に止めない
        if (pendingSaves.get() >= (manual ? 2 : 1)) {
            if (!manual) droppedBusy++;
            return;
        }

        final CaptureSession curSession = activeSession;
        if (curSession == null) return;
        if (saved >= MAX_KEYFRAMES) {
            stopRecording("1 回の記録は " + MAX_KEYFRAMES + " 枚までです。記録を止めました。");
            return;
        }

        try {
            YuvSnapshot yuv;
            long imageTs;
            double sharpness;
            try (Image im = frame.acquireCameraImage()) {
                sharpness = computeYSharpness(im);
                if (!manual && sharpness < MIN_SHARPNESS) {
                    if (ts - lastBlurSkipTs > MIN_SAVE_INTERVAL_NS) {
                        skippedBlurry++;
                        lastBlurSkipTs = ts;
                    }
                    blurryHintUntilMs = System.currentTimeMillis() + 1800L;
                    return;
                }
                imageTs = im.getTimestamp();
                yuv = snapshotYuv(im);
            }

            forceShot = false;
            lastSaveTs = ts;
            String id = String.format(Locale.US, "%03d", saved);

            JSONObject j = new JSONObject();
            j.put("id", id).put("timestampNs", ts);
            j.put("imageTimestampNs", imageTs);
            j.put("tracking", String.valueOf(cam.getTrackingState()))
                    .put("failure", String.valueOf(cam.getTrackingFailureReason()))
                    .put("lite", LITE);
            j.put("jump", jumpSinceLastSave);
            j.put("segmentId", segmentId);
            j.put("sharpness", Math.round(sharpness * 10.0) / 10.0);

            float[] t = pose.getTranslation(), q = pose.getRotationQuaternion();
            j.put("t", new JSONArray(new double[]{t[0], t[1], t[2]}));
            j.put("q", new JSONArray(new double[]{q[0], q[1], q[2], q[3]}));
            CameraIntrinsics in = cam.getImageIntrinsics();
            j.put("fx", in.getFocalLength()[0]).put("fy", in.getFocalLength()[1]);
            j.put("cx", in.getPrincipalPoint()[0]).put("cy", in.getPrincipalPoint()[1]);
            j.put("w", in.getImageDimensions()[0]).put("h", in.getImageDimensions()[1]);

            byte[] depthBytes = null;
            if (depthAuto) {
                try (Image d = frame.acquireDepthImage16Bits()) {
                    depthBytes = plane(d, 2);
                    int[] ds = depthStats(d);
                    cachedDepthLine = String.format(Locale.US, "画面中央までの距離: %.2f m（深度 %dx%d、値あり %d%%）", ds[0] / 1000f, ds[2], ds[3], ds[1]);
                    j.put("depthW", d.getWidth()).put("depthH", d.getHeight()).put("depthTimestampNs", d.getTimestamp());
                } catch (NotYetAvailableException e) {
                    j.put("depthMissing", true);
                }
            }

            byte[] rawDepthBytes = null;
            byte[] confBytes = null;
            if (depthAuto || depthRaw) {
                try (Image d = frame.acquireRawDepthImage16Bits(); Image c = frame.acquireRawDepthConfidenceImage()) {
                    long rawTs = d.getTimestamp();
                    long confTs = c.getTimestamp();
                    boolean matched = (rawTs == confTs) && (d.getWidth() == c.getWidth()) && (d.getHeight() == c.getHeight());
                    if (!matched) {
                        j.put("rawDepthConfMismatch", true);
                        j.put("rawTimestampNs", rawTs);
                        j.put("rawConfTimestampNs", confTs);
                    } else {
                        rawDepthBytes = plane(d, 2);
                        confBytes = plane(c, 1);
                        int[] rs = depthStats(d);
                        int confCenter = c.getPlanes()[0].getBuffer().duplicate()
                                .get((c.getHeight() / 2) * c.getPlanes()[0].getRowStride() + c.getWidth() / 2) & 0xFF;
                        cachedRawLine = rs[0] == 0
                                ? String.format(Locale.US, "生の深度: 中央は値なし（値あり %d%%）", rs[1])
                                : String.format(Locale.US, "生の深度: 中央 %.2f m、信頼度 %d/255（値あり %d%%）", rs[0] / 1000f, confCenter, rs[1]);
                        j.put("rawW", d.getWidth()).put("rawH", d.getHeight()).put("rawTimestampNs", rawTs);
                        InterpPose ip = interpolateHistPose(rawTs);
                        if (ip != null) {
                            j.put("rawT", new JSONArray(new double[]{ip.t[0], ip.t[1], ip.t[2]}));
                            j.put("rawQ", new JSONArray(new double[]{ip.q[0], ip.q[1], ip.q[2], ip.q[3]}));
                            j.put("rawPoseDiffMs", ip.diffMs);
                            j.put("rawPoseGapMs", ip.gapMs);
                            j.put("rawPoseInterpolated", ip.interpolated);
                        }
                    }
                } catch (NotYetAvailableException e) {
                    j.put("rawDepthMissing", true);
                }
            }

            final SaveTask task = new SaveTask(curSession, id, yuv, depthBytes, rawDepthBytes, confBytes, j.toString());
            synchronized (recordLock) {
                if (!recording || activeSession != curSession) return;
                pendingSaves.incrementAndGet();
                try {
                    ioExecutor.execute(() -> runSaveTask(task));
                } catch (RejectedExecutionException e) {
                    pendingSaves.decrementAndGet();
                    return;
                }
                if (lastKeyPose != null) {
                    totalTranslationM += distance(lastKeyPose, pose);
                }
                if (lastTransKeyPose == null || translated) {
                    lastTransKeyPose = pose;
                    consecutiveRotOnly = 0;
                    needWalkHint = false;
                } else {
                    consecutiveRotOnly++;
                    if (consecutiveRotOnly >= MAX_CONSECUTIVE_ROT_ONLY) {
                        needWalkHint = true;
                    }
                }
                jumpSinceLastSave = false;
                lastKeyPose = pose;
                saved++;
                if (saved >= MAX_KEYFRAMES) {
                    stopRecordingLocked("1 回の記録は " + MAX_KEYFRAMES + " 枚までです。記録を止めました。");
                }
            }
        } catch (NotYetAvailableException e) {
            // カメラ画像がまだ届いていないだけ。次のフレームで再度試す
        } catch (Exception e) {
            Log.e(TAG, "capture snapshot failed", e);
            stopRecording("保存の準備に失敗したため、記録を止めました。端末の空き容量を確認してください。");
        }
    }

    private void runSaveTask(SaveTask task) {
        try {
            write(new File(task.session.dir, task.id + ".jpg"), toJpeg(task.yuv));
            if (task.depth16 != null) {
                write(new File(task.session.dir, task.id + ".depth16"), task.depth16);
            }
            if (task.rawDepth16 != null && task.conf8 != null) {
                write(new File(task.session.dir, task.id + ".rawdepth16"), task.rawDepth16);
                write(new File(task.session.dir, task.id + ".conf8"), task.conf8);
            }
            write(new File(task.session.dir, task.id + ".json"), task.metaJson.getBytes(StandardCharsets.UTF_8));
            task.session.writtenIds.add(task.id);
        } catch (Exception e) {
            Log.e(TAG, "background save failed", e);
            stopRecording("保存に失敗したため、記録を止めました。端末の空き容量を確認してください。");
        } finally {
            pendingSaves.decrementAndGet();
        }
    }

    private static YuvSnapshot snapshotYuv(Image im) {
        Image.Plane yP = im.getPlanes()[0], uP = im.getPlanes()[1], vP = im.getPlanes()[2];
        return new YuvSnapshot(
                im.getWidth(), im.getHeight(),
                copyBuffer(yP), yP.getRowStride(),
                copyBuffer(uP), uP.getRowStride(), uP.getPixelStride(),
                copyBuffer(vP), vP.getRowStride(), vP.getPixelStride()
        );
    }

    private static byte[] copyBuffer(Image.Plane p) {
        ByteBuffer buf = p.getBuffer().duplicate();
        buf.rewind();
        byte[] out = new byte[buf.remaining()];
        buf.get(out);
        return out;
    }

    private static void write(File f, byte[] data) throws Exception {
        try (FileOutputStream o = new FileOutputStream(f)) {
            o.write(data);
        }
    }

    /** 行の詰め物（rowStride）を除いて、1 面を連続したバイト列にする。 */
    private static byte[] plane(Image im, int bytesPerPixel) {
        Image.Plane p = im.getPlanes()[0];
        ByteBuffer buf = p.getBuffer().duplicate();
        int w = im.getWidth(), h = im.getHeight(), rs = p.getRowStride();
        byte[] out = new byte[w * h * bytesPerPixel];
        for (int y = 0; y < h; y++) {
            buf.position(y * rs);
            buf.get(out, y * w * bytesPerPixel, w * bytesPerPixel);
        }
        return out;
    }

    private static byte[] toJpeg(YuvSnapshot yuv) {
        int w = yuv.w & ~1, h = yuv.h & ~1;
        byte[] nv21 = new byte[w * h * 3 / 2];
        for (int r = 0; r < h; r++) {
            System.arraycopy(yuv.y, r * yuv.yRowStride, nv21, r * w, w);
        }
        int o = w * h;
        for (int r = 0; r < h / 2; r++) {
            int vRow = r * yuv.vRowStride;
            int uRow = r * yuv.uRowStride;
            for (int c = 0; c < w / 2; c++) {
                nv21[o++] = yuv.v[vRow + c * yuv.vPixelStride];
                nv21[o++] = yuv.u[uRow + c * yuv.uPixelStride];
            }
        }
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        new YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(new Rect(0, 0, w, h), 92, bos);
        return bos.toByteArray();
    }

    // ------------------------------------------------------------------ 描画と診断

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        texId = t[0];
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        int vs = shader(GLES20.GL_VERTEX_SHADER, "attribute vec4 aPos; attribute vec2 aUv; varying vec2 vUv; void main(){ gl_Position=aPos; vUv=aUv; }");
        int fs = shader(GLES20.GL_FRAGMENT_SHADER, "#extension GL_OES_EGL_image_external : require\nprecision mediump float; varying vec2 vUv; uniform samplerExternalOES uTex; void main(){ gl_FragColor=texture2D(uTex,vUv); }");
        program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vs);
        GLES20.glAttachShader(program, fs);
        GLES20.glLinkProgram(program);
        aPos = GLES20.glGetAttribLocation(program, "aPos");
        aUv = GLES20.glGetAttribLocation(program, "aUv");
        textureSet = false;
    }

    private static int shader(int type, String src) {
        int s = GLES20.glCreateShader(type);
        GLES20.glShaderSource(s, src);
        GLES20.glCompileShader(s);
        return s;
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int w, int h) {
        viewW = w;
        viewH = h;
        GLES20.glViewport(0, 0, w, h);
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        GLES20.glClearColor(0.1f, 0.1f, 0.1f, 1f);
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        synchronized (lock) {
            if (session == null || texId < 0) return;
            try {
                if (!textureSet) {
                    session.setCameraTextureName(texId);
                    textureSet = true;
                }
                session.setDisplayGeometry(getWindowManager().getDefaultDisplay().getRotation(), viewW, viewH);
                Frame frame = session.update();
                if (frame.hasDisplayGeometryChanged() || uv.get(0) == 0f && uv.get(7) == 0f) {
                    frame.transformCoordinates2d(Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, ndc, Coordinates2d.TEXTURE_NORMALIZED, uv);
                }
                if (frame.getTimestamp() != 0) drawBackground();
                Camera cam = frame.getCamera();
                if (cam.getTrackingState() == TrackingState.TRACKING && frame.getTimestamp() != 0) {
                    recordPoseHistory(frame.getTimestamp(), cam.getPose());
                } else {
                    histN = 0;
                }
                if (recording) maybeSave(frame, cam);
                long now = System.currentTimeMillis();
                if (now - lastStatusMs > 400) {
                    lastStatusMs = now;
                    report(frame, cam, now, now - lastLogMs > 1000);
                    if (now - lastLogMs > 1000) lastLogMs = now;
                }
            } catch (CameraNotAvailableException e) {
                fail("カメラが使えなくなりました。アプリを開き直してください。", e);
            } catch (Exception e) {
                Log.e(TAG, "frame", e);
            }
        }
    }

    private void drawBackground() {
        GLES20.glDisable(GLES20.GL_DEPTH_TEST);
        GLES20.glUseProgram(program);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId);
        ndc.position(0);
        uv.position(0);
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, ndc);
        GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, uv);
        GLES20.glEnableVertexAttribArray(aPos);
        GLES20.glEnableVertexAttribArray(aUv);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
    }

    /** 中央の値と、値が入っている画素の割合。 */
    private static int[] depthStats(Image d) {
        Image.Plane p = d.getPlanes()[0];
        ByteBuffer b = p.getBuffer().duplicate().order(ByteOrder.LITTLE_ENDIAN);
        int w = d.getWidth(), h = d.getHeight(), rs = p.getRowStride();
        int center = b.getShort((h / 2) * rs + (w / 2) * 2) & 0xFFFF;
        int valid = 0, n = 0;
        for (int y = 0; y < h; y += 4) {
            for (int x = 0; x < w; x += 4) {
                n++;
                if ((b.getShort(y * rs + x * 2) & 0xFFFF) != 0) valid++;
            }
        }
        return new int[]{center, n == 0 ? 0 : valid * 100 / n, w, h};
    }

    private void report(Frame frame, Camera cam, long nowMs, boolean log) throws Exception {
        TrackingState ts = cam.getTrackingState();
        TrackingFailureReason why = cam.getTrackingFailureReason();
        JSONObject j = new JSONObject();
        j.put("event", "frame").put("tracking", String.valueOf(ts)).put("failure", String.valueOf(why));

        // 記録中は GL スレッド負荷を抑えるため report() からの追加深度取得を行わず、直近の値を表示する。
        // 待機中も 1.5 秒間隔に間引いて確認する。
        boolean probeDepth = !recording && (nowMs - lastDepthProbeMs >= DEPTH_PROBE_INTERVAL_MS);
        if (probeDepth) {
            lastDepthProbeMs = nowMs;
            if (depthAuto) {
                try (Image d = frame.acquireDepthImage16Bits()) {
                    int[] s = depthStats(d);
                    cachedDepthLine = String.format(Locale.US, "画面中央までの距離: %.2f m（深度 %dx%d、値あり %d%%）", s[0] / 1000f, s[2], s[3], s[1]);
                    j.put("depthCenterMm", s[0]).put("depthValidPct", s[1]).put("depthSize", s[2] + "x" + s[3]);
                } catch (NotYetAvailableException e) {
                    cachedDepthLine = "深度: まだ届いていません（端末をゆっくり左右に動かしてください）";
                    j.put("depth", "notYet");
                }
            } else {
                cachedDepthLine = "深度: この端末では使えません";
            }
            if (depthAuto || depthRaw) {
                try (Image d = frame.acquireRawDepthImage16Bits(); Image c = frame.acquireRawDepthConfidenceImage()) {
                    int[] s = depthStats(d);
                    int conf = c.getPlanes()[0].getBuffer().duplicate()
                            .get((c.getHeight() / 2) * c.getPlanes()[0].getRowStride() + c.getWidth() / 2) & 0xFF;
                    cachedRawLine = s[0] == 0
                            ? String.format(Locale.US, "生の深度: 中央は値なし（値あり %d%%）", s[1])
                            : String.format(Locale.US, "生の深度: 中央 %.2f m、信頼度 %d/255（値あり %d%%）", s[0] / 1000f, conf, s[1]);
                    j.put("rawCenterMm", s[0]).put("rawValidPct", s[1]).put("rawConf", conf).put("rawSize", s[2] + "x" + s[3]);
                } catch (NotYetAvailableException e) {
                    cachedRawLine = "生の深度: まだ届いていません";
                    j.put("raw", "notYet");
                }
            } else {
                cachedRawLine = "生の深度: この端末では使えません";
            }
        } else if (!depthAuto && !depthRaw) {
            cachedDepthLine = "深度: この端末では使えません";
            cachedRawLine = "生の深度: この端末では使えません";
        }

        String trackLine;
        if (ts == TrackingState.TRACKING) {
            trackLine = "位置の追跡: できています";
        } else {
            String advice;
            switch (why) {
                case EXCESSIVE_MOTION: advice = "動きが速すぎます。ゆっくり動かしてください"; break;
                case INSUFFICIENT_LIGHT: advice = "暗すぎます。部屋を明るくしてください"; break;
                case INSUFFICIENT_FEATURES: advice = "模様の少ない面です。家具や床の境目が入るように向けてください"; break;
                case CAMERA_UNAVAILABLE: advice = "ほかのアプリがカメラを使っています"; break;
                case BAD_STATE: advice = "アプリを開き直してください"; break;
                default: advice = "端末をゆっくり左右に動かしてください"; break;
            }
            trackLine = "位置の追跡: 準備中・中断（" + advice + "）";
        }
        if (ts == TrackingState.TRACKING) {
            Pose p = cam.getPose();
            CameraIntrinsics in = cam.getImageIntrinsics();
            j.put("t", new JSONArray(new double[]{p.tx(), p.ty(), p.tz()}));
            j.put("fx", in.getFocalLength()[0]).put("fy", in.getFocalLength()[1]);
            j.put("img", in.getImageDimensions()[0] + "x" + in.getImageDimensions()[1]);
        }
        j.put("recording", recording).put("saved", saved).put("pendingIo", pendingSaves.get());
        if (log) Log.i(TAG, j.toString());

        String recordLine;
        if (recording) {
            String hint;
            if (tooFast) {
                hint = "動きが速いので待機中。ゆっくり動かしてください";
            } else if (nowMs < blurryHintUntilMs) {
                hint = "ぶれ・ピンボケをスキップ。少し止めて撮影";
            } else if (needWalkHint) {
                hint = "少し横に歩いて撮影（15cm 以上移動で追加）";
            } else {
                hint = "ゆっくり歩きながら向きを変えて撮影";
            }
            recordLine = String.format(Locale.US, "記録: %d/%d 枚（移動 %.2f m）\n案内: %s",
                    saved, MAX_KEYFRAMES, totalTranslationM, hint);
        } else if (saved > 0) {
            recordLine = String.format(Locale.US, "記録: %d 枚を保存しました（移動 %.2f m）\n案内: 「ZIP共有」から Web 版へ送れます",
                    saved, totalTranslationM);
        } else {
            recordLine = "記録: まだ始めていません\n案内: ゆっくり横に歩きながら撮ると精度が上がります";
        }

        final String text = "ARCore: 動作中 ／ 深度: "
                + (hasHardwareDepth ? "ハードウェア深度あり" : depthAuto ? "使えます" : depthRaw ? "生の深度のみ" : "使えません")
                + "\n写真の大きさ: " + cameraConfigNote
                + "\n" + trackLine
                + "\n" + cachedDepthLine
                + "\n" + cachedRawLine
                + "\n" + recordLine;
        runOnUiThread(() -> statusView.setText(text));
    }

    // ------------------------------------------------------------------ 表示

    private void fail(String userMessage, Exception e) {
        Log.e(TAG, "{\"event\":\"error\",\"type\":\"" + e.getClass().getSimpleName() + "\"}", e);
        showError(userMessage);
    }

    private void showError(String msg) {
        runOnUiThread(() -> {
            errorView.setText(msg);
            errorView.setVisibility(View.VISIBLE);
            errorView.setOnClickListener(v -> errorView.setVisibility(View.GONE));
        });
    }

    private void hideError() {
        runOnUiThread(() -> errorView.setVisibility(View.GONE));
    }

    private static FloatBuffer floats(float[] a) {
        FloatBuffer f = ByteBuffer.allocateDirect(a.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        f.put(a).position(0);
        return f;
    }
}
