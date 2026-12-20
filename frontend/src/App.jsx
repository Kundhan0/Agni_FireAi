import React, { useEffect, useState, useCallback, useRef } from 'react';
import {
  Flame,
  Wind,
  Thermometer,
  Activity,
  Camera,
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Clock,
  Cpu,
  FileText,
  RefreshCw,
  Radio,
  Upload,
  Video,
  Play,
  Square,
  Wifi,
} from 'lucide-react';

const API_ORIGIN = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
const API_BASE = `${API_ORIGIN}/api/v1/agni-map`;

const SCENARIOS = [
  { id: 'nominal', label: 'Nominal' },
  { id: 'purva_pre_ignition_risk', label: 'PURVA Pre-Ignition Risk' },
  { id: 'netra_smoke_detected', label: 'NETRA Smoke' },
  { id: 'netra_fire_detected', label: 'NETRA Fire' },
  { id: 'thermal_anomaly', label: 'Thermal Anomaly' },
  { id: 'missing_camera', label: 'Missing Camera' },
  { id: 'missing_sensor', label: 'Missing Sensor' },
  { id: 'ood_degraded', label: 'OOD / Degraded' },
  { id: 'certified_hardware_alarm', label: 'Hardware Alarm' },
];

function badgeStyle(state) {
  if (!state) return 'bg-slate-800 text-slate-300 border-slate-700';
  if (state.includes('HARDWARE_ALARM') || state.includes('CONFIRMED_FIRE') || state === 'FIRE_DETECTED')
    return 'bg-red-500/20 text-red-300 border-red-500/40';
  if (state.includes('SMOKE') || state.includes('THERMAL'))
    return 'bg-amber-500/20 text-amber-300 border-amber-500/40';
  if (state.includes('PRE_IGNITION') || state === 'HIGH' || state === 'MEDIUM')
    return 'bg-orange-500/20 text-orange-300 border-orange-500/40';
  if (state.includes('DEGRADED') || state.includes('UNKNOWN') || state.includes('OOD') || state === 'MISSING')
    return 'bg-purple-500/20 text-purple-300 border-purple-500/40';
  return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
}

export default function App() {
  const [status, setStatus] = useState(null);
  const [models, setModels] = useState([]);
  const [history, setHistory] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [latest, setLatest] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Video Upload & Player state
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [isImageUpload, setIsImageUpload] = useState(false);
  const [videoResult, setVideoResult] = useState(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoFrameState, setVideoFrameState] = useState(null);
  const uploadedVideoRef = useRef(null);
  const uploadedImgRef = useRef(null);
  const videoOverlayRef = useRef(null);

  // Live Footage (Webcam or ESP32-CAM URL) state
  const [liveMode, setLiveMode] = useState('off'); // 'off' | 'webcam' | 'url'
  const [camUrl, setCamUrl] = useState('http://192.168.1.60/capture');
  const [livePreviewSrc, setLivePreviewSrc] = useState(null);
  const [liveStatusMsg, setLiveStatusMsg] = useState('Idle');
  const [liveDetections, setLiveDetections] = useState([]);
  const webcamVideoRef = useRef(null);
  const webcamCanvasRef = useRef(null);
  const liveImgRef = useRef(null);
  const liveOverlayRef = useRef(null);
  const webcamStreamRef = useRef(null);

  const refreshAll = useCallback(async () => {
    try {
      const [stRes, modRes, histRes, audRes] = await Promise.all([
        fetch(`${API_BASE}/status`),
        fetch(`${API_BASE}/models`),
        fetch(`${API_BASE}/history?limit=20`),
        fetch(`${API_BASE}/audit-logs?limit=20`),
      ]);
      if (!stRes.ok) throw new Error('API unreachable');
      const st = await stRes.json();
      const mod = await modRes.json();
      const hist = await histRes.json();
      const aud = await audRes.json();
      setStatus(st);
      setModels(mod.models || []);
      setHistory(hist.events || []);
      setAuditLogs(aud.audit_logs || []);
      if (hist.events?.length && aud.audit_logs?.length) {
        setLatest({ fusion_event: hist.events[0], guard_directive: aud.audit_logs[0] });
      }
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const runScenario = async (scenarioId) => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/simulate-scenario`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario: scenarioId, location_id: 'zone_battery_bay' }),
      });
      const data = await res.json();
      setLatest(data);
      await refreshAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleVideoSelect = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoFile(f);
    setVideoUrl(URL.createObjectURL(f));
    setIsImageUpload(f.type.startsWith('image/'));
    setVideoResult(null);
    setVideoFrameState(null);
  };

  const analyzeUploadedVideo = async () => {
    if (!videoFile) return;
    setVideoLoading(true);
    try {
      const fd = new FormData();
      fd.append('file', videoFile);
      if (isImageUpload) {
        fd.append('camera_id', `cam_img_${Date.now()}`);
        fd.append('location_id', 'zone_battery_bay');
        const res = await fetch('/api/v1/netra/detect/fire-smoke', { method: 'POST', body: fd });
        if (!res.ok) throw new Error(`Image detection failed (${res.status})`);
        const data = await res.json();
        const imgEl = uploadedImgRef.current;
        setVideoResult({
          safety_state: data.safety_state,
          duration_s: 0,
          frames_sampled: 1,
          video_width: imgEl?.naturalWidth || 640,
          video_height: imgEl?.naturalHeight || 360,
          events: [],
          timeline: [{ timestamp_s: 0, safety_state: data.safety_state, detections: data.detections || [] }],
        });
      } else {
        fd.append('camera_id', 'cam_ui_upload');
        fd.append('base_fps', '2.0');
        fd.append('max_frames', '120');
        const res = await fetch('/api/v1/netra/video/analyze', { method: 'POST', body: fd });
        if (!res.ok) throw new Error(`Video analysis failed (${res.status})`);
        const data = await res.json();
        if (data.preview_url) {
          setVideoUrl(data.preview_url);
        }
        setVideoResult(data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setVideoLoading(false);
    }
  };

  const stopLive = useCallback(() => {
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
    setLiveMode('off');
    setLiveStatusMsg('Stopped');
  }, []);

  const startWebcam = async () => {
    stopLive();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      webcamStreamRef.current = stream;
      setLiveMode('webcam');
      setLiveStatusMsg('Webcam connected (1.5s interval)');
      setTimeout(() => {
        if (webcamVideoRef.current) {
          webcamVideoRef.current.srcObject = stream;
        }
      }, 50);
    } catch (err) {
      setError(`Webcam error: ${err.message}`);
    }
  };

  const startUrlStream = () => {
    stopLive();
    setLiveMode('url');
    setLiveStatusMsg(`Polling ${camUrl}`);
  };

  useEffect(() => {
    if (liveMode === 'off') return;
    const timer = setInterval(async () => {
      try {
        if (liveMode === 'webcam') {
          const v = webcamVideoRef.current;
          const c = webcamCanvasRef.current;
          if (!v || !c || v.readyState < 2) return;
          c.width = 640;
          c.height = 360;
          c.getContext('2d').drawImage(v, 0, 0, 640, 360);
          const b64 = c.toDataURL('image/jpeg', 0.8).split(',')[1];
          const res = await fetch('/api/v1/system/aggregate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              location_id: 'zone_battery_bay',
              camera: {
                camera_id: 'browser_webcam_01',
                frame_id: String(Date.now()),
                timestamp: new Date().toISOString(),
                modality: 'rgb',
                image_base64: b64,
              },
            }),
          });
          if (res.ok) {
            const data = await res.json();
            setLatest(data);
            setLiveDetections(data.camera_event?.detections || []);
            setLiveStatusMsg(`Live Webcam • ${data.fusion_event.unified_state}`);
            refreshAll();
          }
        } else if (liveMode === 'url') {
          const res = await fetch('/api/v1/system/capture-camera-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              url: camUrl,
              camera_id: 'esp32_cam_01',
              location_id: 'zone_battery_bay',
              modality: 'rgb',
            }),
          });
          if (res.ok) {
            const data = await res.json();
            setLatest({ fusion_event: data.fusion_event, guard_directive: data.guard_directive });
            setLiveDetections(data.camera_event?.detections || []);
            if (data.preview_base64) {
              setLivePreviewSrc(`data:image/jpeg;base64,${data.preview_base64}`);
              setLiveStatusMsg(`Live ESP32/IP • ${data.fusion_event.unified_state}`);
            } else {
              setLiveStatusMsg(`Offline (${data.fetch_error || 'no_frame'}) • ${data.fusion_event.unified_state}`);
            }
            refreshAll();
          }
        }
      } catch (err) {
        setLiveStatusMsg(`Stream error: ${err.message}`);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [liveMode, camUrl, refreshAll]);

  useEffect(() => () => stopLive(), [stopLive]);

  const drawTrackingBoxes = useCallback((canvas, detections, srcW, srcH, statusLabel) => {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dispW = Math.max(1, Math.round(rect.width));
    const dispH = Math.max(1, Math.round(rect.height));
    if (canvas.width !== dispW) canvas.width = dispW;
    if (canvas.height !== dispH) canvas.height = dispH;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, dispW, dispH);

    if (srcW > 0 && srcH > 0 && detections?.length) {
      const scale = Math.min(dispW / srcW, dispH / srcH);
      const offX = (dispW - srcW * scale) / 2;
      const offY = (dispH - srcH * scale) / 2;

      detections.forEach((d) => {
        const [x1, y1, x2, y2] = d.bounding_box || [0, 0, 0, 0];
        const bx = offX + x1 * scale;
        const by = offY + y1 * scale;
        const bw = (x2 - x1) * scale;
        const bh = (y2 - y1) * scale;
        const isFire = d.class_name === 'fire';
        const color = isFire ? '#fb7185' : '#ef4444';

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(bx, by, bw, bh);

        const tag = `${d.class_name.toLowerCase()} ${d.confidence.toFixed(2)}`;
        ctx.font = 'bold 13px system-ui, -apple-system, sans-serif';
        const tw = ctx.measureText(tag).width + 10;
        const ty = Math.max(0, by - 20);
        ctx.fillStyle = color;
        ctx.fillRect(bx, ty, tw, 20);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(tag, bx + 5, ty + 14);
      });
    }

    if (statusLabel) {
      ctx.font = 'bold 11px ui-monospace, monospace';
      const tw = ctx.measureText(statusLabel).width + 14;
      const hasAlert = detections?.length > 0;
      ctx.fillStyle = hasAlert ? 'rgba(220, 38, 38, 0.85)' : 'rgba(15, 23, 42, 0.78)';
      ctx.fillRect(8, 8, tw, 22);
      ctx.fillStyle = hasAlert ? '#ffffff' : '#94a3b8';
      ctx.fillText(statusLabel, 15, 23);
    }
  }, []);

  const syncUploadedVideoOverlay = useCallback(() => {
    const c = videoOverlayRef.current;
    if (isImageUpload) {
      const img = uploadedImgRef.current;
      if (!img || !c || !videoResult?.timeline?.length) {
        if (c) drawTrackingBoxes(c, [], 0, 0, null);
        return;
      }
      const dets = videoResult.timeline[0]?.detections || [];
      const srcW = videoResult.video_width || img.naturalWidth || 640;
      const srcH = videoResult.video_height || img.naturalHeight || 360;
      setVideoFrameState(videoResult.safety_state);
      drawTrackingBoxes(c, dets, srcW, srcH, null);
      return;
    }

    const v = uploadedVideoRef.current;
    if (!v || !c || !videoResult?.timeline?.length) {
      if (c) drawTrackingBoxes(c, [], 0, 0, null);
      return;
    }
    const t = v.currentTime || 0;
    let best = null;
    let bestDiff = Infinity;
    for (const item of videoResult.timeline) {
      const diff = Math.abs(item.timestamp_s - t);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = item;
      }
    }
    const dets = best && bestDiff <= 1.5 ? (best.detections || []) : [];
    const srcW = videoResult.video_width || v.videoWidth || 640;
    const srcH = videoResult.video_height || v.videoHeight || 360;
    const label = dets.length
      ? `t=${t.toFixed(1)}s • ${dets.length} DETECTION(S)`
      : `t=${t.toFixed(1)}s • NO FIRE/SMOKE IN FRAME`;
    setVideoFrameState(dets.length ? best.safety_state : 'NORMAL');
    drawTrackingBoxes(c, dets, srcW, srcH, label);
  }, [videoResult, drawTrackingBoxes]);

  useEffect(() => {
    syncUploadedVideoOverlay();
    const v = uploadedVideoRef.current;
    if (!v || !videoResult?.timeline?.length) return;
    let rafId = null;
    const tick = () => {
      syncUploadedVideoOverlay();
      if (!v.paused && !v.ended) {
        rafId = requestAnimationFrame(tick);
      }
    };
    const onPlay = () => {
      rafId = requestAnimationFrame(tick);
    };
    v.addEventListener('play', onPlay);
    return () => {
      v.removeEventListener('play', onPlay);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [videoResult, syncUploadedVideoOverlay]);

  useEffect(() => {
    const c = liveOverlayRef.current;
    if (!c) return;
    if (liveMode === 'off') {
      drawTrackingBoxes(c, [], 0, 0, null);
      return;
    }
    const srcW = liveMode === 'webcam' ? 640 : (liveImgRef.current?.naturalWidth || 640);
    const srcH = liveMode === 'webcam' ? 360 : (liveImgRef.current?.naturalHeight || 360);
    const label = liveDetections.length
      ? `LIVE • ${liveDetections.length} DETECTION(S)`
      : 'LIVE • NO FIRE/SMOKE IN FRAME';
    drawTrackingBoxes(c, liveDetections, srcW, srcH, label);
  }, [liveMode, liveDetections, livePreviewSrc, drawTrackingBoxes]);

  const fe = latest?.fusion_event;
  const gd = latest?.guard_directive;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-6 space-y-6">
      {/* Header */}
      <header className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 border-b border-white/10 pb-4">
        <div>
          <div className="flex items-center gap-3">
            <Flame className="w-7 h-7 text-orange-400" />
            <h1 className="text-2xl font-bold tracking-tight">AGNI MAP — Unified Multimodal Fire Intelligence</h1>
            <span className="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">
              ADVISORY ONLY • NO ACTUATION
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            AGNI-PURVA (Pre-Ignition Risk) + AGNI-NETRA (Fire/Smoke/Thermal Detection) + AGNI-FUSION + AGNI-GUARD
          </p>
        </div>
        <button
          onClick={refreshAll}
          className="inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-white/10 text-sm"
        >
          <RefreshCw className="w-4 h-4" /> Refresh Telemetry
        </button>
      </header>

      {error && (
        <div className="p-4 rounded-xl bg-red-500/15 border border-red-500/40 text-red-200 text-sm">
          Backend API connection warning: {error}. Start FastAPI with <code>uvicorn backend.main:app --port 8010</code>.
        </div>
      )}

      {/* AGNI-GUARD Safety Controller & Hardware Alarm Banner */}
      <section className="rounded-2xl bg-slate-900/80 border border-white/10 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            {fe?.hardware_alarm_active || fe?.confirmed_fire ? (
              <ShieldAlert className="w-6 h-6 text-red-400" />
            ) : (
              <ShieldCheck className="w-6 h-6 text-emerald-400" />
            )}
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                AGNI-GUARD Safety Controller &amp; Hardware Alarm Status
              </h2>
              <p className="text-lg font-semibold mt-0.5">{gd?.directive || 'AWAITING_TELEMETRY'}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${fe?.hardware_alarm_active ? 'bg-red-600/30 text-red-200 border-red-500' : 'bg-slate-800 text-slate-300 border-white/10'}`}>
              Hardware Alarm: {fe?.hardware_alarm_active ? 'ACTIVE (PRIORITY 1 BYPASS)' : 'STANDBY'}
            </span>
            <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${badgeStyle(fe?.unified_state)}`}>
              Unified State: {fe?.unified_state || 'UNKNOWN'}
            </span>
          </div>
        </div>

        <p className="text-sm text-slate-300">{gd?.reason || 'Select a scenario or send live telemetry to evaluate.'}</p>

        {/* Scenario Simulator */}
        <div className="pt-2 border-t border-white/10">
          <p className="text-xs uppercase tracking-wider text-slate-400 mb-2">End-to-End Verification Scenarios</p>
          <div className="flex flex-wrap gap-2">
            {SCENARIOS.map((s) => (
              <button
                key={s.id}
                disabled={loading}
                onClick={() => runScenario(s.id)}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 border border-white/10 transition disabled:opacity-50"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Video Upload & Watch + Live Camera Footage Studio */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload & Watch Video */}
        <section className="rounded-2xl bg-slate-900/70 border border-white/10 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Video className="w-5 h-5 text-sky-400" />
              <h2 className="font-semibold text-base">Upload &amp; Watch Video (AGNI-NETRA)</h2>
            </div>
            {videoResult && (
              <div className="flex items-center gap-2">
                {videoFrameState && (
                  <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${badgeStyle(videoFrameState)}`}>
                    Frame: {videoFrameState}
                  </span>
                )}
                <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${badgeStyle(videoResult.safety_state)}`}>
                  Clip: {videoResult.safety_state}
                </span>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-white/10 text-xs font-medium cursor-pointer">
              <Upload className="w-4 h-4 text-sky-400" />
              <span>{videoFile ? videoFile.name : 'Choose Video or Image'}</span>
              <input type="file" accept="video/*,image/*,.avi,.mp4,.mov,.mkv,.webm,.jpg,.jpeg,.png" onChange={handleVideoSelect} className="hidden" />
            </label>
            <button
              onClick={analyzeUploadedVideo}
              disabled={!videoFile || videoLoading}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-xs font-semibold"
            >
              <Play className="w-3.5 h-3.5" />
              {videoLoading ? 'Analyzing...' : isImageUpload ? 'Detect Image' : 'Analyze Video'}
            </button>
          </div>

          <div className="rounded-xl overflow-hidden bg-slate-950 border border-white/10 aspect-video flex items-center justify-center relative">
            {videoUrl ? (
              <>
                {isImageUpload ? (
                  <img
                    ref={uploadedImgRef}
                    src={videoUrl}
                    alt="Uploaded"
                    onLoad={syncUploadedVideoOverlay}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <video
                    ref={uploadedVideoRef}
                    src={videoUrl}
                    controls
                    onTimeUpdate={syncUploadedVideoOverlay}
                    onSeeked={syncUploadedVideoOverlay}
                    onLoadedMetadata={syncUploadedVideoOverlay}
                    className="w-full h-full object-contain"
                  />
                )}
                <canvas
                  ref={videoOverlayRef}
                  className="absolute inset-0 w-full h-full pointer-events-none"
                />
              </>
            ) : (
              <p className="text-xs text-slate-500">Select a video or image file to preview and run AGNI-NETRA detection.</p>
            )}
          </div>

          {videoResult && (
            <div className="p-3 rounded-xl bg-slate-950/70 border border-white/10 text-xs space-y-1.5">
              <div className="flex flex-wrap gap-4 text-slate-300">
                <span>Duration: <strong>{videoResult.duration_s}s</strong></span>
                <span>Frames Sampled: <strong>{videoResult.frames_sampled}</strong></span>
                <span>Confirmed Events: <strong>{videoResult.events?.length || 0}</strong></span>
              </div>
              {videoResult.events?.length > 0 && (
                <div className="space-y-1 pt-1 border-t border-white/10">
                  {videoResult.events.map((ev) => (
                    <div key={ev.event_id} className="flex justify-between text-slate-300">
                      <span>{ev.class_name.toUpperCase()} ({ev.start_timestamp} → {ev.end_timestamp})</span>
                      <span className="font-mono">hits={ev.frame_hits} conf={ev.max_confidence}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Connect Live Footage (Webcam or ESP32-CAM / IP URL) */}
        <section className="rounded-2xl bg-slate-900/70 border border-white/10 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Wifi className="w-5 h-5 text-emerald-400" />
              <h2 className="font-semibold text-base">Connect Live Footage (Webcam / ESP32-CAM)</h2>
            </div>
            <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${liveMode !== 'off' ? badgeStyle('NORMAL') : 'bg-slate-800 text-slate-300 border-white/10'}`}>
              {liveStatusMsg}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={startWebcam}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold"
            >
              <Camera className="w-3.5 h-3.5" /> Start Webcam
            </button>
            <input
              type="text"
              value={camUrl}
              onChange={(e) => setCamUrl(e.target.value)}
              placeholder="http://192.168.1.60/capture"
              className="flex-1 min-w-44 px-3 py-2 rounded-lg bg-slate-950 border border-white/10 text-xs text-slate-200"
            />
            <button
              onClick={startUrlStream}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-xs font-semibold"
            >
              <Wifi className="w-3.5 h-3.5" /> Connect URL
            </button>
            {liveMode !== 'off' && (
              <button
                onClick={stopLive}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-red-600/80 hover:bg-red-500 text-xs font-semibold"
              >
                <Square className="w-3.5 h-3.5" /> Stop
              </button>
            )}
          </div>

          <div className="rounded-xl overflow-hidden bg-slate-950 border border-white/10 aspect-video flex items-center justify-center relative">
            <video
              ref={webcamVideoRef}
              autoPlay
              muted
              playsInline
              className={`w-full h-full object-contain ${liveMode === 'webcam' ? 'block' : 'hidden'}`}
            />
            <canvas ref={webcamCanvasRef} className="hidden" />
            {liveMode === 'url' && livePreviewSrc && (
              <img ref={liveImgRef} src={livePreviewSrc} alt="Live ESP32/IP Camera" className="w-full h-full object-contain" />
            )}
            <canvas ref={liveOverlayRef} className="absolute inset-0 w-full h-full pointer-events-none" />
            {(liveMode === 'off' || (liveMode === 'url' && !livePreviewSrc)) && (
              <p className="text-xs text-slate-500 px-4 text-center">
                Click <strong>Start Webcam</strong> or enter an ESP32-CAM snapshot URL (e.g. <code>http://192.168.1.60/capture</code>) and click <strong>Connect URL</strong>.
              </p>
            )}
          </div>
        </section>
      </div>

      {/* Main 3-Column Separated Panels: AGNI-PURVA | AGNI-NETRA | AGNI-FUSION */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Panel 1: AGNI-PURVA (Prediction Risk Only) */}
        <section className="rounded-2xl bg-slate-900/70 border border-orange-500/20 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="w-5 h-5 text-orange-400" />
              <h2 className="font-semibold text-base">AGNI-PURVA (Pre-Ignition Risk)</h2>
            </div>
            <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${badgeStyle(fe?.sensor_status)}`}>
              Sensor: {fe?.sensor_status || 'MISSING'}
            </span>
          </div>

          <div className="p-3 rounded-xl bg-orange-500/10 border border-orange-500/20 text-xs text-orange-200">
            <strong>Prediction Only:</strong> Elevated pre-ignition or equipment risk is never represented as confirmed fire.
          </div>

          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <p className="text-xs text-slate-400">Prediction</p>
              <p className="font-semibold mt-1">{fe?.purva_prediction || 'N/A'}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <p className="text-xs text-slate-400">Risk Level</p>
              <p className="font-semibold mt-1">{fe?.purva_risk_level || 'UNKNOWN'}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5 col-span-2">
              <p className="text-xs text-slate-400">Pre-Ignition / Fault Score</p>
              <div className="flex items-center gap-3 mt-1">
                <div className="flex-1 h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-orange-400 transition-all"
                    style={{ width: `${Math.round((fe?.purva_pre_ignition_risk || 0) * 100)}%` }}
                  />
                </div>
                <span className="font-mono text-xs">{fe?.purva_pre_ignition_risk != null ? fe.purva_pre_ignition_risk.toFixed(2) : '—'}</span>
              </div>
            </div>
          </div>
        </section>

        {/* Panel 2: AGNI-NETRA (Observed Fire, Smoke & Thermal) */}
        <section className="rounded-2xl bg-slate-900/70 border border-red-500/20 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Camera className="w-5 h-5 text-red-400" />
              <h2 className="font-semibold text-base">AGNI-NETRA (Visual &amp; Thermal)</h2>
            </div>
            <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${badgeStyle(fe?.camera_status)}`}>
              Camera: {fe?.camera_status || 'MISSING'}
            </span>
          </div>

          <div className="space-y-2.5 text-sm">
            <div className="flex items-center justify-between p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <span className="flex items-center gap-2 text-slate-300"><Flame className="w-4 h-4 text-red-400" /> Fire Detection</span>
              <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${fe?.netra_fire_detected ? badgeStyle('CONFIRMED_FIRE') : badgeStyle('NORMAL')}`}>
                {fe?.netra_fire_detected ? 'DETECTED' : 'NONE'}
              </span>
            </div>
            <div className="flex items-center justify-between p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <span className="flex items-center gap-2 text-slate-300"><Wind className="w-4 h-4 text-amber-400" /> Smoke Detection</span>
              <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${fe?.netra_smoke_detected ? badgeStyle('CONFIRMED_SMOKE') : badgeStyle('NORMAL')}`}>
                {fe?.netra_smoke_detected ? 'DETECTED' : 'NONE'}
              </span>
            </div>
            <div className="flex items-center justify-between p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <span className="flex items-center gap-2 text-slate-300"><Thermometer className="w-4 h-4 text-rose-400" /> Thermal Anomalies</span>
              <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${fe?.netra_thermal_anomaly ? badgeStyle('THERMAL') : badgeStyle('NORMAL')}`}>
                {fe?.netra_thermal_anomaly ? 'ANOMALY' : 'NORMAL'}
              </span>
            </div>
          </div>
        </section>

        {/* Panel 3: AGNI-FUSION Correlation & Degraded/OOD Status */}
        <section className="rounded-2xl bg-slate-900/70 border border-sky-500/20 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Radio className="w-5 h-5 text-sky-400" />
              <h2 className="font-semibold text-base">AGNI-FUSION Correlation</h2>
            </div>
            <span className="text-xs font-mono text-slate-400">{fe?.sync_status || 'NO_INPUTS'}</span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <p className="text-xs text-slate-400">Multimodal Confidence</p>
              <p className="font-mono text-lg font-semibold mt-1">{fe ? fe.multimodal_confidence.toFixed(2) : '0.00'}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5">
              <p className="text-xs text-slate-400">Confirmed Fire?</p>
              <p className={`font-semibold mt-1 ${fe?.confirmed_fire ? 'text-red-400' : 'text-slate-200'}`}>
                {fe?.confirmed_fire ? 'YES (OBSERVED/HW)' : fe?.predicted_risk_only ? 'NO (RISK ONLY)' : 'NO'}
              </p>
            </div>
            <div className="p-3 rounded-xl bg-slate-950/60 border border-white/5 col-span-2">
              <p className="text-xs text-slate-400 flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-purple-400" /> Unknown / Degraded Conditions
              </p>
              <p className="text-xs mt-1 text-slate-200">
                OOD Flag: <strong>{String(Boolean(fe?.ood_flag))}</strong> • Degraded: <strong>{String(Boolean(fe?.degraded_flag))}</strong> • Missing: <strong>{fe?.missing_modalities?.length ? fe.missing_modalities.join(', ') : 'None'}</strong>
              </p>
            </div>
          </div>
        </section>
      </div>

      {/* Historical Event Timeline + Audit Logs + Model Versions */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Historical Events */}
        <section className="rounded-2xl bg-slate-900/70 border border-white/10 p-5 lg:col-span-2 space-y-3">
          <div className="flex items-center gap-2">
            <Clock className="w-5 h-5 text-sky-400" />
            <h2 className="font-semibold">Historical Event Timeline ({history.length})</h2>
          </div>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-white/10">
                <tr>
                  <th className="py-2 pr-3">Time</th>
                  <th className="py-2 pr-3">Location</th>
                  <th className="py-2 pr-3">Unified State</th>
                  <th className="py-2 pr-3">PURVA Risk</th>
                  <th className="py-2 pr-3">NETRA State</th>
                  <th className="py-2">Sync</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {history.map((h) => (
                  <tr key={h.event_id} className="hover:bg-white/5">
                    <td className="py-2 pr-3 font-mono text-slate-400">{h.fusion_timestamp.slice(11, 19)}Z</td>
                    <td className="py-2 pr-3">{h.location_id}</td>
                    <td className="py-2 pr-3">
                      <span className={`px-2 py-0.5 rounded border ${badgeStyle(h.unified_state)}`}>{h.unified_state}</span>
                    </td>
                    <td className="py-2 pr-3">{h.purva_prediction || 'MISSING'} ({h.purva_risk_level})</td>
                    <td className="py-2 pr-3">{h.netra_safety_state}</td>
                    <td className="py-2 font-mono text-slate-400">{h.sync_status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Model Versions */}
        <section className="rounded-2xl bg-slate-900/70 border border-white/10 p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-5 h-5 text-emerald-400" />
            <h2 className="font-semibold">Model Version Tracking</h2>
          </div>
          <div className="space-y-2 max-h-72 overflow-y-auto text-xs">
            {models.map((m) => (
              <div key={`${m.subsystem}-${m.model_id}`} className="p-2.5 rounded-xl bg-slate-950/60 border border-white/5 flex items-center justify-between gap-2">
                <div>
                  <p className="font-semibold text-slate-200">{m.model_id}</p>
                  <p className="text-slate-400">{m.subsystem} • v{m.model_version}</p>
                </div>
                <span className={`px-2 py-0.5 rounded border ${m.status === 'loaded' ? badgeStyle('NORMAL') : badgeStyle('DEGRADED')}`}>
                  {m.status}
                </span>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* AGNI-GUARD Event Audit Logs */}
      <section className="rounded-2xl bg-slate-900/70 border border-white/10 p-5 space-y-3">
        <div className="flex items-center gap-2">
          <FileText className="w-5 h-5 text-amber-400" />
          <h2 className="font-semibold">AGNI-GUARD Event Audit Logs ({auditLogs.length})</h2>
        </div>
        <div className="space-y-2 max-h-56 overflow-y-auto text-xs">
          {auditLogs.map((a) => (
            <div key={a.audit_id} className="p-3 rounded-xl bg-slate-950/60 border border-white/5 flex flex-col md:flex-row md:items-center md:justify-between gap-2">
              <div>
                <span className="font-mono text-slate-400 mr-2">{a.timestamp.slice(11, 19)}Z</span>
                <span className="font-semibold text-slate-200 mr-2">P{a.priority_level}: {a.directive}</span>
                <span className="text-slate-400">{a.reason}</span>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-white/10">
                  Actuation: {String(a.actuation_permitted)}
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
