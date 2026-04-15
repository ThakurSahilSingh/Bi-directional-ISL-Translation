import React, { useState, useEffect, useCallback } from 'react';
import WebcamCapture from '../components/WebcamCapture';
import PredictionDisplay from '../components/PredictionDisplay';
import { signToTextUpload, healthCheck } from '../services/api';
import './SignToTextPage.css';

// ── Backend status badge ──────────────────────────────────────────────────────
const StatusBadge = ({ status }) => {
  const map = {
    checking: { label: 'Checking…', cls: 'status-checking' },
    online:   { label: '● Online',  cls: 'status-online'   },
    offline:  { label: '● Offline', cls: 'status-offline'  },
  };
  const { label, cls } = map[status] || map.checking;
  return <span className={`status-badge ${cls}`}>{label}</span>;
};

// ── Upload progress bar ───────────────────────────────────────────────────────
const ProgressBar = ({ progress }) => (
  <div className="upload-progress-wrap">
    <div className="upload-progress-bar" style={{ width: `${progress}%` }} />
    <span className="upload-progress-label">{progress}%</span>
  </div>
);

// ── Page component ────────────────────────────────────────────────────────────
const SignToTextPage = () => {
  const [predictions,  setPredictions]  = useState([]);
  const [uploadResult, setUploadResult] = useState(null);
  const [isUploading,  setIsUploading]  = useState(false);
  const [uploadPct,    setUploadPct]    = useState(0);
  const [uploadError,  setUploadError]  = useState('');
  const [backendStatus, setBackendStatus] = useState('checking');

  // Check backend health on mount
  useEffect(() => {
    let mounted = true;
    healthCheck()
      .then(() => mounted && setBackendStatus('online'))
      .catch(() => mounted && setBackendStatus('offline'));
    return () => { mounted = false; };
  }, []);

  const handlePrediction = useCallback((data) => {
    setPredictions((prev) => {
      // Avoid duplicate consecutive predictions
      if (prev.length > 0 && prev[prev.length - 1].text === data.text) {
        return prev;
      }
      return [...prev.slice(-9), data]; // keep last 10
    });
  }, []);

  const handleVideoUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setIsUploading(true);
    setUploadPct(0);
    setUploadError('');
    setUploadResult(null);

    try {
      const result = await signToTextUpload(file, (pct) => setUploadPct(pct));
      setUploadResult(result);
    } catch (err) {
      const msg = err?.response?.data?.message || err?.message || 'Upload failed';
      setUploadError(msg);
    } finally {
      setIsUploading(false);
    }
  };

  const clearPredictions = () => {
    setPredictions([]);
    setUploadResult(null);
    setUploadError('');
  };

  return (
    <div className="container sign-to-text-page">
      {/* ── Page header ──────────────────────────────────────────── */}
      <div className="page-header">
        <h1>✋ Sign Language → Text</h1>
        <StatusBadge status={backendStatus} />
      </div>
      <p className="page-description">
        Perform Indian Sign Language gestures in front of your webcam for real-time
        recognition, or upload a pre-recorded video file.
      </p>

      <div className="stt-layout">
        {/* ── Left column ──────────────────────────────────────────── */}
        <div className="stt-left">
          <div className="card">
            <h3>📹 Live Webcam</h3>
            <WebcamCapture onPrediction={handlePrediction} />
          </div>

          <div className="card upload-section">
            <h3>📁 Upload Video</h3>
            <label className="file-label">
              <input
                type="file"
                accept="video/*"
                onChange={handleVideoUpload}
                className="file-input"
                disabled={isUploading}
              />
              <span className="file-btn">
                {isUploading ? 'Uploading…' : '📂 Choose video'}
              </span>
            </label>

            {isUploading && <ProgressBar progress={uploadPct} />}

            {uploadError && (
              <p className="upload-error">⚠ {uploadError}</p>
            )}

            {uploadResult && !uploadError && (
              <div className="upload-result">
                <strong>{uploadResult.text}</strong>
                <span className="conf-chip">
                  {(uploadResult.confidence * 100).toFixed(1)}%
                </span>
              </div>
            )}
          </div>
        </div>

        {/* ── Right column ─────────────────────────────────────────── */}
        <div className="stt-right">
          <PredictionDisplay predictions={predictions} />
          {predictions.length > 0 && (
            <button className="btn btn-secondary clear-btn" onClick={clearPredictions}>
              🗑 Clear
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

export default SignToTextPage;

