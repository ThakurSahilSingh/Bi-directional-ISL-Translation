import React, { useRef, useState, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import './WebcamCapture.css';

const WS_URL =
  process.env.REACT_APP_WS_URL || 'ws://localhost:8000/api/ws/sign-to-text';

const FRAME_INTERVAL_MS = 100;   // ~10 fps
const MAX_RECONNECT_ATTEMPTS = 3;
const RECONNECT_DELAY_MS = 2000;

const WebcamCapture = ({ onPrediction }) => {
  const webcamRef     = useRef(null);
  const wsRef         = useRef(null);
  const intervalRef   = useRef(null);
  const reconnectRef  = useRef(0);

  const [isStreaming, setIsStreaming]   = useState(false);
  const [error, setError]              = useState(null);
  const [hasCamera, setHasCamera]      = useState(true);

  // ── Cleanup ──────────────────────────────────────────────────────────────
  const stopStreaming = useCallback(() => {
    if (intervalRef.current)  clearInterval(intervalRef.current);
    if (wsRef.current) {
      wsRef.current.onclose = null;   // prevent auto-reconnect on manual stop
      wsRef.current.close();
    }
    setIsStreaming(false);
  }, []);

  useEffect(() => () => stopStreaming(), [stopStreaming]);

  // ── Connect ───────────────────────────────────────────────────────────────
  const connect = useCallback(() => {
    setError(null);
    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      reconnectRef.current = 0;
      setIsStreaming(true);
      setError(null);

      intervalRef.current = setInterval(() => {
        if (!webcamRef.current || ws.readyState !== WebSocket.OPEN) return;
        const screenshot = webcamRef.current.getScreenshot();
        if (screenshot) {
          const base64 = screenshot.split(',')[1];
          ws.send(JSON.stringify({ frame: base64 }));
        }
      }, FRAME_INTERVAL_MS);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.error) {
          console.warn('Server WS error:', data.error);
          return;
        }
        if (onPrediction) onPrediction(data);
      } catch (e) {
        console.error('Failed to parse WS message', e);
      }
    };

    ws.onclose = (evt) => {
      clearInterval(intervalRef.current);
      setIsStreaming(false);

      // Auto-reconnect unless it was a clean close (code 1000) or manual stop
      if (evt.code !== 1000 && reconnectRef.current < MAX_RECONNECT_ATTEMPTS) {
        reconnectRef.current += 1;
        setError(
          `Connection lost. Reconnecting (${reconnectRef.current}/${MAX_RECONNECT_ATTEMPTS})…`
        );
        setTimeout(connect, RECONNECT_DELAY_MS);
      } else if (evt.code !== 1000) {
        setError('Could not connect to backend. Is the server running?');
      }
    };

    ws.onerror = () => {
      setError('WebSocket error. Check that the backend is running on port 8000.');
      setIsStreaming(false);
    };

    wsRef.current = ws;
  }, [onPrediction]);

  const handleStart = useCallback(() => {
    reconnectRef.current = 0;
    connect();
  }, [connect]);

  const handleStop = useCallback(() => {
    reconnectRef.current = MAX_RECONNECT_ATTEMPTS;  // prevent auto-reconnect
    stopStreaming();
  }, [stopStreaming]);

  return (
    <div className="webcam-capture">
      <div className="webcam-wrapper">
        {hasCamera ? (
          <Webcam
            ref={webcamRef}
            audio={false}
            screenshotFormat="image/jpeg"
            videoConstraints={{ width: 640, height: 480, facingMode: 'user' }}
            className="webcam-video"
            onUserMediaError={() => {
              setHasCamera(false);
              setError('Camera access denied or no camera found.');
            }}
          />
        ) : (
          <div className="camera-placeholder">
            <span>📷</span>
            <p>No camera access</p>
          </div>
        )}

        {/* Status badge */}
        <div className={`stream-indicator ${isStreaming ? 'active' : ''}`}>
          <span className={`status-dot ${isStreaming ? 'active' : 'inactive'}`} />
          {isStreaming ? 'LIVE' : 'PAUSED'}
        </div>
      </div>

      {/* Error message */}
      {error && (
        <div className="webcam-error">
          ⚠️ {error}
        </div>
      )}

      {/* Controls */}
      <div className="webcam-controls">
        {!isStreaming ? (
          <button
            className="btn btn-primary"
            onClick={handleStart}
            disabled={!hasCamera}
          >
            ▶ Start Recognition
          </button>
        ) : (
          <button className="btn btn-secondary" onClick={handleStop}>
            ⏹ Stop
          </button>
        )}
      </div>
    </div>
  );
};

export default WebcamCapture;
