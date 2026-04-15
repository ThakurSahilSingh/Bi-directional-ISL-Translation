import React, { useState, useCallback } from 'react';
import './PredictionDisplay.css';

// ── Confidence bar ────────────────────────────────────────────────────────────
const ConfidenceBar = ({ value }) => {
  const pct = Math.round(value * 100);
  const color = pct >= 80 ? '#22c55e' : pct >= 50 ? '#f59e0b' : '#ef4444';
  return (
    <div className="conf-bar-wrap" title={`Confidence: ${pct}%`}>
      <div className="conf-bar-track">
        <div className="conf-bar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="conf-pct" style={{ color }}>{pct}%</span>
    </div>
  );
};

// ── Main component ────────────────────────────────────────────────────────────
const PredictionDisplay = ({ predictions }) => {
  const [copied, setCopied]       = useState(false);
  const [showTopK, setShowTopK]   = useState(null);   // index of expanded row

  const sentence = predictions.map((p) => p.text).join(' ');

  const handleCopy = useCallback(() => {
    if (!sentence) return;
    navigator.clipboard.writeText(sentence).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }, [sentence]);

  const toggleTopK = (idx) =>
    setShowTopK((prev) => (prev === idx ? null : idx));

  return (
    <div className="prediction-display card">
      <div className="prediction-header">
        <h3 className="prediction-title">🔤 Recognised Text</h3>
        {predictions.length > 0 && (
          <button className="copy-btn" onClick={handleCopy} title="Copy sentence">
            {copied ? '✅ Copied' : '📋 Copy'}
          </button>
        )}
      </div>

      {predictions.length === 0 ? (
        <p className="prediction-placeholder">
          Start signing in front of the camera to see predictions here…
        </p>
      ) : (
        <div className="prediction-list">
          {predictions.map((pred, idx) => (
            <div key={idx} className="prediction-item">
              {/* ── Main row ──────────────────────────────────────── */}
              <div className="pred-main-row">
                <span className="prediction-rank">#{idx + 1}</span>
                <span className="prediction-text">{pred.text}</span>
                <ConfidenceBar value={pred.confidence} />
                {/* Toggle top-k alternatives if present */}
                {pred.top_k && pred.top_k.length > 1 && (
                  <button
                    className="topk-toggle"
                    onClick={() => toggleTopK(idx)}
                    title="Show alternatives"
                  >
                    {showTopK === idx ? '▲' : '▼'}
                  </button>
                )}
              </div>

              {/* ── Top-K alternatives ────────────────────────────── */}
              {showTopK === idx && pred.top_k && (
                <div className="topk-list">
                  {pred.top_k.map((alt, ai) => (
                    <div key={ai} className="topk-item">
                      <span className="topk-label">{alt.text}</span>
                      <ConfidenceBar value={alt.confidence} />
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* ── Assembled sentence ──────────────────────────────────────── */}
      {predictions.length > 0 && (
        <div className="prediction-sentence">
          <span className="sentence-label">Sentence:</span>
          <span className="sentence-text">{sentence}</span>
        </div>
      )}
    </div>
  );
};

export default PredictionDisplay;

