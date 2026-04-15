import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { healthCheck, getModelStatus } from '../services/api';
import './HomePage.css';

const BACKEND_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// ── Backend status widget ─────────────────────────────────────────────────────
const BackendStatus = () => {
  const [info, setInfo]     = useState(null);  // { status, model_loaded, num_classes, device }
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    Promise.all([healthCheck(), getModelStatus()])
      .then(([health, model]) => {
        if (mounted) setInfo({ ...health, ...model, status: 'online' });
      })
      .catch(() => {
        if (mounted) setInfo({ status: 'offline' });
      })
      .finally(() => mounted && setLoading(false));
    return () => { mounted = false; };
  }, []);

  if (loading) {
    return <div className="backend-status checking">⏳ Checking backend…</div>;
  }

  if (info?.status === 'offline') {
    return (
      <div className="backend-status offline">
        🔴 Backend offline &nbsp;·&nbsp;
        <a href={`${BACKEND_URL}/docs`} target="_blank" rel="noreferrer">API Docs ↗</a>
      </div>
    );
  }

  return (
    <div className="backend-status online">
      🟢 Backend online &nbsp;·&nbsp;
      Model: <strong>{info?.model_loaded ? '✅ Loaded' : '⚠ Not loaded'}</strong>
      &nbsp;·&nbsp; Classes: <strong>{info?.num_classes ?? '—'}</strong>
      &nbsp;·&nbsp; Device: <strong>{info?.device ?? '—'}</strong>
      &nbsp;·&nbsp;
      <a href={`${BACKEND_URL}/docs`} target="_blank" rel="noreferrer">API Docs ↗</a>
    </div>
  );
};

// ── Page ──────────────────────────────────────────────────────────────────────
const HomePage = () => {
  return (
    <div className="container home-page">
      {/* ── Hero ─────────────────────────────────────────────────── */}
      <div className="hero">
        <h1 className="hero-title">
          Bidirectional Indian Sign Language
          <span className="accent"> Translation System</span>
        </h1>
        <p className="hero-subtitle">
          Real-time translation between Indian Sign Language and English text,
          powered by deep learning and computer vision.
        </p>
        <BackendStatus />
      </div>

      {/* ── Feature cards ────────────────────────────────────────── */}
      <div className="feature-grid">
        <Link to="/sign-to-text" className="feature-card card">
          <div className="feature-icon">✋</div>
          <h2>Sign → Text</h2>
          <p>
            Use your webcam to perform ISL signs and get real-time English text
            translation using our CNN + BiLSTM + Attention model.
          </p>
          <span className="feature-cta">Start Translating →</span>
        </Link>

        <Link to="/text-to-sign" className="feature-card card">
          <div className="feature-icon">📝</div>
          <h2>Text → Sign</h2>
          <p>
            Type English text and watch our avatar demonstrate the corresponding
            Indian Sign Language gestures with SOV reordering.
          </p>
          <span className="feature-cta">Try It Out →</span>
        </Link>
      </div>

      {/* ── Tech stack ───────────────────────────────────────────── */}
      <div className="tech-section">
        <h3>Technology Stack</h3>
        <div className="tech-pills">
          {[
            'FastAPI', 'React 18', 'PyTorch', 'MediaPipe Holistic',
            'OpenCV', 'WebSocket', 'Docker', 'CNN + BiLSTM + Attention',
          ].map((tech) => (
            <span key={tech} className="tech-pill">{tech}</span>
          ))}
        </div>
      </div>

      {/* ── Datasets ─────────────────────────────────────────────── */}
      <div className="dataset-section card">
        <h3>Datasets Used</h3>
        <ul className="dataset-list">
          <li>
            <strong>Indian-Sign-Language-dataset</strong> — Static ISL gesture images for training
          </li>
          <li>
            <strong>ISLTranslate</strong> — Continuous sign language video corpus
          </li>
          <li>
            <strong>INCLUDE</strong> — Multimodal Indian language dataset
          </li>
        </ul>
      </div>
    </div>
  );
};

export default HomePage;

