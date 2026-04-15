import React, { useState, useCallback } from 'react';
import AvatarPlayer from '../components/AvatarPlayer';
import { textToSign } from '../services/api';
import './TextToSignPage.css';

const MAX_CHARS = 500;

const EXAMPLE_SENTENCES = [
  'Hello how are you',
  'My name is Sahil',
  'Thank you for your help',
  'I want to learn sign language',
  'Good morning friend',
  'Please come to school',
  'I am happy today',
  'Where is the hospital',
];

// ── Skeleton loader ───────────────────────────────────────────────────────────
const AvatarSkeleton = () => (
  <div className="avatar-skeleton">
    <div className="skeleton-canvas pulse" />
    <div className="skeleton-controls">
      <div className="skeleton-btn pulse" />
      <div className="skeleton-btn pulse" />
    </div>
  </div>
);

// ── Gloss token with copy ─────────────────────────────────────────────────────
const GlossCard = ({ tokens }) => {
  const [copied, setCopied] = useState(false);
  const glossText = tokens.join(' ');

  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(glossText).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }, [glossText]);

  return (
    <div className="card gloss-card">
      <div className="gloss-header">
        <h3>ISL Gloss Tokens</h3>
        <button className="copy-btn" onClick={handleCopy}>
          {copied ? '✅ Copied' : '📋 Copy'}
        </button>
      </div>
      <div className="gloss-tokens">
        {tokens.map((token, idx) => (
          <span key={idx} className="gloss-token">
            {token}
          </span>
        ))}
      </div>
    </div>
  );
};

// ── Page component ────────────────────────────────────────────────────────────
const TextToSignPage = () => {
  const [inputText, setInputText] = useState('');
  const [result,    setResult]    = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error,     setError]     = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    const text = inputText.trim();
    if (!text) return;

    setIsLoading(true);
    setError(null);
    try {
      const data = await textToSign(text);
      setResult(data);
    } catch (err) {
      const msg = err?.response?.data?.message || err?.message || 'Conversion failed.';
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  };

  const remaining = MAX_CHARS - inputText.length;

  return (
    <div className="container text-to-sign-page">
      <h1>📝 Text → Sign Language</h1>
      <p className="page-description">
        Type an English sentence and see the corresponding Indian Sign Language
        animation performed by our avatar.
      </p>

      <div className="tts-layout">
        {/* ── Left column ──────────────────────────────────────────── */}
        <div className="tts-left">
          <form className="card input-card" onSubmit={handleSubmit}>
            <h3>Enter Text</h3>
            <div className="textarea-wrap">
              <textarea
                className="text-input"
                value={inputText}
                maxLength={MAX_CHARS}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Type an English sentence…"
                rows={3}
              />
              <span className={`char-count ${remaining < 50 ? 'warn' : ''}`}>
                {remaining} chars left
              </span>
            </div>
            <button
              className="btn btn-primary"
              type="submit"
              disabled={isLoading || !inputText.trim()}
            >
              {isLoading ? '⏳ Converting…' : '🤟 Translate to Sign'}
            </button>
          </form>

          {/* ── Example sentences ──────────────────────────────────── */}
          <div className="card examples-card">
            <h3>Example Sentences</h3>
            <div className="example-list">
              {EXAMPLE_SENTENCES.map((sentence) => (
                <button
                  key={sentence}
                  className="example-btn"
                  onClick={() => setInputText(sentence)}
                >
                  {sentence}
                </button>
              ))}
            </div>
          </div>

          {/* ── Gloss tokens ────────────────────────────────────────── */}
          {result && <GlossCard tokens={result.gloss_tokens} />}

          {error && <div className="error-message">⚠ {error}</div>}
        </div>

        {/* ── Right column ─────────────────────────────────────────── */}
        <div className="tts-right">
          <div className="card">
            <h3>🧑 Avatar Animation</h3>
            {isLoading
              ? <AvatarSkeleton />
              : <AvatarPlayer frames={result?.frames || []} />
            }
            {result && (
              <p className="frame-info">
                {result.frames?.length ?? 0} frames &nbsp;·&nbsp;
                {result.gloss_tokens?.length ?? 0} gloss tokens
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default TextToSignPage;

