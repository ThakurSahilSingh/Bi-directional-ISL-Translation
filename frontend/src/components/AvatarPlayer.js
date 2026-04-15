import React, { useState, useEffect, useRef, useCallback } from 'react';
import './AvatarPlayer.css';

// â”€â”€ Drawing helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
function drawAvatar(ctx, W, H, frame) {
  ctx.clearRect(0, 0, W, H);

  // Background gradient
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, '#0f0f1a');
  grad.addColorStop(1, '#16213e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  if (!frame) {
    // Idle pose â€” hands at sides
    ctx.fillStyle = 'rgba(255,255,255,0.15)';
    ctx.font = '14px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Waiting for animationâ€¦', W / 2, H / 2);
    return;
  }

  const lm    = frame.landmarks || {};
  const rh    = lm.right_hand || [0.65, 0.65, 0];
  const lh    = lm.left_hand  || [0.35, 0.65, 0];
  const tilt  = lm.head_tilt  || [0, 0, 0];

  // â”€â”€ Head â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  const headX = W * 0.5 + tilt[0];
  const headY = H * 0.16 + tilt[1];

  ctx.beginPath();
  ctx.arc(headX, headY, 36, 0, Math.PI * 2);
  const skinGrad = ctx.createRadialGradient(headX - 8, headY - 8, 5, headX, headY, 36);
  skinGrad.addColorStop(0, '#ffe0bd');
  skinGrad.addColorStop(1, '#d4a574');
  ctx.fillStyle = skinGrad;
  ctx.fill();
  ctx.strokeStyle = '#e94560';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Eyes
  ctx.fillStyle = '#2c1810';
  [[headX - 12, headY - 6], [headX + 12, headY - 6]].forEach(([ex, ey]) => {
    ctx.beginPath();
    ctx.arc(ex, ey, 4.5, 0, Math.PI * 2);
    ctx.fill();
    // Pupil highlight
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(ex + 1.5, ey - 1.5, 1.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#2c1810';
  });

  // Smile
  ctx.beginPath();
  ctx.arc(headX, headY + 8, 13, 0.15 * Math.PI, 0.85 * Math.PI);
  ctx.strokeStyle = '#c0764a';
  ctx.lineWidth = 2;
  ctx.stroke();

  // â”€â”€ Body â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  const bodyTop    = headY + 36;
  const bodyBottom = H * 0.67;
  const bodyGrad   = ctx.createLinearGradient(headX - 30, bodyTop, headX + 30, bodyBottom);
  bodyGrad.addColorStop(0, '#e94560');
  bodyGrad.addColorStop(1, '#c0253e');

  // Torso rectangle
  ctx.beginPath();
  ctx.roundRect(headX - 28, bodyTop + 10, 56, bodyBottom - bodyTop - 10, 8);
  ctx.fillStyle = bodyGrad;
  ctx.fill();

  // â”€â”€ Arms â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  const shoulderY = bodyTop + 22;
  const rhX = W * rh[0];
  const rhY = H * rh[1];
  const lhX = W * lh[0];
  const lhY = H * lh[1];

  // Right arm
  ctx.beginPath();
  ctx.moveTo(headX + 28, shoulderY);
  ctx.quadraticCurveTo(
    headX + 50, shoulderY + (rhY - shoulderY) * 0.5,
    rhX, rhY
  );
  ctx.strokeStyle = '#e94560';
  ctx.lineWidth = 6;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Left arm
  ctx.beginPath();
  ctx.moveTo(headX - 28, shoulderY);
  ctx.quadraticCurveTo(
    headX - 50, shoulderY + (lhY - shoulderY) * 0.5,
    lhX, lhY
  );
  ctx.stroke();

  // Hand circles
  [{ x: rhX, y: rhY }, { x: lhX, y: lhY }].forEach(({ x, y }) => {
    const hg = ctx.createRadialGradient(x - 3, y - 3, 2, x, y, 14);
    hg.addColorStop(0, '#ffe0bd');
    hg.addColorStop(1, '#d4a574');
    ctx.beginPath();
    ctx.arc(x, y, 14, 0, Math.PI * 2);
    ctx.fillStyle = hg;
    ctx.fill();
    ctx.strokeStyle = '#e94560';
    ctx.lineWidth = 2;
    ctx.stroke();
  });

  // â”€â”€ Legs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  ctx.strokeStyle = '#c0253e';
  ctx.lineWidth = 6;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(headX - 12, bodyBottom);
  ctx.lineTo(headX - 18, H * 0.9);
  ctx.moveTo(headX + 12, bodyBottom);
  ctx.lineTo(headX + 18, H * 0.9);
  ctx.stroke();

  // â”€â”€ Gloss label â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  const label = frame.gloss || '';
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.fillRect(0, H - 44, W, 44);
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 20px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(label, W / 2, H - 14);
}

// â”€â”€ Component â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
const AvatarPlayer = ({ frames }) => {
  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying]        = useState(false);
  const [speed, setSpeed]                = useState(1.0);
  const canvasRef = useRef(null);
  const timerRef  = useRef(null);

  // Draw whenever frame or frames change
  useEffect(() => {
    if (!canvasRef.current) return;
    const ctx = canvasRef.current.getContext('2d');
    const { width: W, height: H } = canvasRef.current;
    const frame = frames && frames.length > 0 ? frames[currentFrame] : null;
    drawAvatar(ctx, W, H, frame);
  }, [currentFrame, frames]);

  // Auto-play logic
  useEffect(() => {
    if (!isPlaying || !frames || frames.length === 0) return;
    const frame    = frames[currentFrame];
    const duration = (frame?.duration_ms || 800) / speed;

    timerRef.current = setTimeout(() => {
      if (currentFrame < frames.length - 1) {
        setCurrentFrame((prev) => prev + 1);
      } else {
        setIsPlaying(false);
      }
    }, duration);

    return () => clearTimeout(timerRef.current);
  }, [isPlaying, currentFrame, frames, speed]);

  const handlePlay = useCallback(() => {
    clearTimeout(timerRef.current);   // cancel any pending timer
    setCurrentFrame(0);
    setIsPlaying(true);
  }, []);

  const handleStop = useCallback(() => {
    clearTimeout(timerRef.current);
    setIsPlaying(false);
  }, []);

  const handleScrub = (e) => {
    setIsPlaying(false);
    setCurrentFrame(Number(e.target.value));
  };

  const hasFrames = frames && frames.length > 0;

  return (
    <div className="avatar-player">
      <canvas
        ref={canvasRef}
        width={400}
        height={480}
        className="avatar-canvas"
      />

      {/* Scrub bar */}
      {hasFrames && (
        <input
          type="range"
          className="scrub-bar"
          min={0}
          max={frames.length - 1}
          value={currentFrame}
          onChange={handleScrub}
        />
      )}

      <div className="avatar-controls">
        <button className="btn btn-primary" onClick={handlePlay} disabled={!hasFrames}>
          â–¶ Play
        </button>
        <button className="btn btn-secondary" onClick={handleStop} disabled={!isPlaying}>
          â¹ Stop
        </button>

        {/* Speed selector */}
        <select
          className="speed-select"
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
        >
          <option value={0.5}>0.5Ã—</option>
          <option value={1.0}>1Ã—</option>
          <option value={1.5}>1.5Ã—</option>
          <option value={2.0}>2Ã—</option>
        </select>

        {hasFrames && (
          <span className="frame-counter">
            {currentFrame + 1} / {frames.length}
          </span>
        )}
      </div>
    </div>
  );
};

export default AvatarPlayer;
