/* global poseDetection, tf */
(() => {
  const poseImage = document.getElementById('poseImage');
  const poseCanvas = document.getElementById('poseCanvas');
  const poseCtx = poseCanvas.getContext('2d');
  const liveCanvas = document.getElementById('liveCanvas');
  const liveCtx = liveCanvas.getContext('2d');
  const webcam = document.getElementById('webcam');
  const progressFill = document.getElementById('progressFill');
  const progressText = document.getElementById('progressText');
  const statusMsg = document.getElementById('statusMsg');
  const finalTimeEl = document.getElementById('finalTime');

  const imageList = [
    './image/1.jpg',
    './image/2.jpg',
    './image/3.jpg',
    './image/4.jpg'
  ];

  let detector; // MoveNet detector
  let currentIndex = 0;
  let targetPoseKeypoints = null; // normalized keypoints for the current image
  let startTimeMs = null;
  let finished = false;

  function setStatus(text) {
    statusMsg.textContent = text;
  }

  function setProgress(p) {
    const clamped = Math.max(0, Math.min(100, Math.round(p)));
    progressFill.style.width = clamped + '%';
    progressText.textContent = `일치도: ${clamped}%`;
  }

  function resizeCanvasesToContainer() {
    const mediaBoxes = document.querySelectorAll('.panel .media');
    mediaBoxes.forEach(box => {
      const rect = box.getBoundingClientRect();
      const c = box.querySelector('canvas');
      if (c) {
        c.width = Math.max(1, Math.floor(rect.width));
        c.height = Math.max(1, Math.floor(rect.height));
      }
    });
  }

  window.addEventListener('resize', resizeCanvasesToContainer);

  async function setupCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    webcam.srcObject = stream;
    await new Promise(res => (webcam.onloadedmetadata = () => res()));
  }

  async function loadDetector() {
    const model = poseDetection.SupportedModels.MoveNet;
    detector = await poseDetection.createDetector(model, {
      modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
      enableSmoothing: true
    });
  }

  function drawKeypoints(ctx, keypoints, color = '#7c4dff') {
    ctx.save();
    ctx.lineWidth = 4;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    for (const kp of keypoints) {
      if (kp.score == null || kp.score < 0.2) continue;
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, 4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function normalizeKeypoints(keypoints) {
    // Convert to [x, y] normalized by bounding box size; center at bbox origin
    const valid = keypoints.filter(k => k.score == null || k.score > 0.2);
    if (valid.length === 0) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const k of valid) {
      minX = Math.min(minX, k.x);
      minY = Math.min(minY, k.y);
      maxX = Math.max(maxX, k.x);
      maxY = Math.max(maxY, k.y);
    }
    const width = Math.max(1, maxX - minX);
    const height = Math.max(1, maxY - minY);
    // Use max dimension to make scale invariant and preserve aspect differences less
    const scale = Math.max(width, height);
    return keypoints.map(k => ({
      x: (k.x - minX) / scale,
      y: (k.y - minY) / scale,
      score: k.score ?? 1
    }));
  }

  function computeSimilarity(kpsA, kpsB) {
    if (!kpsA || !kpsB) return 0;
    const n = Math.min(kpsA.length, kpsB.length);
    if (n === 0) return 0;
    let sum = 0;
    let weightSum = 0;
    for (let i = 0; i < n; i++) {
      const a = kpsA[i];
      const b = kpsB[i];
      const w = Math.min(a.score ?? 1, b.score ?? 1);
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const dist = Math.hypot(dx, dy);
      const sim = Math.max(0, 1 - dist); // 0..1
      sum += sim * w;
      weightSum += w;
    }
    const score01 = weightSum > 0 ? sum / weightSum : 0;
    return Math.round(score01 * 100);
  }

  async function estimateFromImage(imgEl, canvas, ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // Draw image to canvas to align coordinates
    ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
    const poses = await detector.estimatePoses(canvas, { flipHorizontal: false });
    const pose = poses[0];
    if (pose && pose.keypoints) {
      drawKeypoints(ctx, pose.keypoints, '#6ee7ff');
      return normalizeKeypoints(pose.keypoints.map(k => ({ x: k.x, y: k.y, score: k.score })));
    }
    return null;
  }

  async function estimateFromVideo(videoEl, canvas, ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    const poses = await detector.estimatePoses(canvas, { flipHorizontal: true });
    const pose = poses[0];
    if (pose && pose.keypoints) {
      drawKeypoints(ctx, pose.keypoints, '#7c4dff');
      return normalizeKeypoints(pose.keypoints.map(k => ({ x: k.x, y: k.y, score: k.score })));
    }
    return null;
  }

  async function loadCurrentImageAndTarget() {
    return new Promise((resolve, reject) => {
      poseImage.onload = async () => {
        try {
          targetPoseKeypoints = await estimateFromImage(poseImage, poseCanvas, poseCtx);
          resolve();
        } catch (e) {
          reject(e);
        }
      };
      poseImage.onerror = reject;
      poseImage.src = imageList[currentIndex];
    });
  }

  async function gameLoop() {
    if (finished) return;
    try {
      const liveKps = await estimateFromVideo(webcam, liveCanvas, liveCtx);
      const score = computeSimilarity(liveKps, targetPoseKeypoints);
      setProgress(score);
      if (score >= 80) {
        currentIndex += 1;
        if (currentIndex >= imageList.length) {
          finished = true;
          const elapsedSec = ((performance.now() - startTimeMs) / 1000).toFixed(1);
          finalTimeEl.textContent = `완료! 총 소요 시간: ${elapsedSec}초`;
          setStatus('모두 완료했습니다!');
          return;
        }
        setStatus(`다음 포즈로 이동 (${currentIndex}/${imageList.length})`);
        await loadCurrentImageAndTarget();
        setProgress(0);
      }
    } catch (e) {
      console.error(e);
    } finally {
      requestAnimationFrame(gameLoop);
    }
  }

  async function init() {
    try {
      resizeCanvasesToContainer();
      await setupCamera();
      resizeCanvasesToContainer();
      await loadDetector();
      await loadCurrentImageAndTarget();
      startTimeMs = performance.now();
      setStatus(`시작! (1/${imageList.length}) 포즈를 맞춰보세요`);
      requestAnimationFrame(gameLoop);
    } catch (e) {
      console.error(e);
      setStatus('초기화 중 오류가 발생했습니다. 콘솔을 확인하세요.');
    }
  }

  // iOS autoplay handling: kick off on first gesture if needed
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();


