import {
  FaceLandmarker,
  FilesetResolver
} from "/static/mediapipe_lib/vision_bundle.mjs";

const video = document.getElementById('webcam');
const canvas = document.getElementById('output');
const ctx = canvas.getContext('2d');
const captureBtn = document.getElementById('captureBtn');
const log = document.getElementById('log');

let detector;
let lastVideoTime = -1;

async function init() {
  const vision = await FilesetResolver.forVisionTasks(
    "/static/mediapipe_lib/wasm"
  );

  detector = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "/static/mediapipe_lib/face_landmarker.task",
      delegate: "GPU",
    },
    outputFaceBlendshapes: false,
    runningMode: "VIDEO",
    numFaces: 1,
  });
  // log("Đã tải xong model. Đang khởi động webcam...");

  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
  video.onloadedmetadata = () => {
    video.play();
    requestAnimationFrame(detectLoop);
  };
}

async function detectLoop() {
  if (!detector) return;
  const results = await detector.detectForVideo(video, performance.now());
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  if (results.faceLandmarks && results.faceLandmarks.length > 0) {
    const lm = results.faceLandmarks[0];
    ctx.fillStyle = "red";
    for (const p of lm) {
      ctx.beginPath();
      ctx.arc(p.x * canvas.width, p.y * canvas.height, 1.5, 0, 2 * Math.PI);
      ctx.fill();
    }
    window.lastLandmarks = lm;
  }
  requestAnimationFrame(detectLoop);
}

// Convert landmarks → 5 điểm
function getFivePoints(lm) {
  const pick = idxs =>
    idxs.reduce(
      (s, i) => ({ x: s.x + lm[i].x, y: s.y + lm[i].y }),
      { x: 0, y: 0 }
    );
  const avg = (p, n) => ({ x: (p.x / n) * canvas.width, y: (p.y / n) * canvas.height });
  const LE = avg(pick([33, 133, 160, 159]), 4);
  const RE = avg(pick([362, 263, 387, 386]), 4);
  const NO = avg(pick([1]), 1);
  const ML = avg(pick([61, 146]), 2);
  const MR = avg(pick([291, 375]), 2);
  return [LE, RE, NO, ML, MR];
}

captureBtn.onclick = async () => {
  if (!window.lastLandmarks) {
    log.textContent = "Không có khuôn mặt nào!";
    return;
  }
  const fivePoints = getFivePoints(window.lastLandmarks);
  const blob = await new Promise(res => canvas.toBlob(res, "image/jpeg", 0.9));
  const b64 = await blobToBase64(blob);

  const resp = await fetch("/api/face_upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: b64,
      five_points: fivePoints
    })
  });
  const data = await resp.json();
  log.textContent = JSON.stringify(data, null, 2);
};

function blobToBase64(blob) {
  return new Promise((res) => {
    const r = new FileReader();
    r.onloadend = () => res(r.result.split(",")[1]);
    r.readAsDataURL(blob);
  });
}

init();
