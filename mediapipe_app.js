// Import thư viện MediaPipe
import { FaceDetector, FilesetResolver } from "./mediapipe_lib/vision_bundle.mjs";
// Lấy các phần tử DOM
const video = document.getElementById('webcam');
const outputCanvas = document.getElementById('output');
const outputCtx = outputCanvas.getContext('2d');

// --- Đây là canvas mục tiêu của bạn ---
const cropCanvas = document.getElementById('crop_canvas');
const cropCtx = cropCanvas.getContext('2d');
// ------------------------------------

let faceDetector;
let lastVideoTime = -1;

// 1. Hàm khởi tạo MediaPipe FaceDetector
async function createFaceDetector() {
    console.log("Đang tải mô hình...");
    const vision = await FilesetResolver.forVisionTasks(
        "./mediapipe_lib/wasm"
    );

    faceDetector = await FaceDetector.createFromOptions(vision, {
        baseOptions: {
            // Dùng file .tflite (BlazeFace)
            modelAssetPath: "mediapipe_lib/blaze_face_short_range.tflite",
            delegate: "GPU"
        },
        runningMode: "VIDEO" // Rất quan trọng để xử lý stream
    });
    console.log("Tải mô hình thành công!");

    // Khởi động webcam sau khi mô hình sẵn sàng
    setupWebcam();
}

// 2. Hàm thiết lập Webcam
async function setupWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        video.addEventListener('loadeddata', () => {
            // Cập nhật kích thước canvas
            outputCanvas.width = video.videoWidth;
            outputCanvas.height = video.videoHeight;
            // Bắt đầu vòng lặp phát hiện
            detectLoop();
        });
    } catch (e) {
        console.error("Lỗi webcam: ", e);
        alert("Không thể truy cập webcam.");
    }
}

// 3. Vòng lặp phát hiện (Hàm chính)
async function detectLoop() {
    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;

        // Phát hiện khuôn mặt từ video
        const detections = faceDetector.detectForVideo(video, Date.now()).detections;

        // Xóa canvas output
        outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);

        if (detections.length > 0) {
            // Lấy khuôn mặt đầu tiên
            const detection = detections[0];
            const bb = detection.boundingBox; // Bounding box

            // Tọa độ đã là pixel, không phải %
            // (Lưu ý: video đã bị lật CSS, nên tọa độ X cần được lật lại)
            const sx = video.videoWidth - bb.originX - bb.width; // Lật X
            const sy = bb.originY;
            const sWidth = bb.width;
            const sHeight = bb.height;

            // ---- PHẦN QUAN TRỌNG: CROP ẢNH ----

            // 1. Đặt kích thước cho canvas crop
            cropCanvas.width = sWidth;
            cropCanvas.height = sHeight;

            // 2. "Crop" bằng cách vẽ chỉ phần đó của video lên canvas_crop
            // (Lưu ý: Phải lật context của cropCanvas nếu muốn ảnh crop đúng)
            cropCtx.scale(-1, 1); // Lật ngang canvas crop
            cropCtx.drawImage(
                video, // Nguồn là thẻ video
                sx, sy, sWidth, sHeight, // Tọa độ nguồn (Source)
                -sWidth, 0, sWidth, sHeight // Tọa độ đích (Destination), lật X
            );
            // Reset transform
            cropCtx.setTransform(1, 0, 0, 1, 0, 0);

            // ------------------------------------


            // Lấy dữ liệu ảnh đã crop (ví dụ: gửi đi)
            // const croppedImageData = cropCanvas.toDataURL('image/jpeg');
            // console.log("Đã crop:", croppedImageData.substring(0, 50) + "...");
            // (Đây là nơi bạn gọi model nhận diện của mình)


            // Vẽ hộp lên canvas output để minh họa
            outputCtx.strokeStyle = 'lime';
            outputCtx.lineWidth = 2;
            outputCtx.strokeRect(sx, sy, sWidth, sHeight);

        } else {
            // Nếu không có mặt, xóa canvas crop
            cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
        }
    }

    // Chạy lại vòng lặp
    requestAnimationFrame(detectLoop);
}

// Khởi chạy
createFaceDetector();