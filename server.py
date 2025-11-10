import traceback

from flask import Flask, request, jsonify, send_from_directory
import base64, cv2, numpy as np, sqlite3, os
from datetime import datetime
from insightface.app import FaceAnalysis
from flask_cors import CORS


app = Flask(__name__, static_folder='static')
# Init SQLite
DB_PATH = "face_store.db"
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id TEXT,
        embedding BLOB,
        created_at TEXT
    )""")
    conn.commit()
    conn.close()
init_db()

# Init ArcFace model
app_face = FaceAnalysis(name='buffalo_l')
app_face.prepare(ctx_id=-1, det_size=(112, 112)) # 0 gpu, -1 cpu

# 5 điểm chuẩn ArcFace (112x112)
DST_112 = np.array([
    [30.2946, 51.6963],
    [65.5318, 51.5014],
    [48.0252, 71.7366],
    [33.5493, 92.3655],
    [62.7299, 92.2041]
], dtype=np.float32)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

# @app.route('/api/face_upload', methods=['POST'])
# def face_upload():
#     data = request.get_json()
#     img_b64 = data.get('image_base64')
#     five = data.get('five_points')
#
#     if not img_b64 or not five:
#         return jsonify({'error': 'missing data'}), 400
#
#     img = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
#     src = np.array([[p['x'], p['y']] for p in five], dtype=np.float32)
#     dst = DST_112.copy()
#     M, _ = cv2.estimateAffinePartial2D(src, dst)
#     aligned = cv2.warpAffine(img, M, (112, 112))
#     aligned_rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
#
#     # Lấy embedding từ ArcFace
#     faces = app_face.get(aligned_rgb)
#     if len(faces) == 0:
#         return jsonify({'error': 'no face found'}), 400
#
#     emb = faces[0].embedding.astype(np.float32)
#     person_id = f"person_{int(datetime.now().timestamp())}"
#
#     # Lưu vào SQLite
#     conn = sqlite3.connect(DB_PATH)
#     cur = conn.cursor()
#     cur.execute("INSERT INTO embeddings (person_id, embedding, created_at) VALUES (?, ?, ?)",
#                 (person_id, emb.tobytes(), datetime.now().isoformat()))
#     conn.commit()
#     conn.close()
#
#     return jsonify({
#         'person_id': person_id,
#         'embedding_len': len(emb),
#         'status': 'saved'
#     })

@app.route('/api/face_upload', methods=['POST'])
def face_upload():
    try:  # Thêm try...except để bắt lỗi
        data = request.get_json()
        img_b64 = data.get('image_base64')
        five = data.get('five_points')

        if not img_b64 or not five:
            return jsonify({'error': 'missing data'}), 400

        img = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
        src = np.array([[p['x'], p['y']] for p in five], dtype=np.float32)
        dst = DST_112.copy()
        M, _ = cv2.estimateAffinePartial2D(src, dst)
        aligned = cv2.warpAffine(img, M, (112, 112))
        aligned_rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)  # Shape (112, 112, 3)

        # ---- SỬA LỖI TỪ ĐÂY ----

        # 'app_face.get()' sẽ chạy lại detection -> GÂY LỖI
        # Ta gọi thẳng model trích xuất (rec_model) vì đã có ảnh aligned.

        # Model ONNX yêu cầu input shape (B, C, H, W)

        # 1. Chuyển (H, W, C) -> (C, H, W)
        # (112, 112, 3) -> (3, 112, 112)
        input_blob = np.transpose(aligned_rgb, (2, 0, 1))

        # 2. Thêm chiều batch (B) -> (B, C, H, W)
        # (3, 112, 112) -> (1, 3, 112, 112)
        input_blob = np.expand_dims(input_blob, axis=0)

        # 3. Chạy model (dùng session ONNX trực tiếp)
        # Model đã được chuẩn hóa, không cần xử lý thêm
        rec_model = app_face.models['recognition']
        emb_array = rec_model.session.run(
            rec_model.output_names,
            {rec_model.input_name: input_blob.astype(np.float32)}
        )[0]  # Lấy output đầu tiên

        # 4. emb_array có shape (1, 512), .flatten() để thành (512,)
        emb = emb_array.flatten().astype(np.float32)

        # ---- HẾT PHẦN SỬA ----

        person_id = f"person_{int(datetime.now().timestamp())}"

        # Lưu vào SQLite
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO embeddings (person_id, embedding, created_at) VALUES (?, ?, ?)",
                    (person_id, emb.tobytes(), datetime.now().isoformat()))
        conn.commit()
        conn.close()

        return jsonify({
            'person_id': person_id,
            'embedding_len': len(emb),
            'status': 'saved'
        })

    except Exception as e:
        print(f"Lỗi nghiêm trọng xảy ra: {e}")
        traceback.print_exc()  # In chi tiết lỗi ra console
        return jsonify({"error": "Lỗi máy chủ nội bộ"}), 500

@app.route('/api/all_embeddings', methods=['GET'])
def get_all():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, person_id, created_at FROM embeddings ORDER BY id DESC")
    data = cur.fetchall()
    conn.close()
    return jsonify(data)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
