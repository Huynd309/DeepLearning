"""Giao diện kéo thả ảnh chạy local: python -m landcover.web."""
import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD = 10 * 1024 * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "results/custom_cnn_01/checkpoints/custom_cnn.pt"
    parser.add_argument("--checkpoint", type=Path, default=default)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
    from .predict import load_predictor

    print("Đang nạp mô hình…", flush=True)
    classify = load_predictor(args.checkpoint, "cpu")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, (ROOT / "landcover/static/index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/health":
                self.reply(200, {"ready": True, "model": classify.model_name})
            else:
                self.reply(404, {"error": "Không tìm thấy trang."})

        def do_POST(self):
            if self.path != "/predict":
                self.reply(404, {"error": "Không tìm thấy chức năng."})
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.reply(403, {"error": "Yêu cầu không hợp lệ."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_UPLOAD:
                    self.reply(413, {"error": "Chọn ảnh lớn hơn 0 và không quá 10 MB."})
                    return
                content = self.rfile.read(size)
                with Image.open(BytesIO(content)) as original:
                    if original.width * original.height > 25_000_000:
                        self.reply(413, {"error": "Ảnh quá lớn. Hãy cắt ảnh xuống dưới 25 triệu pixel."})
                        return
                    image = ImageOps.exif_transpose(original).convert("RGB")
                scores = classify(image)
                self.reply(200, {"prediction": scores[0]["nhan"], "scores": scores})
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
                self.reply(400, {"error": "Không đọc được ảnh. Hãy chọn ảnh JPG, PNG hoặc WebP hợp lệ."})
            except Exception:
                traceback.print_exc()
                self.reply(500, {"error": "Dự đoán thất bại. Kiểm tra Terminal rồi thử lại."})

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Mở http://127.0.0.1:{args.port} — Ctrl+C để dừng.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
