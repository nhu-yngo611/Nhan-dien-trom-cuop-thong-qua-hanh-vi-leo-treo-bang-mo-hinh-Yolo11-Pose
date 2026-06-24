import streamlit as st
import cv2
import numpy as np
import yt_dlp
import hashlib
import uuid
from collections import deque
from tempfile import NamedTemporaryFile
from ultralytics import YOLO
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# ─────────────────────────────────────────────────────────────────────
# HẰNG SỐ NGƯỠNG – Calibrated cho hành vi leo trèo (CCTV, không chỉnh)
# ─────────────────────────────────────────────────────────────────────

# --- Ngưỡng tư thế (siết chặt để tránh false positive) ---
KNEE_ANGLE_MIN      = 40    # Góc gối tối thiểu – đi bộ thường > 140°, leo < 120°
KNEE_ANGLE_MAX      = 120   # Góc tối đa: chỉ bắt khi gối co mạnh
WRIST_ABOVE_SHD     = 0.08  # Cổ tay phải cao hơn vai ít nhất 8% frame (với tay thật sự)
BODY_TILT_DEG       = 30    # Thân nghiêng > 30° (đi bộ thường ~5°, leo ~40°+)
ANKLE_RISE_RATIO    = 0.05  # Cổ chân dịch lên ≥ 5% chiều cao frame

# --- Bộ lọc thời gian (chống false positive nhất thời) ---
ANKLE_HISTORY_LEN   = 20    # Lưu 20 frame lịch sử cổ chân
ANKLE_COMPARE_WIN   = 5     # So sánh trung bình 5 frame đầu vs 5 frame cuối
CLIMB_HISTORY_LEN   = 15    # Cửa sổ thời gian kiểm tra tính nhất quán
CLIMB_CONFIRM_MIN   = 8     # Cần phát hiện leo trong ít nhất 8/15 frame mới báo động

# --- Logic kết hợp bắt buộc ---
# Chỉ báo động khi có tổ hợp có ý nghĩa leo trèo thực sự:
#   Combo A: knee_bent  AND wrist_raised  (co người với tay lên = leo)
#   Combo B: knee_bent  AND ankle_rising  (co gối đồng thời chân đang lên = leo)
#   Combo C: body_tilt  AND ankle_rising  (nghiêng người + chân lên = leo)
# => Bất kỳ combo nào trên đủ điều kiện

COOLDOWN_FRAMES     = 25    # Duy trì cảnh báo thêm N frame sau khi mất dấu
CONF_THRESHOLD      = 0.30  # Ngưỡng tự tin ban ngày
CONF_THRESHOLD_NIGHT= 0.20  # Ngưỡng tự tin ban đêm
DARK_THRESHOLD      = 60    # Độ sáng trung bình (0-255) để coi là "tối"
GAMMA_NIGHT         = 0.50  # Gamma < 1 → làm sáng
MODEL_NAME          = "yolo11n-pose.pt"

# ─────────────────────────────────────────────────────────────────────
# KHỞI TẠO
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Climbing Detection – CCTV", layout="wide")
st.title("🔒 Hệ thống Phát hiện Leo trèo – YOLOv11 Pose")

@st.cache_resource(show_spinner=False)
def load_model():
    return YOLO(MODEL_NAME)

@st.cache_data(show_spinner=False)
def download_youtube(url):
    h = hashlib.md5(url.encode()).hexdigest()[:8]
    fname = f"yt_{h}.mp4"
    with yt_dlp.YoutubeDL({'format': 'best[ext=mp4]', 'outtmpl': fname, 'quiet': True}) as ydl:
        ydl.download([url])
    return fname

# ─────────────────────────────────────────────────────────────────────
# PIPELINE TĂNG SÁNG ĐÊM (3 bước)
# ─────────────────────────────────────────────────────────────────────
def is_dark_frame(img, threshold=DARK_THRESHOLD):
    """Trả về True nếu độ sáng trung bình của frame thấp hơn ngưỡng."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < threshold

def enhance_night(img, denoise=True):
    """
    Pipeline 3 bước cho camera đêm:
      1. Gamma correction  – kéo vùng tối lên
      2. CLAHE trên LAB    – tăng tương phản cục bộ (giữ màu tốt hơn YUV)
      3. Fast denoise      – khử nhiễu do khuếch đại ảnh tối
    """
    # Bước 1: Gamma correction (γ = 0.5 → sáng gấp ~2×)
    lut = np.array([(i / 255.0) ** GAMMA_NIGHT * 255
                    for i in range(256)], dtype=np.uint8)
    brightened = cv2.LUT(img, lut)

    # Bước 2: CLAHE trên kênh L của không gian LAB
    lab = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0,
                                    tileGridSize=(8, 8)).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Bước 3: Khử nhiễu (h=7 sáng, hColor=7 màu, templateW=7, searchW=21)
    if denoise:
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 7, 7, 7, 21)

    return enhanced

def preprocess_frame(img, night_mode: str):
    """
    night_mode:
      'auto'   – tự động phát hiện frame tối rồi áp dụng
      'on'     – luôn bật pipeline đêm
      'off'    – tắt hoàn toàn
    """
    if night_mode == 'off':
        return img, False
    dark = is_dark_frame(img)
    if night_mode == 'auto' and not dark:
        return img, False
    return enhance_night(img), True

def calc_angle(a, b, c):
    ba, bc = np.array(a) - np.array(b), np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def in_roi(pt, poly):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

# ─────────────────────────────────────────────────────────────────────
# PHÂN TÍCH TƯ THẾ LEO TRÈO – ngưỡng siết + tổ hợp cụ thể + bộ lọc thời gian
# ─────────────────────────────────────────────────────────────────────
def analyze_climbing(kpts, ankle_hist, climb_hist, tid, frame_h):
    """
    Trả về (is_climbing: bool, evidence: dict)

    Logic 2 tầng:
      Tầng 1 – Tư thế tức thời: kiểm tra 4 chỉ số khớp xương.
      Tầng 2 – Tổ hợp + Thời gian: chỉ báo động khi tổ hợp có ý nghĩa
               ĐÃ xuất hiện nhất quán trong ≥ CLIMB_CONFIRM_MIN frame gần nhất.
    """
    if len(kpts) < 17:
        return False, {}

    # COCO-17 keypoints
    l_sh, r_sh   = kpts[5],  kpts[6]
    l_wr, r_wr   = kpts[9],  kpts[10]
    l_hip, r_hip = kpts[11], kpts[12]
    l_kn, r_kn   = kpts[13], kpts[14]
    l_an, r_an   = kpts[15], kpts[16]

    ev = {"knee": False, "wrist": False, "tilt": False, "rise": False}

    # ① Góc gối co mạnh (chỉ bắt khi co thực sự: 40°–120°)
    for hip, kn, an in [(l_hip, l_kn, l_an), (r_hip, r_kn, r_an)]:
        if all(p[0] != 0 for p in [hip, kn, an]):
            angle = calc_angle(hip, kn, an)
            if KNEE_ANGLE_MIN < angle < KNEE_ANGLE_MAX:
                ev["knee"] = True
                break

    # ② Cổ tay cao rõ ràng hơn vai (≥ 8% chiều cao frame)
    for wr, sh in [(l_wr, l_sh), (r_wr, r_sh)]:
        if wr[0] != 0 and sh[0] != 0:
            if wr[1] < sh[1] - WRIST_ABOVE_SHD * frame_h:
                ev["wrist"] = True
                break

    # ③ Thân nghiêng rõ (> 30°) – đi bộ thường chỉ ~5°
    mid_sh  = ((l_sh[0]  + r_sh[0])  / 2, (l_sh[1]  + r_sh[1])  / 2)
    mid_hip = ((l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2)
    if mid_sh[0] != 0 and mid_hip[0] != 0:
        dx = abs(mid_sh[0] - mid_hip[0])
        dy = abs(mid_sh[1] - mid_hip[1]) + 1e-6
        if np.degrees(np.arctan(dx / dy)) > BODY_TILT_DEG:
            ev["tilt"] = True

    # ④ Cổ chân liên tục dịch lên (không phải chỉ một bước)
    an_y = None
    if   l_an[0] != 0 and r_an[0] != 0: an_y = (l_an[1] + r_an[1]) / 2
    elif l_an[0] != 0:                   an_y = l_an[1]
    elif r_an[0] != 0:                   an_y = r_an[1]

    if an_y is not None:
        if tid not in ankle_hist:
            ankle_hist[tid] = deque(maxlen=ANKLE_HISTORY_LEN)
        ankle_hist[tid].append(an_y)
        hist = list(ankle_hist[tid])
        if len(hist) >= ANKLE_COMPARE_WIN * 2:
            delta = np.mean(hist[:ANKLE_COMPARE_WIN]) - np.mean(hist[-ANKLE_COMPARE_WIN:])
            if delta > ANKLE_RISE_RATIO * frame_h:
                ev["rise"] = True

    # ── TẦNG 2: Kiểm tra tổ hợp có ý nghĩa leo trèo ────────────────
    # Combo A: gối co + tay lên  (với người vào hàng rào)
    combo_A = ev["knee"] and ev["wrist"]
    # Combo B: gối co + chân lên  (động tác bước qua)
    combo_B = ev["knee"] and ev["rise"]
    # Combo C: nghiêng người + chân lên  (bò/trèo qua vật cản)
    combo_C = ev["tilt"] and ev["rise"]

    frame_positive = combo_A or combo_B or combo_C
    ev["combo"] = "A" if combo_A else ("B" if combo_B else ("C" if combo_C else "-"))

    # ── TẦNG 3: Bộ lọc thời gian – tránh false positive nhất thời ──
    if tid not in climb_hist:
        climb_hist[tid] = deque(maxlen=CLIMB_HISTORY_LEN)
    climb_hist[tid].append(frame_positive)

    # Chỉ báo động khi đủ CLIMB_CONFIRM_MIN frame dương trong cửa sổ
    confirmed = sum(climb_hist[tid]) >= CLIMB_CONFIRM_MIN

    ev["confirmed"] = confirmed
    return confirmed, ev

def draw_alert(frame, kpts, ev, tid, blink):
    """Vẽ bounding box đỏ + nhãn chứng cứ lên người vi phạm."""
    valid = [(int(p[0]), int(p[1])) for p in kpts if p[0] != 0 and p[1] != 0]
    if not valid:
        return frame
    xs, ys = [p[0] for p in valid], [p[1] for p in valid]
    x1, y1 = max(0, min(xs)-20), max(0, min(ys)-20)
    x2, y2 = min(frame.shape[1], max(xs)+20), min(frame.shape[0], max(ys)+20)

    if blink:
        ov = frame.copy()
        cv2.rectangle(ov, (x1,y1), (x2,y2), (0,0,220), -1)
        cv2.addWeighted(ov, 0.28, frame, 0.72, 0, frame)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 3)

    tags = []
    if ev.get("knee"):  tags.append("GOI CO")
    if ev.get("wrist"): tags.append("TAY CAO")
    if ev.get("tilt"):  tags.append("NGHIENG")
    if ev.get("rise"):  tags.append("CHAN LEN")
    cv2.putText(frame, f"ID{tid}: {'|'.join(tags)}",
                (x1, max(18, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    return frame

# ─────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────
for k, v in [('video_path', None), ('video_id', None), ('canvas_key', 'cv_init')]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────
# SIDEBAR – NGUỒN VIDEO
# ─────────────────────────────────────────────────────────────────────
st.sidebar.header("Nguồn Video / Camera")
src = st.sidebar.selectbox("Chọn nguồn:", [
    "📁 Tải file lên",
    "🌐 YouTube URL",
    "📷 Webcam (Camera số 0)",
    "📡 RTSP / IP Camera",
])

video_source = None  # Sẽ là path file hoặc URL/int cho cv2.VideoCapture

if src == "📁 Tải file lên":
    f = st.sidebar.file_uploader("Chọn video:", type=["mp4", "avi", "mov"])
    if f:
        fid = f"{f.name}_{f.size}"
        if st.session_state.video_id != fid:
            with NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                tmp.write(f.read())
                st.session_state.video_path = tmp.name
            st.session_state.video_id   = fid
            st.session_state.canvas_key = f"cv_{uuid.uuid4().hex}"
    video_source = st.session_state.video_path

elif src == "🌐 YouTube URL":
    url = st.sidebar.text_input("Nhập YouTube URL:")
    if st.sidebar.button("Tải về"):
        with st.spinner("Đang tải..."):
            p = download_youtube(url)
            st.session_state.video_path = p
            st.session_state.video_id   = url
            st.session_state.canvas_key = f"cv_{uuid.uuid4().hex}"
            st.sidebar.success("Xong!")
    video_source = st.session_state.video_path

elif src == "📷 Webcam (Camera số 0)":
    video_source = 0  # OpenCV sẽ mở camera index 0

elif src == "📡 RTSP / IP Camera":
    rtsp = st.sidebar.text_input("RTSP URL:", placeholder="rtsp://user:pass@192.168.1.x:554/stream")
    if rtsp:
        video_source = rtsp

# ─────────────────────────────────────────────────────────────────────
# SIDEBAR – CHẾ ĐỘ & CẤU HÌNH PHỤ
# ─────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.header("Chế độ Nhận diện")
mode = st.sidebar.radio("", ["🤖 Tự động (CCTV)", "🗺️ Vùng ROI thủ công"])

st.sidebar.markdown("---")
st.sidebar.subheader("🌙 Chế độ Ban Đêm")
night_mode_label = st.sidebar.radio(
    "Tăng sáng cho camera tối:",
    ["🟡 Tự động (Khuyến nghị)", "🟢 Luôn bật", "⚫ Tắt"],
    index=0,
    help="'Tự động' sẽ phát hiện frame tối và tự áp dụng pipeline 3 bước: Gamma → CLAHE-LAB → Denoise"
)
night_mode = 'auto' if 'Tự động' in night_mode_label else ('on' if 'bật' in night_mode_label else 'off')
model_choice = st.sidebar.selectbox("Model YOLO:", ["yolo11n-pose.pt", "yolo11s-pose.pt"],
                                    help="yolo11s-pose.pt chính xác hơn nhưng chậm hơn")

if "Tự động" in mode:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Ngưỡng phát hiện (Auto-calibrated):**")
    st.sidebar.markdown(f"""
| Chỉ số | Giá trị |
|---|---|
| Góc gối | {KNEE_ANGLE_MIN}°–{KNEE_ANGLE_MAX}° |
| Tay cao hơn vai | ≥{int(WRIST_ABOVE_SHD*100)}% khung |
| Thân nghiêng | >{BODY_TILT_DEG}° |
| Chân dịch lên | ≥{int(ANKLE_RISE_RATIO*100)}% khung |
| Xác nhận | ≥{CLIMB_CONFIRM_MIN}/{CLIMB_HISTORY_LEN} frame |
| Conf ban đêm | {CONF_THRESHOLD_NIGHT} |
""")
    st.sidebar.markdown("""
**Tổ hợp bắt buộc (chống false positive):**  
🔴 **Combo A:** gối co + tay lên cao  
🔴 **Combo B:** gối co + chân đang leo  
🔴 **Combo C:** thân nghiêng + chân đang leo  
⚠️ Đi bộ/chạy đơn lẻ **không** kích hoạt
""")

# ─────────────────────────────────────────────────────────────────────
# MAIN – AUTO MODE
# ─────────────────────────────────────────────────────────────────────
if "Tự động" in mode:
    st.subheader("🤖 Chế độ Tự động – CCTV Ready")
    col_info, col_run = st.columns([3, 1])
    with col_info:
        st.info(
            "Hệ thống tự động phân tích 4 chỉ số biomechanics: "
            "**① Góc gối co** · **② Cổ tay giơ cao** · "
            "**③ Thân nghiêng** · **④ Cổ chân đang leo lên**. "
            "Không cần cấu hình thêm."
        )
    with col_run:
        start = st.button("▶ BẮT ĐẦU", use_container_width=True, type="primary")

    if video_source is None and src not in ["📷 Webcam (Camera số 0)"]:
        st.warning("Vui lòng chọn nguồn video bên trái.")
    elif start:
        @st.cache_resource(show_spinner=False)
        def _get_model(name):
            return YOLO(name)

        model       = _get_model(model_choice)
        cap         = cv2.VideoCapture(video_source)
        is_live     = video_source == 0 or (isinstance(video_source, str) and video_source.startswith("rtsp"))
        placeholder = st.empty()
        stop_btn    = st.button("⏹ DỪNG", key="stop_auto")
        ankle_hist  = {}
        climb_hist  = {}   # Bộ lọc thời gian: {tid: deque[bool]}
        cooldown    = {}
        frame_count = 0

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                if is_live:
                    continue   # Camera tạm mất tín hiệu → thử lại
                else:
                    break

            frame_count += 1
            h, w = frame.shape[:2]

            # Tiền xử lý ban đêm: tự động hoặc theo cài đặt người dùng
            frame, is_night = preprocess_frame(frame, night_mode)
            conf = CONF_THRESHOLD_NIGHT if is_night else CONF_THRESHOLD

            # Hiển thị trạng thái ánh sáng góc dưới phải
            night_label = "[NIGHT MODE ON]" if is_night else ""
            if night_label:
                cv2.putText(frame, night_label, (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

            results = model.track(frame, persist=True, classes=0,
                                  conf=conf, verbose=False)

            annotated = results[0].plot() if results else frame.copy()
            if results and len(results) > 0:
                results[0].orig_img = frame.copy()
                annotated = results[0].plot()

            any_alarm = False
            blink     = (frame_count % 10) < 5

            if (results and results[0].keypoints is not None
                    and results[0].boxes is not None
                    and results[0].boxes.id is not None):

                kpts_all  = results[0].keypoints.xy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()

                for i, tid in enumerate(track_ids):
                    climbing, ev = analyze_climbing(kpts_all[i], ankle_hist, climb_hist, tid, h)

                    if climbing:
                        cooldown[tid] = COOLDOWN_FRAMES
                    elif cooldown.get(tid, 0) > 0:
                        cooldown[tid] -= 1

                    if cooldown.get(tid, 0) > 0:
                        any_alarm = True
                        if blink:
                            annotated = draw_alert(annotated, kpts_all[i], ev, tid, blink)

            # Banner toàn màn hình khi có báo động
            if any_alarm and blink:
                cv2.rectangle(annotated, (0, 0), (w, 65), (0, 0, 180), -1)
                cv2.putText(annotated, "!!! PHAT HIEN HANH VI LEO TREO !!!",
                            (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

            placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                               use_container_width=True)

        cap.release()
        if not is_live:
            st.success("✅ Hoàn thành phân tích.")
            st.balloons()

# ─────────────────────────────────────────────────────────────────────
# MAIN – ROI MODE
# ─────────────────────────────────────────────────────────────────────
else:
    st.subheader("🗺️ Chế độ ROI thủ công")

    if video_source is None:
        st.warning("Vui lòng chọn nguồn video bên trái.")
    elif isinstance(video_source, (int, str)) and (video_source == 0 or
         (isinstance(video_source, str) and video_source.startswith("rtsp"))):
        st.error("Chế độ ROI không hỗ trợ Webcam/RTSP. Vui lòng dùng chế độ Tự động.")
    else:
        cap2 = cv2.VideoCapture(video_source)
        total_f = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
        ret0, frame0 = cap2.read()
        cap2.release()

        if ret0:
            h, w = frame0.shape[:2]
            max_f = max(0, total_f - 1)

            st.sidebar.markdown("---")
            prev_idx = st.sidebar.slider("Tua chọn frame nền:", 0, max_f, min(int(max_f * 0.3), max_f))
            cap_prev = cv2.VideoCapture(video_source)
            cap_prev.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
            _, prev_frame = cap_prev.read()
            cap_prev.release()

            bg = prev_frame.copy()
            if night_mode in ('on',) or (night_mode == 'auto' and is_dark_frame(prev_frame)):
                bg, _ = preprocess_frame(prev_frame, night_mode)
            bg_img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))

            st.markdown("**BƯỚC 1:** Vẽ vùng giám sát (bấm đúp để kết thúc nét)")
            c1, c2 = st.columns([3, 1])
            with c1:
                dm = st.radio("Loại vùng:", ["🔴 Vùng Nguy Hiểm", "🟢 Vùng An Toàn"], horizontal=True)
            with c2:
                st.write("")
                if st.button("🗑️ Xóa hình vẽ", use_container_width=True):
                    st.session_state.canvas_key = f"cv_{uuid.uuid4().hex}"
                    st.rerun()

            sc = "red" if "Nguy" in dm else "green"
            cw = 800; ratio = cw / w; ch = int(h * ratio)

            canvas = st_canvas(fill_color="rgba(255,255,255,0.2)", stroke_width=3,
                               stroke_color=sc, background_image=bg_img,
                               update_streamlit=True, height=ch, width=cw,
                               drawing_mode="polygon", key=st.session_state.canvas_key)

            danger_z, safe_z = [], []
            if canvas.json_data:
                for obj in canvas.json_data["objects"]:
                    if obj["type"] == "path":
                        pts = [[int(p[1]/ratio), int(p[2]/ratio)]
                               for p in obj["path"]
                               if isinstance(p, list) and len(p) >= 3 and p[0] in ('M','L')]
                        if len(pts) >= 3:
                            arr = np.array(pts, np.int32)
                            col = str(obj.get("stroke","")).upper()
                            if "RED"   in col: danger_z.append(arr)
                            elif "GREEN" in col: safe_z.append(arr)

            st.info(f"Đã vẽ: {len(danger_z)} Vùng Nguy Hiểm | {len(safe_z)} Vùng An Toàn")
            st.markdown("---")

            if st.button("✅ XÁC NHẬN ROI VÀ CHẠY", use_container_width=True, type="primary"):
                if not danger_z:
                    st.warning("⚠️ Chưa vẽ Vùng Nguy Hiểm!")
                else:
                    model = load_model()
                    cap_r = cv2.VideoCapture(video_source)
                    cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ph  = st.empty()
                    fc  = 0; cd = 0; alarm = False

                    while cap_r.isOpened():
                        ret, frame = cap_r.read()
                        if not ret: break
                        fc += 1

                        frame, is_night = preprocess_frame(frame, night_mode)
                        conf = CONF_THRESHOLD_NIGHT if is_night else CONF_THRESHOLD

                        res = model.track(frame, persist=True, classes=0,
                                          conf=conf, verbose=False)
                        if res and len(res) > 0:
                            res[0].orig_img = frame.copy()
                            ann = res[0].plot()
                        else:
                            ann = frame.copy()

                        cur = False
                        if res and res[0].keypoints is not None and \
                           res[0].boxes is not None and res[0].boxes.id is not None:
                            kall = res[0].keypoints.xy.cpu().numpy()
                            tids = res[0].boxes.id.int().cpu().tolist()
                            for i, tid in enumerate(tids):
                                kp = kall[i]
                                if len(kp) < 17: continue
                                lw,rw = kp[9],kp[10]; lh,rh=kp[11],kp[12]
                                lk,rk = kp[13],kp[14]; la,ra=kp[15],kp[16]
                                hit = any(in_roi(pt, dz) for dz in danger_z
                                          for pt in [lw,rw,la,ra])
                                clmb = False
                                for hip,kn,an in [(lh,lk,la),(rh,rk,ra)]:
                                    if all(p[0]!=0 for p in [hip,kn,an]):
                                        if KNEE_ANGLE_MIN < calc_angle(hip,kn,an) < KNEE_ANGLE_MAX:
                                            clmb = True; break
                                if hit and clmb:
                                    cur = True
                                    for pt in [lw,rw,la,ra]:
                                        if pt[0]!=0 and any(in_roi(pt,dz) for dz in danger_z):
                                            cv2.circle(ann,(int(pt[0]),int(pt[1])),10,(0,0,255),-1)

                        if cur:  cd = COOLDOWN_FRAMES
                        if cd>0: alarm=True;  cd-=1
                        else:    alarm=False

                        for sz in safe_z:
                            cv2.polylines(ann,[sz],True,(0,255,0),2)
                            cv2.putText(ann,"SAFE",(sz[0][0],sz[0][1]-8),
                                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
                        for dz in danger_z:
                            blink = fc%10 < 5
                            if alarm and blink:
                                ov=ann.copy(); cv2.fillPoly(ov,[dz],(0,0,255))
                                cv2.addWeighted(ov,0.4,ann,0.6,0,ann)
                                cv2.polylines(ann,[dz],True,(0,0,255),4)
                                cv2.putText(ann,"!!! LEO TREO !!!",(dz[0][0],max(20,dz[0][1]-10)),
                                            cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),4)
                            else:
                                cv2.polylines(ann,[dz],True,(0,0,255),2)
                                cv2.putText(ann,"DANGER",(dz[0][0],dz[0][1]-8),
                                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)

                        ph.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)

                    cap_r.release()
                    st.success("✅ Hoàn thành phân tích.")
                    st.balloons()