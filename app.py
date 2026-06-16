import streamlit as st
import cv2
import numpy as np
import yt_dlp
import hashlib
import os
import uuid  # Thư viện sinh mã ID ngẫu nhiên không bao giờ trùng lặp
from tempfile import NamedTemporaryFile
from ultralytics import YOLO
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# 1. CẤU HÌNH TRANG & KHỞI TẠO CACHE
# Cài đặt tiêu đề tab trên trình duyệt và cho phép giao diện dàn tràn màn hình (wide)
st.set_page_config(page_title="AI Climbing Detection", layout="wide")
st.title(" Hệ thống Phát hiện Hành vi Leo trèo bằng YOLOv11-Pose")

# Sử dụng @st.cache_resource để lưu mô hình AI vào RAM. 
# Tránh việc mỗi lần người dùng bấm nút là phải load lại AI từ ổ cứng rất chậm.
@st.cache_resource(show_spinner=False)
def load_yolo_model():
    # Load trực tiếp file weights của phiên bản Nano siêu nhẹ
    return YOLO("yolo11n-pose.pt")

# Lưu bộ nhớ đệm cho quá trình tải video YouTube
@st.cache_data(show_spinner=False)
def download_youtube_video(url):
    # Băm (hash) cái link YouTube thành một chuỗi mã ngẫu nhiên 8 ký tự
    # Giúp mỗi video có một cái tên file độc nhất, không bị dính file cũ (Cache miss)
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
    unique_filename = f'youtube_{url_hash}.mp4'
    
    # Cấu hình tải video: chọn định dạng mp4 nét nhất và tắt thông báo rác (quiet)
    ydl_opts = {
        'format': 'best[ext=mp4]',
        'outtmpl': unique_filename, 
        'quiet': True,
    }
    
    # Mở yt_dlp và thực thi lệnh tải
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
        
    return unique_filename # Trả về đường dẫn của file mp4 vừa tải

# HÀM TOÁN HỌC VÀ XỬ LÝ ẢNH CỐT LÕI

# Hàm tính góc giữa 3 điểm (Vector Math)
def calculate_angle(a, b, c):
    # Tạo vector ba (từ b hướng về a) và vector bc (từ b hướng về c)
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    # Tính cosine của góc hợp bởi 2 vector bằng công thức: Tích vô hướng / Tích độ dài
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    # Dùng hàm arccos để suy ra góc (radian) rồi đổi sang độ (degrees)
    # np.clip để ép giá trị nằm trong khoảng [-1, 1] tránh lỗi toán học của arccos
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

# Hàm kiểm tra xem 1 điểm (tọa độ khớp xương) có nằm trong vùng vẽ đa giác hay không
def is_point_in_roi(point, roi_poly):
    # Hàm pointPolygonTest của OpenCV chính là thuật toán Ray Casting (phát tia)
    # Trả về >= 0 nếu điểm nằm ở viền hoặc nằm bên trong đa giác
    result = cv2.pointPolygonTest(roi_poly, (float(point[0]), float(point[1])), False)
    return result >= 0

# Hàm tăng cường độ tương phản cục bộ cho video ban đêm (CLAHE)
def apply_clahe(img):
    # Chuyển ảnh từ hệ màu BGR (chuẩn OpenCV) sang YUV (tách độ sáng Y ra khỏi màu sắc U, V)
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    # Tạo bộ lọc CLAHE, giới hạn độ khuếch đại là 2.0, chia ảnh thành lưới 8x8
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    # Chỉ áp dụng bộ lọc lên kênh Y (kênh Độ chói/Độ sáng)
    img_yuv[:,:,0] = clahe.apply(img_yuv[:,:,0])
    # Đổi ngược lại thành BGR để hiển thị bình thường
    img_output = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    return img_output

# QUẢN LÝ TRẠNG THÁI (SESSION STATE) CHO GIAO DIỆN
# Kiểm tra xem các biến này đã có trong bộ nhớ của Streamlit chưa, chưa có thì tạo mới
if 'video_path' not in st.session_state:
    st.session_state.video_path = None # Đường dẫn video đang chạy
if 'video_id' not in st.session_state:
    st.session_state.video_id = None   # Mã ID của video để tránh tải lại
if 'canvas_key' not in st.session_state:
    st.session_state.canvas_key = "canvas_init" # Chìa khóa quản lý ID của khung vẽ (chống bóng ma)


# 2. THANH ĐIỀU KHIỂN BÊN TRÁI (SIDEBAR)
st.sidebar.header("1. Cung cấp Video dữ liệu")
# Tạo dropdown menu cho người dùng chọn cách đưa video vào
source_option = st.sidebar.selectbox("Lựa chọn phương thức:", ("Tải lên từ máy", "Dán Link YouTube"))

if source_option == "Dán Link YouTube":
    youtube_url = st.sidebar.text_input("Nhập URL YouTube:")
    # Bắt sự kiện khi người dùng nhấn nút Tải Video
    if st.sidebar.button("Tải Video"):
        with st.spinner("Đang tải video..."): # Hiện vòng quay chờ đợi
            # Gọi hàm tải video và lưu đường dẫn vào session state
            st.session_state.video_path = download_youtube_video(youtube_url)
            st.session_state.video_id = youtube_url
            # Quan trọng: Sinh một mã UUID mới để ép khung vẽ (Canvas) bị xóa sạch nét vẽ cũ
            st.session_state.canvas_key = f"canvas_{uuid.uuid4().hex}"
            st.sidebar.success("Tải hoàn tất!")
else:
    # Giao diện tải file mp4 từ máy tính
    uploaded_file = st.sidebar.file_uploader("Chọn video định dạng .mp4", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        # Chỉ xử lý nếu đây là một video hoàn toàn mới (khác file cũ)
        if st.session_state.video_id != file_id:
            # Tạo một file tạm thời trên hệ thống để chứa video vừa up
            with NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
                tfile.write(uploaded_file.read())
                st.session_state.video_path = tfile.name
            st.session_state.video_id = file_id
            # Reset khung vẽ khi tải video mới lên
            st.session_state.canvas_key = f"canvas_{uuid.uuid4().hex}" 


# 3. MÀN HÌNH TƯƠNG TÁC CHÍNH (BƯỚC 1 & BƯỚC 2)

# Nếu hệ thống đã nhận được video (có đường dẫn)
if st.session_state.video_path:
    cap = cv2.VideoCapture(st.session_state.video_path) # Đọc video bằng OpenCV
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Lấy tổng số frame của video
    ret, first_frame = cap.read() # Đọc thử frame đầu tiên
    
    if ret:
        h, w, _ = first_frame.shape # Lấy chiều cao (h) và chiều rộng (w) của video gốc
        
        # --- THANH TRƯỢT TUA VIDEO BÊN SIDEBAR ---
        st.sidebar.markdown("---")
        st.sidebar.header("2. Tua Video để tìm khung hình gốc")
        max_frame = max(0, total_frames - 1)
        default_frame = min(int(max_frame * 0.3), max_frame) # Mặc định tua đến 30% video
        # Thanh trượt (slider) trả về vị trí frame do người dùng kéo
        preview_frame_idx = st.sidebar.slider("Tua Video:", 0, max_frame, default_frame)
        
        # --- CẤU HÌNH NHẬN DIỆN BÊN SIDEBAR ---
        st.sidebar.markdown("---")
        st.sidebar.header("3. Cấu hình Nhận diện")
        # Nút checkbox chọn bật/tắt làm sáng ban đêm
        use_clahe = st.sidebar.checkbox("Tăng cường tương phản CLAHE (Video đêm)", value=False)
        # Thanh trượt quyết định AI phải chắc chắn bao nhiêu % mới tính là nhận diện được người
        conf_threshold = st.sidebar.slider("Ngưỡng tự tin (Confidence)", 0.0, 1.0, 0.25)
        
        # Nhảy đến chính xác cái frame mà người dùng vừa tua trên thanh slider
        cap.set(cv2.CAP_PROP_POS_FRAMES, preview_frame_idx)
        ret, preview_frame = cap.read() # Lấy bức ảnh tại frame đó ra
        
        if ret and preview_frame is not None:
            preview_for_bg = preview_frame.copy()
            # Nếu bật CLAHE thì làm sáng cái ảnh preview này lên
            if use_clahe:
                preview_for_bg = apply_clahe(preview_for_bg)
            
            # Chuyển ảnh từ OpenCV sang format PIL để hiển thị lên Web Streamlit
            bg_image = Image.fromarray(cv2.cvtColor(preview_for_bg, cv2.COLOR_BGR2RGB))
            
            st.subheader("BƯỚC 1: Vẽ trực tiếp Khu vực Giám sát (ROI)")
            st.markdown(" **Mẹo:** Vẽ Vùng Nguy Hiểm ở nửa trên hàng rào. Bấm đúp chuột trái để kết thúc nét vẽ.")
            
            # Chia màn hình thành 2 cột: Cột trái chứa Radio (loại vùng), cột phải chứa Nút xóa
            col1, col2 = st.columns([3, 1])
            with col1:
                drawing_mode = st.radio(
                    "Chọn loại vùng (Hãy tắt Google Dịch trên trình duyệt):",
                    ("🔴 Vùng Nguy Hiểm (Danger Zone)", "🟢 Vùng An Toàn (Safe Zone)"),
                    horizontal=True
                )
            with col2:
                st.write("") # Mẹo thụt dòng cho nút xóa cân đối với dòng chữ của Radio
                # Nút dọn dẹp toàn bộ đồ họa trên màn hình
                if st.button("🗑️ Xóa toàn bộ hình vẽ", use_container_width=True):
                    # Sinh ID mới và ép trình duyệt tải lại ngay lập tức
                    st.session_state.canvas_key = f"canvas_{uuid.uuid4().hex}"
                    st.rerun()

            # Chọn màu đỏ hoặc xanh dựa trên cái Radio đang tick
            stroke_color = "red" if "Nguy Hiểm" in drawing_mode else "green"
            
            # Tính toán tỷ lệ thu phóng. Video gốc 1920px -> Canvas web chỉ để 800px cho vừa màn hình
            canvas_width = 800
            scale_ratio = canvas_width / w
            canvas_height = int(h * scale_ratio) # Tính chiều cao tương ứng để giữ đúng tỷ lệ khung hình
            
            # Khởi tạo công cụ vẽ hình lên màn hình
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.2)", # Tô nền bên trong đa giác mờ 20%
                stroke_width=3, # Độ dày nét vẽ
                stroke_color=stroke_color,
                background_image=bg_image, # Bức ảnh preview nền bên dưới
                update_streamlit=True,
                height=canvas_height,
                width=canvas_width,
                drawing_mode="polygon", # Chế độ vẽ đa giác tự do
                key=st.session_state.canvas_key, # Gắn ID động vào để quản lý
            )
            
            # Hai mảng chứa tọa độ thực tế của các vùng đã vẽ
            danger_zones = []
            safe_zones = []
            
            # Bóc tách dữ liệu JSON do công cụ vẽ sinh ra
            if canvas_result.json_data is not None:
                for obj in canvas_result.json_data["objects"]:
                    # Chỉ lấy các nét vẽ đa giác (path)
                    if obj["type"] == "path":
                        pts = []
                        # Duyệt qua các điểm neo của đa giác
                        for p in obj["path"]:
                            if isinstance(p, list) and len(p) >= 3 and p[0] in ['M', 'L']:
                                # QUAN TRỌNG: Chia ngược lại tọa độ trên Web cho scale_ratio 
                                # để lấy được tọa độ (x, y) thực tế khớp với video gốc
                                pts.append([int(p[1] / scale_ratio), int(p[2] / scale_ratio)])

                        # Một đa giác phải có từ 3 điểm trở lên (hình tam giác)
                        if len(pts) >= 3:
                            pts_array = np.array(pts, np.int32) # Convert sang format ma trận của OpenCV
                            color_used = str(obj.get("stroke", "")).upper() # Xem nét vẽ là màu gì

                            # Phân loại vùng đỏ và xanh vào 2 mảng riêng biệt
                            if "RED" in color_used:
                                danger_zones.append(pts_array)
                            elif "GREEN" in color_used:
                                safe_zones.append(pts_array)

            st.info(f"Đã ghi nhận: {len(danger_zones)} Vùng Nguy Hiểm | {len(safe_zones)} Vùng An Toàn.")
            

            # 4. CHẠY PHÂN TÍCH AI & XỬ LÝ LOGIC LEO TRÈO

            st.markdown("---")
            st.subheader("BƯỚC 2: Khởi chạy Bộ máy AI")
            
            # Nút bắt đầu luồng chạy Video trực tiếp
            if st.button(" XÁC NHẬN ROI VÀ CHẠY VIDEO", use_container_width=True):
                # Bắt lỗi: Không cho chạy nếu chưa khoanh Vùng đỏ
                if len(danger_zones) == 0:
                    st.warning("⚠️ Lỗi: Bạn chưa vẽ Vùng Nguy Hiểm!")
                else:
                    with st.spinner("Đang khởi động hệ thống nhận diện Nano..."):
                        model = load_yolo_model() # Lấy AI từ bộ nhớ đệm ra
                        
                    # Tua video về đúng giây số 0 để bắt đầu phân tích
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    
                    video_placeholder = st.empty() # Khung ảo để nhồi ảnh liên tục (giống tivi)
                    frame_count = 0 
                    alarm_cooldown = 0 # Biến tạo độ trễ (duy trì còi báo động dù mất dấu trộm)
                    global_intrusion_detected = False # Cờ đánh dấu toàn cục xem có xâm nhập không
                    
                    # Vòng lặp đọc video liên tục đến khi hết
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret: break # Nếu hết video thì thoát vòng lặp
                        
                        frame_count += 1
                        processed_frame = frame.copy()
                        
                        # Áp dụng bộ lọc đêm cho TỪNG frame ảnh lúc chạy Live
                        if use_clahe:
                            processed_frame = apply_clahe(processed_frame)
                        
                        # Đưa ảnh vào mạng YOLOv11n-pose. persist=True để bật tracking theo dõi mục tiêu
                        results = model.track(processed_frame, persist=True, classes=0, conf=conf_threshold, verbose=False)
                        
                        # Đè nét vẽ khung xương của AI lên bức ảnh đã xử lý CLAHE
                        if len(results) > 0:
                            results[0].orig_img = processed_frame.copy() 
                            annotated_frame = results[0].plot() # plot() là lệnh tự động vẽ xương của YOLO
                        else:
                            annotated_frame = processed_frame.copy()
                            
                        # Cờ đánh dấu cho riêng frame hiện tại
                        current_frame_intrusion = False
                        
                        # Đảm bảo AI có bóc tách được xương (keypoints) và gán ID cho người
                        if results[0].keypoints is not None and results[0].boxes is not None and results[0].boxes.id is not None:
                            keypoints = results[0].keypoints.xy.cpu().numpy() # Ép ma trận tọa độ về CPU
                            track_ids = results[0].boxes.id.int().cpu().tolist() # Lấy danh sách mã số (ID) người
                            
                            # Duyệt qua từng người đang có trong màn hình
                            for i, track_id in enumerate(track_ids):
                                kpts = keypoints[i]
                                
                                # Chỉ xử lý nếu lấy đủ mảng 17 điểm neo xương khớp (chuẩn COCO)
                                if len(kpts) >= 17:
                                    # Lấy tọa độ (x, y) của cổ tay (wrist), hông (hip), gối (knee), cổ chân (ankle)
                                    l_wrist, r_wrist = kpts[9], kpts[10]
                                    l_hip, r_hip = kpts[11], kpts[12]
                                    l_knee, r_knee = kpts[13], kpts[14]
                                    l_ankle, r_ankle = kpts[15], kpts[16]

                                    # ĐIỀU KIỆN 1 (KHÔNG GIAN): Có bộ phận nào chạm vào Vùng đỏ không?
                                    in_danger = False
                                    for dz in danger_zones:
                                        # Kiểm tra tay trái, tay phải, chân trái, chân phải
                                        if any(is_point_in_roi(pt, dz) for pt in [l_wrist, r_wrist, l_ankle, r_ankle]):
                                            in_danger = True
                                            break
                                    
                                    # ĐIỀU KIỆN 2 (ĐỘNG HỌC): Góc gối có đang co gập (Leo trèo) không?
                                    is_climbing = False
                                    # Xét chân trái (nếu pt[0] != 0 nghĩa là AI bắt được, ko bị che khuất)
                                    if all(pt[0] != 0 for pt in [l_hip, l_knee, l_ankle]):
                                        l_angle = calculate_angle(l_hip, l_knee, l_ankle)
                                        # Chỉ bắt lỗi nếu góc lớn hơn 30 độ và bé hơn 150 độ
                                        if 30 < l_angle < 150: is_climbing = True
                                            
                                    # Xét chân phải tương tự
                                    if all(pt[0] != 0 for pt in [r_hip, r_knee, r_ankle]):
                                        r_angle = calculate_angle(r_hip, r_knee, r_ankle)
                                        if 30 < r_angle < 150: is_climbing = True

                                    # DUNG HỢP LOGIC AND: Chạm vùng ĐỎ VÀ Góc gối BỊ GẬP
                                    if is_climbing and in_danger:
                                        current_frame_intrusion = True
                                        
                                        # Vẽ chấm đỏ chót tròn vo đè lên chính xác cái tay/chân vi phạm đó
                                        for pt in [l_wrist, r_wrist, l_ankle, r_ankle]:
                                            if pt[0] != 0 and any(is_point_in_roi(pt, dz) for dz in danger_zones):
                                                cv2.circle(annotated_frame, (int(pt[0]), int(pt[1])), 10, (0, 0, 255), -1)

                        # CƠ CHẾ COOLDOWN: Chống tắt chuông báo động đột ngột
                        # Nếu phát hiện vi phạm, sạc đầy thanh cooldown lên 15 frame (~ nửa giây)
                        if current_frame_intrusion: 
                            alarm_cooldown = 15 
                            
                        # Chừng nào cooldown chưa rớt xuống 0, vẫn duy trì trạng thái Báo động Đỏ
                        if alarm_cooldown > 0:
                            global_intrusion_detected = True
                            alarm_cooldown -= 1 # Trừ dần cooldown qua mỗi frame ảnh
                        else:
                            global_intrusion_detected = False

                        # BƯỚC RENDER ĐỒ HỌA 
                        # Vẽ viền Vùng Xanh
                        for sz in safe_zones:
                            cv2.polylines(annotated_frame, [sz], True, (0, 255, 0), 2)
                            cv2.putText(annotated_frame, "SAFE ZONE", (sz[0][0], sz[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        
                        # Xử lý hình ảnh Vùng Đỏ
                        for dz in danger_zones:
                            # Nếu đang báo động VÀ số đếm frame nằm ở nhịp chẵn (Tạo hiệu ứng đèn nháy)
                            if global_intrusion_detected and (frame_count % 10 < 5):
                                overlay = annotated_frame.copy()
                                cv2.fillPoly(overlay, [dz], (0, 0, 255)) # Tô đỏ cả mảng
                                # Pha trộn overlay với ảnh gốc tạo độ trong suốt 40%
                                cv2.addWeighted(overlay, 0.4, annotated_frame, 0.6, 0, annotated_frame)
                                cv2.polylines(annotated_frame, [dz], True, (0, 0, 255), 4) # Vẽ viền siêu dày
                                # In chữ to cảnh báo
                                cv2.putText(annotated_frame, "!!! LEO TREO !!!", (dz[0][0], max(20, dz[0][1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)
                            else:
                                # Trạng thái bình thường: Chỉ vẽ cái viền chỉ mảnh 2px
                                cv2.polylines(annotated_frame, [dz], True, (0, 0, 255), 2)
                                cv2.putText(annotated_frame, "DANGER", (dz[0][0], dz[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                        # Bắn bức ảnh đã vẽ đủ thứ lên màn hình Web
                        video_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                    # Khi kết thúc vòng lặp while (Hết video)
                    st.success("✅ Đã hoàn thành phân tích.")
                    st.balloons() # Bắn bóng bay chúc mừng của Streamlit
                    
    cap.release() # Giải phóng bộ nhớ đọc video của OpenCV