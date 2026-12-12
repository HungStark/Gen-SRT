# SubLens — OCR phụ đề video thành SRT

Ứng dụng Windows dùng **PaddleOCR PP-OCRv6** (bản ONNX qua RapidOCR 3.10.0), chạy bằng CPU hoặc GPU DirectML. Mặc định xuất tiếng Trung; có thể chọn tiếng Anh. Nhận diện chữ đã in trên hình video, không chuyển giọng nói thành chữ hoặc dịch phụ đề.

## Mở ứng dụng

Có thể đóng gói ứng dụng Windows bằng `build_windows.bat`, rồi chạy `install_windows.bat` để cài vào `%LOCALAPPDATA%\Programs\SubLens` và tạo biểu tượng **SubLens** trên Desktop và Start Menu. Bản `.exe` kèm thư viện, mô hình OCR và gói nguồn cần cho Colab; không cần Python hoặc uv để sử dụng. Khi chuyển sang máy khác, chép cả thư mục `dist\SubLens` cùng `install_windows.ps1` / `install_windows.bat` theo đúng cấu trúc dự án. Trong bản cài đặt, từ được chấp nhận và nhật ký nằm tại `%LOCALAPPDATA%\SubLens`, được giữ khi cập nhật. Tạo lại bản `.exe` và cài lại sau khi sửa mã nguồn.

Môi trường đã được cài trong thư mục dự án. Bấm đúp **`start.bat`**. Sau khi cập nhật, đóng cửa sổ cũ rồi mở lại.

Khi cần cài lại, cài [uv](https://docs.astral.sh/uv/getting-started/installation/), rồi chạy `setup.bat`. Python 3.12, thư viện và mô hình được tải vào thư mục dự án. Cần mạng lúc cài; sau đó OCR chạy cục bộ. Nếu di chuyển thư mục sang đường dẫn khác, hãy tạo lại môi trường bằng setup.

## Kiểm tra kích thước video trong thư mục

Chọn **Công cụ → Kiểm tra kích thước video trong thư mục…** rồi chọn thư mục. App liệt kê tên tệp và kích thước khung hình **rộng × cao** theo pixel. Các tệp đọc lỗi được đánh dấu trong bảng. Công cụ xem các video nằm trực tiếp trong thư mục đã chọn.

## Ghép nhanh các phần thành một video dài

Mở **Công cụ → Ghép nhanh thành một video dài…**, chọn các phần cùng kích thước và thông số hình/tiếng, chọn thư mục lưu rồi bấm **Ghép thành một video**. App tự xếp tên theo số: `phan1.mp4`, `phan2.mp4`, …, `phan10.mp4`, kể cả khi chọn tệp theo thứ tự khác. Có tiến trình và nút Dừng.

Tất cả phần được ghép trực tiếp thành **một video dài**, **không giới hạn 20 phút**, không mã hóa lại, không đổi kích thước hoặc tốc độ khung hình. Cùng kích thước là điều kiện cần; codec, cấu hình mã hóa, thông số thời gian và âm thanh cũng phải tương thích. Nếu chưa phù hợp, app báo rõ và không tự chuyển sang mã hóa chậm.

Kết quả nằm trong thư mục mới `Ghep_nhanh_<thời gian>_<mã>/`, gồm `video_ghep.mp4`, `ket_qua_ghep_nhanh.json` ghi thứ tự/tệp nguồn và `join.log`. Các tệp nguồn được giữ nguyên; hủy hoặc lỗi không xuất tệp đang làm dở. Công cụ này thay mục **Đưa video về cùng kích thước**. FFmpeg đi kèm bản Windows, không cần cài riêng. Công cụ ghép từng phần tối đa 20 phút bên dưới vẫn hoạt động.

## Cắt video thành các phần 30 phút

Mở video trong SubLens, khoanh vùng phụ đề và bấm **Đọc thử khung hình** ở chỗ có chữ. Sau khi OCR giữ được dòng phụ đề, chọn **Công cụ → Cắt video thành các phần 30 phút…** rồi chọn thư mục lưu. Công cụ xét toàn bộ vùng khoanh tại mốc 30 phút của mỗi phần. Nếu có phụ đề, app lùi mốc về đầu câu để cả câu nằm trong phần kế tiếp. Phần cuối chứa thời lượng còn lại.

Kết quả là các tệp `Phan_001.mp4`, `Phan_002.mp4`… trong một thư mục mới. Công cụ mã hóa hình H.264 và âm thanh AAC để cắt theo khung hình. Phụ đề in trên video đi cùng hình. Khi bấm **Dừng**, các phần đã xuất được giữ trong thư mục kết quả.

Bấm **Tìm mốc cắt** để kiểm tra phụ đề và tạo danh sách mốc. Chọn một mốc để xem khung hình tại đó. Nhấn **←** để lùi hoặc **→** để tiến từng **0,1 giây**. Mốc chỉnh tay có thể làm phần liền kề dài hơn 30 phút. Bấm **Xuất các phần** để cắt theo các mốc đã duyệt.

## Chuyển video từ H.265 sang H.264

Vào **Công cụ → Chuyển video từ H.265 sang H.264…**, chọn một hoặc nhiều video, chọn **MP4** hoặc **MKV**, chọn thư mục lưu rồi bấm **Chuyển sang H.264**. Công cụ giữ độ phân giải, hướng xoay và thời gian khung hình, kể cả video có tốc độ khung hình thay đổi. Tệp đã là H.264 hoặc codec khác được bỏ qua và ghi vào báo cáo; video nguồn không thay đổi.

Hình được mã hóa bằng CPU qua libx264, chất lượng CRF 18, preset veryfast. Đây là chuyển codec nên phải mã hóa lại, thời gian phụ thuộc video và CPU, dung lượng có thể lớn hơn H.265. Đầu ra thông thường dùng màu 8-bit yuv420p; video có kích thước lẻ giữ nguyên số pixel và dùng yuv444p. H.265 10-bit SDR được chuyển về 8-bit; HDR PQ/HLG tự chuyển màu sang SDR BT.709 bằng [zscale và tonemap của FFmpeg](https://ffmpeg.org/ffmpeg-filters.html#tonemap).

MP4 sao chép nguyên luồng âm thanh tương thích, các luồng khác chuyển sang AAC; phụ đề văn bản được chuyển sang mov_text khi cần. Chọn MKV để giữ nguyên các luồng âm thanh, phụ đề và tệp đính kèm. Nếu nguồn có phụ đề dạng ảnh, công cụ yêu cầu chọn MKV thay vì bỏ phụ đề khỏi MP4. Mỗi video xuất riêng trong thư mục mới `H265_sang_H264_<thời gian>_<mã>/`, tên `<tên gốc>_H264.mp4` hoặc `.mkv`; tên trùng thêm số. Báo cáo `ket_qua_chuyen_H264.json` ghi thông tin trước/sau, tệp bỏ qua và trạng thái hoàn thành; `convert.log` ghi xử lý/lỗi. Có nút Dừng: các video hoàn thành vẫn giữ, tệp đang làm dở không được xuất.

## Ghép video theo thứ tự, tối đa 20 phút/phần

Vào **Công cụ → Ghép video theo thứ tự · tối đa 20 phút…**, chọn các video và thư mục lưu. App tự xếp theo số trong tên: `1.mp4`, `2.mp4`, …, `10.mp4`. Các video liên tiếp được ghép thành phần dài tối đa 20 phút; không cắt nhỏ từng video để lấp đầy phần. Ví dụ 8 + 9 + 7 phút tạo phần 17 phút rồi phần 7 phút. Video dài hơn 20 phút được xuất riêng và giữ nguyên bản; app tiếp tục ghép từ video kế tiếp.

Bạn tự nhập **rộng/cao** (số chẵn từ 2 đến 8192 pixel), hoặc chọn mẫu Full HD, HD, video dọc. 1920×1080 là mặc định, không bắt buộc. App kiểm tra kích thước, codec, cấu hình codec, tốc độ khung hình, đơn vị thời gian, tỉ lệ điểm ảnh, hướng xoay và âm thanh. Các video đã tương thích và đúng kích thước chọn sẽ **Ghép nhanh** trực tiếp từ tệp nguồn, giữ codec, tốc độ khung hình và chất lượng, không tạo bản mã hóa trung gian. Đây là [streamcopy của FFmpeg](https://ffmpeg.org/ffmpeg.html#Streamcopy); điều kiện tương thích theo [concat demuxer](https://ffmpeg.org/ffmpeg-formats.html#concat-1).

Nếu cần đổi hình, app giữ tỉ lệ, phóng/thu để phủ đủ hai chiều rồi cắt giữa, không thêm viền hay kéo méo; chữ/hình ở rìa có thể bị cắt. Chỉ khi phải mã hóa hình mới chuyển sang H.264 ở 30 hình/giây. Âm thanh tương thích được sao chép; nếu chỉ âm thanh khác nhau thì giữ hình nguyên bản và chuẩn hóa tiếng sang AAC stereo 48 kHz, thêm khoảng lặng cho đoạn thiếu tiếng. Các video đều không có tiếng không cần tạo thêm tiếng. Nếu ghép trực tiếp thất bại, app thử chuẩn hóa để ghép an toàn. Trạng thái hiển thị phương thức đang dùng, JSON ghi `method` của từng phần. Phần chỉ có một video được sao chép nguyên tệp, giữ kích thước, âm thanh và định dạng gốc, kể cả khi video đó ngắn hơn 20 phút.

Kết quả ở thư mục mới `Ghep_video_<thời gian>_<mã>/`, đánh số `Phan_001`, `Phan_002`… Tệp `ket_qua_ghep_video.json` ghi video nguồn của mỗi phần, kích thước/thời lượng thực tế và trạng thái hoàn thành; `join.log` ghi xử lý/lỗi. App kiểm tra thời lượng sau khi ghép: nếu mã hóa làm dư giới hạn, nguyên video cuối chuyển sang phần sau. Video nguồn không thay đổi. Có thể dừng; các phần đã hoàn thành vẫn được giữ, tệp đang làm dở không được đưa vào kết quả.

## Quét trên Colab và Kaggle

Luồng cục bộ qua `app.py` / `start.bat` và nút **Đọc cả video** chạy trên máy với CPU/GPU theo Tùy chọn. Ở hàng chọn video, **Colab GPU** và **Kaggle GPU** có mục xuất gói và nhập kết quả riêng.

### Chạy trên Colab

1. Mở video, khoanh vùng, chọn ngôn ngữ và tùy chọn như bình thường. Nếu bật khóa dòng, đọc thử trước; hoặc tắt khóa dòng trong Tùy chọn.
2. Chọn **Colab GPU → 1. Xuất gói chạy Colab…**, chọn thư mục lưu. App tạo thư mục `SubLens_Colab_<mã>` có `sublens_colab_<tênvideo>.zip`, `SubLens_Colab.ipynb` và `HUONG_DAN.txt`. Tên gói dùng tên video bỏ phần mở rộng: `Phim tập 01.mp4` → `sublens_colab_Phim tập 01.zip`. Gói chứa mã quét, cấu hình và mô hình tiếng Anh nếu cần; video tải riêng.
3. Mở [Google Colab](https://colab.research.google.com/), chọn **Upload notebook**, mở `SubLens_Colab.ipynb`. Trong **Runtime → Change runtime type**, chọn **T4 GPU** hoặc **CPU** rồi chọn thiết bị tương ứng ở **ô 0**. Chạy lần lượt từ ô 0. PP-OCRv6 trong SubLens chưa hỗ trợ TPU.
4. Lưu gói `sublens_colab_<tênvideo>.zip` vào Google Drive. Ở ô 2, điền `drive_bundle_path` bằng đường dẫn đầy đủ (ví dụ `/content/drive/MyDrive/SubLens/sublens_colab_Tap01.zip`) hoặc đường dẫn tính từ My Drive (`SubLens/sublens_colab_Tap01.zip`). Chấp nhận kết nối Drive nếu Colab hỏi. Ở ô 3, chọn **Google Drive** rồi nhập thư mục vào `drive_folder_path` và tên tệp video vào `episode_list`, có thể bỏ phần mở rộng. Chọn **Tải lên** nếu muốn lấy video từ máy. Nên dùng Drive cho video lớn. Không cắt/chuyển mã video sau khi xuất gói. Notebook kiểm tra dung lượng và dấu vân tay lấy mẫu đầu/giữa/cuối tệp, cho phép đổi tên tệp.
5. Ô 4 chạy OCR bằng thiết bị đã chọn và hiển thị tiến trình. Mặc định sao chép video Drive sang ổ tạm trước khi quét và lưu thư mục kết quả dưới `MyDrive/SubLens/`. Nếu tên thư mục trùng, notebook thêm `(2)`, `(3)`… để giữ kết quả cũ. Có thể tắt hai tùy chọn này trong notebook. Ô 5 tải ZIP chứa JSON và SRT. Tên tệp video được dùng cho thư mục kết quả, ZIP, `.sublens.json` và `.srt`.
6. Trong app, mở đúng video đã quét rồi chọn **Colab GPU → 2. Nhập kết quả Colab…**. Có thể chọn trực tiếp ZIP kết quả tải từ ô 5 hoặc tệp `.sublens.json` đã giải nén. App tự đọc JSON bên trong ZIP, kể cả khi thư mục kết quả có tên tự đặt. Nội dung, thời gian và độ tin cậy được đưa vào bảng để sửa/xóa/gộp/hoàn tác và xuất SRT. App từ chối kết quả sai video hoặc sai định dạng, hỏi trước khi thay danh sách đang có. Gói xuất để chạy OCR và ZIP kết quả là hai tệp khác nhau; hãy chọn ZIP kết quả ở bước này.

Muốn **một gói dùng cho nhiều video**, chọn **Colab GPU → Xuất gói dùng cho nhiều video…** sau khi chọn vùng sub trên một video mẫu. Tên gói vẫn là `sublens_colab_<tênvideo mẫu>.zip`, nhưng cho phép chọn video khác cùng chiều rộng/cao khung hình. Vùng sub, ngôn ngữ, khóa dòng và bộ lọc được dùng chung, nên các video cần có bố cục phụ đề tương ứng. Nếu bố cục hoặc kích thước khác, hãy xuất gói phù hợp khác.

Trên Colab, mở gói dùng chung từ Drive một lần ở ô 2. Tại ô 3, chọn **Tải lên** để chọn nhiều tệp cùng lúc. Với **Google Drive**, nhập thư mục chung, ví dụ `/content/drive/MyDrive/video/`, vào `drive_folder_path`. Nhập các tên tập vào `episode_list`, ví dụ `1 | 2 | 3` cho các tệp `1.mp4`, `2.mkv`, `3.mp4`. Nếu nhiều tệp có cùng tên tập, nhập cả phần mở rộng để chọn đúng tệp. Chạy ô 4 để quét và tải từng ZIP theo thứ tự danh sách. Nếu có lỗi, notebook chuyển sang video kế tiếp và gửi tệp `sublens_video_loi.txt` khi chạy xong. Có thể bật `redownload_batch` ở ô 5 để tải lại tất cả trong một ZIP. Khi nhập vào app, mở đúng video rồi chọn ZIP tương ứng.

### Chạy trên Kaggle

1. Trong app, chọn **Kaggle GPU → 1. Xuất gói chạy Kaggle…** hoặc **Xuất gói dùng cho nhiều video…**. Thư mục xuất `SubLens_Kaggle_<mã>` có `SubLens_Kaggle.ipynb`, gói `sublens_kaggle_<tênvideo>.zip` và `HUONG_DAN.txt`.
2. Import `SubLens_Kaggle.ipynb` vào Kaggle. Bật **Internet** trong **Session options** và chọn GPU NVIDIA trong **Accelerator** nếu dùng `GPU` ở ô 0. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
3. Dùng **Add Input** để thêm ZIP và video. Giữ `bundle_source` ở ô 2 và `video_source` ở ô 3 là `"Kaggle Input"`. Ô 2 tự tìm nếu Input chỉ có một gói SubLens, kể cả gói đã được Kaggle giải nén. Nếu có nhiều gói, điền đường dẫn ở `kaggle_bundle_path`. Nguồn này chạy không cần Kaggle Secrets. [Tài liệu Kaggle Datasets](https://www.kaggle.com/docs/datasets)
4. Ở ô 3, điền đường dẫn video hoặc thư mục trong Input vào `kaggle_video_path`. Nếu chọn thư mục, có thể dùng `episode_list` để chọn và sắp xếp các tập, ví dụ `1.mp4 | 2.mkv`. Với gói dùng lại, để trống danh sách để quét tất cả video trong thư mục theo thứ tự tên.
5. Chạy ô 4 để quét. Với một video, chạy thêm ô 5 để đóng ZIP. Tải ZIP ở **Output → SubLens**, mở đúng video gốc và chọn **Kaggle GPU → 2. Nhập kết quả Kaggle…**.

Để đọc trực tiếp từ Drive, chọn `"Google Drive"` ở ô tương ứng. Bật **Google Drive API**, chia sẻ thư mục với email `client_email` của tài khoản dịch vụ với quyền **Người xem** và thêm khóa JSON vào Kaggle Secrets dưới tên `SUBLENS_DRIVE_SERVICE_ACCOUNT`. Nếu dùng tên Secret khác, sửa `kaggle_drive_secret` ở ô 2. Điền `drive_bundle_folder` và `drive_bundle_name` để mở gói hoặc `drive_video_folder` để chọn video. Nếu thư mục chỉ có một gói SubLens, có thể để trống tên ZIP. [Google Drive API](https://developers.google.com/workspace/drive/api/guides/search-files) · [Khóa tài khoản dịch vụ](https://docs.cloud.google.com/iam/docs/keys-create-delete) · [Kaggle Secrets](https://www.kaggle.com/product-feedback/114053)

Ô 1 tạo môi trường Python 3.12 riêng bằng uv, cài `rapidocr==3.10.0` và ONNX Runtime 1.23.2 cho CPU hoặc GPU. Chế độ GPU cài thêm CUDA/cuDNN và kiểm tra CUDA trên phiên OCR thực tế trước khi quét. Ô 4 dùng cặp model phát hiện và nhận dạng PP-OCRv6 đã chọn khi xuất gói. Nếu đổi thiết bị ở ô 0, chạy lại ô 1.

Các ô chọn tệp/Drive chỉ dùng thư viện chuẩn và công cụ có sẵn của Colab; các bước đọc cấu hình, kiểm tra video và quét chạy trong môi trường OCR riêng. Không thay gói của kernel Colab hoặc môi trường Windows. Notebook kiểm tra CUDA trên phiên OCR thực tế và không tự chuyển sang CPU khi GPU lỗi. Xem [tài liệu CUDA của ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

Nếu bước cài/quét lỗi, notebook hiện trực tiếp cả stdout và stderr. Nhật ký cài đặt là `/content/sublens_setup.log` trên Colab và `/tmp/sublens_kaggle/sublens_setup.log` trên Kaggle. Nhật ký quét là `ocr.log` trong thư mục kết quả của từng lượt. Khi cập nhật, mở lại app và xuất gói mới để lấy cả notebook lẫn mã quét trong `sublens_colab_<tênvideo>.zip`. Gói cũ trước bản sửa `TextDetector.infer` còn chứa lỗi kiểm tra GPU ở bộ quét, nên phải xuất lại gói ZIP.

GPU và thời lượng phiên Colab không được bảo đảm; giữ notebook mở và tải/lưu kết quả trước khi ngắt phiên. Notebook chưa tiếp tục được một lượt quét bị ngắt. Tổng thời gian còn phụ thuộc tải video, giải mã và khởi tạo GPU; chưa có số đo tăng tốc trên Colab. Xem [giới hạn Colab](https://research.google.com/colaboratory/faq.html).

Hai notebook nằm ở `colab/SubLens_Colab.ipynb` và `colab/SubLens_Kaggle.ipynb`. Tạo lại cả hai bằng `.venv\Scripts\python.exe colab\build_notebook.py`. Có thể kiểm tra luồng Colab bằng CPU cục bộ.

```powershell
.venv\Scripts\python.exe tests\gui_colab.py
```

## Bố cục và cách quét

- **Bên trái:** khung video tỷ lệ 16:9, thanh tua, hàng nút gọn và nội dung đọc thử. Khung video ưu tiên dùng hết chiều ngang; khi cửa sổ thấp, tự thu nhỏ để vẫn thấy các nút. Video giữ tỷ lệ gốc bên trong khung, không kéo méo. Ô đọc thử/danh sách dòng có thanh cuộn khi nội dung dài.
- **Bên phải:** bảng bắt đầu, kết thúc, nội dung, tin cậy; các nút sửa, xóa, gộp, hoàn tác và xuất SRT.
- **Phía dưới:** tiến trình quét, nút Dừng và trạng thái. Có thể kéo vạch giữa hai cột để đổi tỷ lệ.

1. Kéo thả video vào cửa sổ, bấm vùng video trống hoặc bấm **Chọn video…**.
2. Tua tới đoạn có phụ đề rõ. Kéo chuột trái trên ảnh để khoanh vùng sát các dòng sub. Có thể khoanh cả Trung/Anh hoặc chỉ một dòng.
3. Chọn **Tiếng Trung** hoặc **Tiếng Anh**. Mặc định là tiếng Trung.
4. Bấm **Đọc thử khung hình**. Nội dung đọc được hiện phía dưới bên trái; khung xanh là dòng giữ, đỏ là dòng loại. Bỏ tích dòng chữ trong cảnh nếu nó bị nhận nhầm.
5. Bấm **Đọc cả video**. Tool quét mỗi **0,5 giây**, dùng lại kết quả OCR và chia đôi các khoảng đổi câu đến khoảng **0,1 giây**.
6. Kiểm tra, chỉnh sửa bảng bên phải rồi bấm **Xuất SRT…**. Tên mặc định `video.zh.srt` hoặc `video.en.srt`, mã hóa UTF-8 có BOM. Chỉ ghi tệp khi bạn xuất.

**Đối chiếu phụ đề với video.** Bấm một dòng để tua đến đầu câu, rồi bấm **Phát đoạn** để xem tới hết câu. Bấm **Phát** để xem liên tục có tiếng. Bảng SRT tự cuộn và chọn dòng theo thời gian phát. Có thể tạm dừng hoặc tua bằng thanh thời gian.

**Bổ sung đoạn bị sót.** Tua đến chỗ cần đọc và bấm **Đọc đoạn…**. Nhập hai mốc bằng giây hoặc theo định dạng `00:00:01,200`. App lấy khoảng quanh vị trí đang xem làm mặc định. Nếu chọn từ hai dòng SRT trở lên, mặc định là khoảng bao trùm các dòng đã chọn. App quét với bước **0,5 giây**, đọc thêm ở chỗ phụ đề đổi và xét toàn bộ vùng khoanh mà không khóa vị trí dòng. Các câu tìm được được bổ sung vào chỗ trống của bảng. Đoạn nghi vấn xuất hiện trong **Cần kiểm tra**. Có thể **Hoàn tác** cả lượt bổ sung.

Trong **Tùy chọn…**, chọn **CPU** hoặc **GPU** và model **Tiny**, **Small** hoặc **Medium**. Mặc định CPU + Small. Tiny nhẹ nhất; Medium dùng nhiều bộ nhớ hơn. GPU trên Windows dùng DirectML (Intel/AMD/NVIDIA), Colab dùng CUDA. Các model được đóng gói sẵn, không cần tải lúc chạy. Nếu GPU không hoạt động, app báo lỗi để bạn chọn CPU. Ngoài ra có khóa dòng theo kết quả đọc thử, ngưỡng tin cậy OCR và lọc màu. Bấm **Chọn màu…** cạnh **Lọc theo màu mẫu** để mở bảng màu hoặc nhập mã HEX/RGB; màu đã chọn hiện bằng ô màu và mã HEX. Chọn màu sẽ tự bật bộ lọc. Cũng có thể bấm chuột phải vào phần màu đặc bên trong nét chữ trên video để lấy mẫu; tránh viền đen và nền. Nếu câu có thể xuống hai dòng, đọc thử ở đoạn có đủ hai dòng trước khi khóa. Nếu sub đổi vị trí hoặc màu, điều chỉnh/tắt bộ lọc tương ứng.

**Phụ đề căn giữa.** Bật **Tùy chọn → Ưu tiên phụ đề căn giữa** để lọc theo trục dọc giữa toàn bộ video. Kéo vùng OCR chạm hoặc cắt qua trục giữa và để đủ rộng cho cả câu dài. App gom các mảnh chữ gần nhau và giữ cụm có khung chạm hoặc cắt qua trục giữa nếu cụm cũng đạt các bộ lọc OCR đang bật. **Đọc thử khung hình** đánh dấu cụm giữ và cụm loại. Sau khi bật hoặc tắt tùy chọn, đọc thử lại để cập nhật khóa dòng. Gói Colab mới và JSON kết quả lưu tùy chọn này. Với cấu hình cũ, tùy chọn mặc định tắt.

**Lọc độ sáng:** bật **Tùy chọn → Lọc độ sáng nét chữ trước OCR**. Ngưỡng từ 0–255, giá trị ban đầu 200; mặc định bộ lọc tắt. So sánh **Vùng gốc** và **Sau lọc**, rồi bấm **Đọc thử vùng này** ngay trong hộp thoại. Tăng ngưỡng để giảm nét xám mờ; giảm ngưỡng nếu chữ thật bị đứt hoặc biến mất. Khi bật cùng lọc màu mẫu, điểm ảnh phải thỏa cả màu và độ sáng. Ảnh sau lọc được đưa vào cả bước phát hiện chữ, nhận dạng và đọc lại; các điểm ảnh đã loại không được phục hồi bởi bước tăng tương phản. Video gốc không bị chỉnh sửa. Thay ngưỡng sẽ bỏ khóa dòng cũ, cần đọc thử lại trước khi quét.

Gói Colab mới mang theo ngưỡng đã chọn và xử lý giống app; ô 2 hiển thị ngưỡng và ô 4 ghi vào log khi chạy. Cần xuất lại gói sau khi đổi bộ lọc. Kết quả Colab cũ vẫn nhập được, bộ lọc mới mặc định tắt nếu cấu hình cũ chưa có trường này. Bộ lọc phù hợp nét phụ đề sáng trên nền tối; logo sáng giống phụ đề hoặc nét chồng lên nhau vẫn có thể gây lỗi, nên thử nhiều khung hình trước khi quét cả video.

Khi **nhập kết quả Colab bằng ZIP hoặc JSON**, app áp dụng cấu hình đã lưu trong kết quả: vùng đọc, ngôn ngữ, ngưỡng tin cậy, màu mẫu, ngưỡng sáng, vị trí khóa dòng, cỡ model và CPU/GPU. Các tham số không có ô chỉnh riêng (dung sai màu, bước quét, thuật toán, thời lượng tối thiểu và độ chính xác biên) cũng được giữ cho lượt quét hoặc gói xuất tiếp theo. Có thể bỏ tích từng dòng khóa đã nhập trong danh sách dưới khung đọc. Hủy nhập hoặc chọn tệp không hợp lệ không thay cấu hình hiện tại. CPU/GPU là lựa chọn thiết bị; GPU trên Windows vẫn dùng DirectML, trên Colab dùng CUDA.

Đọc thử sau khi nhập dùng cả vị trí khóa dòng đã lưu; khung hình trống không làm mất các vị trí này. Có thể bỏ tích khóa dòng để chọn lại vị trí bằng một lượt đọc thử mới.

**Kiểm chứng phụ đề nghi vấn** mặc định bật trong Tùy chọn. Câu toàn số luôn vào **Cần kiểm tra**, kể cả điểm cao. Câu chỉ có 2 ký tự chữ với độ tin cậy **>80%**, hoặc 1 ký tự chữ với độ tin cậy **>90%**, được chấp nhận mà không chuyển sang nghi vấn vì thời lượng hay hình thức. Đúng 80%/90% chưa đạt ngoại lệ tương ứng. Các câu ngắn còn lại, đoạn dưới 0,18 giây hoặc đoạn ngắn dao động gần giống hàng xóm được tách để duyệt, chưa đưa vào SRT. App đối chiếu thêm khung quanh kết quả ngắn, đo tương phản/độ đặc nét và so chiều cao với các dòng rõ trong video để ghi lý do kiểm tra. Đây là bộ quy tắc và đối chiếu nhiều khung, chưa phải bộ phân loại đã huấn luyện để phân biệt nền với phụ đề. Nghi vấn được giữ để duyệt, không bị xóa tự động.

Trong **Cần kiểm tra**, chọn dòng để xem ảnh vùng đọc và mở đúng thời gian trên video gốc. Có thể sửa chữ/thời gian, **Giữ đã chọn**, **Bỏ đã chọn**, hoặc **Bỏ tất cả câu số <90%**. Nút cuối chỉ bỏ câu toàn chữ số dưới 90%, giữ câu có chữ và câu số từ 90% trở lên. Sau khi bỏ, bảng giữ vị trí và mức cuộn đang duyệt, chọn dòng kế tiếp hoặc dòng cuối nếu đã hết. Bấm **Hoàn tác** hoặc **Ctrl+Z** ngay trong hộp thoại để phục hồi thay đổi gần nhất, kể cả khi danh sách đã trống. Hộp thoại và cửa sổ chính dùng chung lịch sử hoàn tác. **Lưu JSON kết quả…** lưu các đoạn đã giữ, nghi vấn, ảnh và cấu hình để mở lại. Lượt quét cục bộ có nghi vấn còn được tự lưu vào `scan_results` trong thư mục dữ liệu SubLens; đường dẫn hiện trong log. Xuất SRT khi còn nghi vấn cần xác nhận vì các đoạn chưa duyệt sẽ không được xuất.

Khi nhập lại JSON/ZIP cũ, câu chữ ngắn đã đạt ngưỡng mới được chuyển từ nghi vấn sang danh sách phụ đề, giữ nguyên điểm OCR. Nếu thời gian chồng lên câu đã có, app giữ lại để chỉnh thời gian trước.

Gói Colab mới dùng cùng cơ chế, lưu nghi vấn/ảnh trong JSON và thêm `can_kiem_tra.csv` vào ZIP tải về nếu có. Cần xuất lại gói để áp dụng kiểm chứng trong lượt quét mới. Với JSON/ZIP cũ, app có thể tách các đoạn ngắn/nghi vấn ngay lúc nhập; chọn dòng sẽ mở video gốc vì file cũ chưa có ảnh/bằng chứng nhiều khung. Có thể tắt kiểm chứng trong Tùy chọn cho lượt quét không muốn tách nghi vấn. Model mạnh hơn hoặc OCR lặp lại cùng kết quả không tự chứng minh vùng ảnh có phụ đề thật.

**Lấy mẫu hình thức phụ đề:** chọn khung có sub rõ và vùng OCR phù hợp, rồi bấm **Tùy chọn → Lấy mẫu hình thức phụ đề**. Nếu chưa đọc thử ở khung hiện tại, app sẽ đọc trước để lấy các dòng được chọn. Có thể đọc thử rồi bỏ tích logo/chữ trong cảnh trước khi lấy mẫu. Mẫu lưu chiều cao chữ gốc, màu nét, độ dày nét tương đối, độ tương phản và tỉ lệ điểm ảnh nét chữ. Tua tới khung rõ khác rồi lấy mẫu thêm để bổ sung. **Xóa mẫu** bỏ các đặc điểm đã lấy. Đây là đo đặc trưng hình ảnh, không huấn luyện model mới và không xác nhận nội dung câu. Bộ kiểm chứng so các đặc điểm với mẫu; khác nhiều đặc điểm thì chuyển sang nghi vấn để duyệt. Mẫu được lưu trong gói Colab và JSON kết quả, khôi phục khi nhập; mở video khác sẽ xóa mẫu hiện tại.

Ngoại lệ chữ ngắn: câu chỉ chứa **一** (kể cả lặp lại, khoảng trắng hay dấu câu) luôn vào **Cần kiểm tra**, dù điểm OCR trên 90%. Câu chứa thêm chữ khác như 一个人 áp dụng quy tắc thông thường. Nút **Bỏ tất cả câu số <90%** vẫn chỉ bỏ chữ số, không bỏ 一.

## Sửa, xóa và gộp kết quả

**Sửa:** chọn một dòng và bấm **Sửa chữ**, hoặc nhấp đúp ô Nội dung. Hỗ trợ chữ nhiều dòng; Enter xuống dòng, **Ctrl+Enter** lưu, Escape hủy. Bấm ra khỏi ô cũng lưu thay đổi. Có thể nhấp đúp ô Bắt đầu/Kết thúc để sửa thời gian bằng số giây (`12.350`) hoặc dạng `00:00:12,350`.

**Xóa:** chọn một hoặc nhiều dòng bằng Shift/Ctrl, bấm **Xóa đoạn**. Phím Delete cũng xóa các dòng được chọn khi bảng đang có focus và không đang nhập chữ.

**Gộp:** chọn ít nhất hai dòng **liền nhau**, bấm **Gộp đoạn…**. Trong hộp chọn, bấm nội dung của một trong các dòng nguồn rồi bấm **Gộp**. Đoạn mới dùng thời điểm bắt đầu sớm nhất và kết thúc muộn nhất của nhóm, giữ nguyên nội dung được chọn, gồm cả xuống dòng. Khoảng trống giữa các đoạn cũng nằm trong thời gian đoạn gộp. Chọn Hủy để giữ nguyên kết quả.

**Gộp trùng** tự gộp tất cả các nhóm có cảnh báo trùng trong bảng, kể cả khi bạn đang chọn một dòng. Các cặp liền kề cùng khớp được nối thành một nhóm. Mỗi nhóm giữ nội dung của dòng có điểm OCR gốc cao nhất trước khi làm tròn. Nếu bằng điểm, ứng dụng giữ dòng đầu tiên đạt điểm đó. Đoạn gộp bao trùm thời gian của cả nhóm. Rê chuột lên dòng để xem điểm OCR đã giữ. Bấm **Hoàn tác** một lần để khôi phục cả lượt gộp.

**Hoàn tác:** nút Hoàn tác phục hồi thao tác sửa/xóa/gộp gần nhất, tối đa 30 thao tác trong lượt kết quả hiện tại. Ctrl+Z hoạt động khi bảng có focus; khi đang nhập chữ, trình soạn thảo xử lý Ctrl+Z riêng. Một lượt quét thành công mới hoặc mở video mới thay thế danh sách và lịch sử hiện tại.

Màu nền dòng được chọn theo thứ tự ưu tiên **đỏ → cam → vàng**:

- **Đỏ:** điểm OCR gốc dưới **80%**; đúng 80% không thuộc điều kiện này.
- **Cam:** có từ tiếng Anh nghi sai chính tả, ví dụ `flm`, `frst`, `Offcial`. Chỉ cảnh báo và gợi ý, không tự sửa chữ.
- **Vàng** đánh dấu cả hai dòng liền kề khi chúng cách nhau tối đa 0,1 giây và có nội dung giống hoặc gần giống. So sánh bỏ qua hoa/thường, dấu câu và khoảng trắng. Nếu câu ngắn hơn có 1–3 ký tự sau chuẩn hóa, cho phép tối đa 1 lần thêm, bớt hoặc thay ký tự. Từ 4 ký tự trở lên, cho phép tối đa 2 lần. Quy tắc áp dụng cả cho kết quả nhập từ Colab.
- **Trắng:** không mắc ba điều kiện trên. Điểm cao, cờ cần kiểm tra cũ hoặc đã sửa thủ công không tự làm đổi màu nền.

Rê chuột lên bất kỳ ô nào để xem tất cả lý do, kể cả khi một màu ưu tiên đã che các cảnh báo khác. Màu được tính lại sau khi sửa/xóa/gộp/hoàn tác. Cột tin cậy chuyển thành **Đã sửa** khi sửa/gộp; tooltip giữ điểm OCR gốc để tham khảo. Các lỗi thời gian/chữ rỗng hiển thị bằng chữ đỏ và tooltip lỗi, phải sửa trước khi xuất; không ghi đè quy tắc màu nền. Sau khi xóa/gộp, số thứ tự trong SRT được đánh lại liên tục.

Cảnh báo chính tả dùng từ điển tiếng Anh cục bộ, ưu tiên ít báo nhầm: chỉ nghi ngờ từ lệch một ký tự so với từ thông dụng, bỏ qua mã/số, chữ viết tắt và từ có chữ hoa giữa câu để giữ tên riêng như Kunzi. Các tên đã lưu trong accepted_words.txt vẫn được nạp; ô nhập tên riêng đã được bỏ khỏi Tùy chọn. Bộ kiểm tra này không kiểm tra ngữ pháp, không phát hiện mọi lỗi và không kiểm tra chính tả tiếng Trung.

## Cách xác định mốc thời gian

Tool giải mã video tuần tự, giữ ảnh vùng sub của khoảng đang xét trong RAM. OCR lấy mẫu khoảng 0,5 giây. Khi hai mẫu khác chữ, đọc điểm giữa và tiếp tục chia khoảng có thay đổi, tới khoảng 0,1 giây hoặc khi không còn frame nguồn ở giữa. Timestamp lấy từ khung hình thực qua PyAV, hỗ trợ VFR. Các mục ngắn hơn 0,08 giây bị loại để giảm nháy OCR.

Tool ổn định một số nhầm ký tự tiếng Anh như `I/l`, mất `i/l`, `rn/m` khi câu đủ dài và hình nét chữ cũng khớp. Thay đổi số, chữ Trung hoặc từ khác không được gộp chỉ vì câu gần giống. Sau lượt quét, các đoạn liền nhau có cùng chữ chuẩn hóa được tự gộp; khoảng hụt OCR tối đa 0,1 giây cũng được nối. Khoảng trống dài hơn hoặc có một câu khác ở giữa sẽ giữ riêng. Với khoảng trống thật rất ngắn giữa hai lần lặp cùng câu, quy tắc nối 0,1 giây cũng có thể gộp chúng; cần kiểm tra lại mốc của đoạn gộp. Ô thông báo ghi số kết quả OCR đã ổn định và số đoạn trùng được gộp. Các cờ bất định nội bộ không tự làm dòng đổi màu; bảng dùng các điều kiện màu nêu trên.

Các cụm chữ cùng hàng nhưng cách xa nhau được tách trước khi lọc ngôn ngữ, tránh ghép biển chữ ở rìa ảnh vào phụ đề. Crop nhận diện tiếng Anh được thu sát nét chữ để giảm dao động khi hộp OCR thừa/thiếu viền. So sánh hình nét chữ dùng tương phản cục bộ, giúp ổn định khi nền chuyển cảnh hoặc chữ mờ dần.

Hai đầu cùng chữ hoặc cùng trống vẫn có thể che giấu một câu/khoảng trống rất ngắn nằm hoàn toàn giữa hai mẫu. Bước quét 0,5 giây không bảo đảm tìm đủ câu ngắn hơn 0,5 giây. Mục tiêu 0,1 giây là độ rộng khoảng tìm biên, không phải cam kết OCR luôn đúng. Chữ mờ, hiệu ứng xuất hiện dần, karaoke, phụ đề đổi vị trí hoặc chữ trong cảnh giống sub vẫn cần kiểm tra lại.

Khung có chữ phù hợp nhưng OCR điểm thấp được thử đọc lại; nếu chưa rõ, không tự coi là phụ đề biến mất. Tool có thể vẫn bỏ sót hoàn toàn một vùng chữ khó đọc. Mô hình Trung đi kèm không bảo đảm đọc tốt mọi chữ phồn thể/hiếm/font cách điệu.

## Kiểm tra

Video mẫu trong `test_artifacts/demo_dual.mp4`, `demo_zh.mp4`, `demo_en.mp4`. Các ảnh giao diện và đầu ra kiểm thử cũng nằm trong thư mục này.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_*.py -v
.venv\Scripts\python.exe tests\integration.py
.venv\Scripts\python.exe tests\gui_smoke.py
.venv\Scripts\python.exe tests\gui_editing.py
.venv\Scripts\python.exe tests\gui_review.py
.venv\Scripts\python.exe tests\gui_layout.py
```

Kiểm tra OCR thật gồm hai ngôn ngữ, một dòng, nhiều dòng, câu lặp, khoảng trống, lọc màu/vị trí và VFR. Kiểm tra sửa kết quả gồm nội dung nhiều dòng, thời gian, chọn nội dung gộp, xóa nhiều dòng, hoàn tác, hủy gộp, lưu ô đang sửa trước khi xuất và xác thực SRT. Kiểm tra giao diện ở nhiều kích thước/mức DPI. Lỗi ứng dụng ghi trong `sublens.log`.

## Thành phần

PySide6 Essentials, OpenCV, PyAV/FFmpeg, [RapidOCR](https://github.com/RapidAI/RapidOCR) và ONNX Runtime. Các model [PaddleOCR PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.en.md) Tiny/Small/Medium dùng chung cho Trung/Anh, nguồn ONNX [RapidAI v3.10.0](https://www.modelscope.cn/models/RapidAI/RapidOCR/files); SHA256 cố định trong `subocr/ocr_models.py`. Gói Colab chỉ chứa hai model của cỡ đang chọn. Từ điển tiếng Anh lấy từ [SymSpellPy](https://github.com/mammothb/symspellpy/blob/master/symspellpy/frequency_dictionary_en_82_765.txt), đóng gói sẵn; nguồn, hash và giấy phép trong `assets/dictionaries`. Không cần cài thêm thư viện hay dùng mạng để kiểm tra từ. Các thành phần giữ giấy phép riêng của tác giả; xem kho nguồn và metadata trong môi trường trước khi phân phối lại.
