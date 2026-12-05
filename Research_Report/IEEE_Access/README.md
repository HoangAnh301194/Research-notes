# IEEE Access manuscript (working draft)

Entry point: `main.tex`.

- [PDF bài báo](main.pdf)
- [Mã nguồn](main.tex)
- [Figure](Figures/)
- [requirements.txt](requirements.txt)

## Hướng dẫn mở, chỉnh sửa và build bài báo (Windows)

### 1. Cài đặt phần mềm

- [Draw.io Desktop](https://github.com/jgraph/drawio-desktop/releases/latest): mở, chỉnh sửa và xuất figure.
- [MiKTeX](https://miktex.org/download): biên dịch LaTeX bằng pdfLaTeX. Trong MiKTeX Console, kiểm tra Updates và bật tự cài package thiếu (Install missing packages on-the-fly).
- [Git for Windows](https://git-scm.com/download/win) nếu muốn clone/pull/push; có thể tải ZIP thay thế.
- TeXworks (đi kèm MiKTeX) hoặc [VS Code](https://code.visualstudio.com/) + LaTeX Workshop để sửa main.tex.

Nếu có Winget, cài bằng PowerShell:

```powershell
winget install --id JGraph.Draw --exact --accept-source-agreements --accept-package-agreements
winget install --id MiKTeX.MiKTeX --exact --accept-source-agreements --accept-package-agreements
```

Mở PowerShell mới sau khi cài. Nếu không có Winget hoặc cài thất bại, dùng bộ cài từ các link trên. Template IEEE Access đã có trong thư mục template/. Danh sách phụ thuộc được ghi trong requirements.txt; không dùng pip install.

### 2. Mở mã nguồn

Tải ZIP của repo trên GitHub và giải nén, hoặc clone bằng Git:

```powershell
git clone https://github.com/HoangAnh301194/Research-notes.git
cd .\Research-notes\Research_Report\IEEE_Access
```

Nếu đã có repo, không cần clone lại; mở PowerShell tại Research_Report/IEEE_Access. Các lệnh tiếp theo đều chạy từ thư mục IEEE_Access, không phụ thuộc đường dẫn trên máy tác giả.

- main.tex: nội dung cần chỉnh sửa.
- Figures/Fig1.drawio, Fig2.drawio, Fig3.drawio: file nguồn sơ đồ.
- Figures/Fig1.pdf, Fig2.pdf, Fig3.pdf: figure dùng trong LaTeX.
- template/: class IEEE Access và tài nguyên đi kèm; giữ nguyên cấu trúc.
- main.pdf: bản PDF đã build.

### 3. Build Draw.io (xuất figure PDF)

**Qua giao diện:** mở file nguồn riêng bằng Draw.io Desktop, chỉnh sửa và lưu. Chọn File > Export as > PDF, bật Crop nếu có, xuất đúng tên vào Figures/. Nếu chỉnh file Draw.io tổng hợp nhiều trang, cần đồng bộ trang tương ứng sang file nguồn riêng. Fig. 4 chưa đưa vào bài báo.

**Qua PowerShell:** đóng các cửa sổ Draw.io đang mở rồi chạy:

```powershell
$drawio = (Get-Command draw.io.exe -ErrorAction SilentlyContinue).Source
if (-not $drawio) {
    $roots = @($env:ProgramFiles, [Environment]::GetEnvironmentVariable('ProgramFiles(x86)'), "$env:LOCALAPPDATA\Programs") | Where-Object { $_ -and (Test-Path $_) }
    $drawio = Get-ChildItem -Path $roots -Filter "draw.io.exe" -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $drawio) { throw "Install Draw.io Desktop first." }
Push-Location .\Figures
try {
    foreach ($i in 1..3) {
        & $drawio -x -f pdf --crop -o "Fig$i.pdf" "Fig$i.drawio"
    }
    Get-ChildItem .\Fig[123].pdf | Select-Object Name,Length,LastWriteTime
} finally {
    Pop-Location
}
```

Chỉ cần export figure đã sửa (đổi 1..3 thành 1..2 nếu chỉ sửa Fig. 1–2). Kiểm tra dung lượng, thời gian cập nhật và mở PDF để đối chiếu hình. Log Draw.io có thể không theo thứ tự, có cảnh báo GPU cache; kiểm tra file đầu ra trước khi tiếp tục. Nếu CLI không kết thúc hoặc báo lỗi, dùng cách export qua giao diện.

Để cập nhật ảnh trong báo cáo ngày 03/12/2026, export PNG của Fig. 1–2 rồi thay lần lượt Research_Report/261203/image.png và image-1.png. Không cần PNG để build nếu đã có figure PDF.

### 4. Build LaTeX PDF

Đóng PDF nếu trình đọc đang khóa file. Chạy trong thư mục IEEE_Access:

```powershell
if (-not (Test-Path .\template\ieeeaccess.cls)) {
    throw "Missing IEEE Access template folder."
}
$template = (Resolve-Path .\template).Path.Replace('\','/')
$env:TEXINPUTS   = ".;$template//;"
$env:TFMFONTS    = ".;$template//;"
$env:T1FONTS     = ".;$template//;"
$env:TEXFONTMAPS = ".;$template//;"

foreach ($pass in 1..2) {
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw "LaTeX build failed. See main.log." }
}
Get-Item .\main.pdf | Select-Object Name,Length,LastWriteTime
Start-Process .\main.pdf
```

Các biến môi trường chỉ có hiệu lực trong PowerShell hiện tại, giúp tìm class và tài nguyên IEEE Access trong template/. Chạy lại khi mở terminal mới. **Không cần BibTeX** vì tài liệu tham khảo dùng thebibliography trực tiếp trong main.tex. Chạy pdfLaTeX hai lần, thêm một lần nếu log yêu cầu.

### 5. Kiểm tra và xử lý lỗi

- ieeeaccess.cls not found: kiểm tra `Test-Path .\template\ieeeaccess.cls`, chạy lại cấu hình môi trường; dùng `kpsewhich ieeeaccess.cls` để kiểm tra.
- draw.io.exe not found: cài Draw.io Desktop hoặc chỉ định đúng vị trí; có thể export qua giao diện.
- Thiếu package: cài package báo thiếu bằng MiKTeX Console.
- Underfull hbox: cảnh báo bố cục, kiểm tra PDF.
- MiKTeX not checked for updates: kiểm tra Updates trong MiKTeX Console.
- Figure cũ: kiểm tra PDF trong Figures/ đã xuất lại rồi build main.tex.
- Build thành công khi pdfLaTeX trả mã thoát 0, không có fatal error và main.pdf được tạo/cập nhật.

### 6. Overleaf (tùy chọn)

Sử dụng [template IEEE Access chính thức](https://ieeeaccess.ieee.org/authors/preparing-your-article/). Upload main.tex, Figures/ và tài nguyên template theo cấu trúc template chính thức; chọn pdfLaTeX và Recompile. Xuất figure ở máy local trước khi upload.

## Draft scope

Sections III-A through III-C describe the implemented offline RGB recognition pipeline in the IPN-Hand and CTPGesture P1 notebooks. Section III-D documents scope and computation, not a novel adaptive algorithm. Figure 4 in the HTML is a research concept and is intentionally excluded from the manuscript until implementation and evaluation. Author names, affiliations, DOI, final results, and funding must be completed before submission.

Implementation references: ../KaggleNotebook/VideoMamba_IPN_Hand_P1_Metrics_Keyframes_Python313.ipynb and ../KaggleNotebook/VideoMamba_CTPGesture_P1_Metrics_Keyframes_Python313.ipynb.
