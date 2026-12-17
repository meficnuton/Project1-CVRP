# Project I — CVRP

Nghiên cứu, thiết kế và đánh giá các thuật toán giải bài toán Capacitated Vehicle Routing Problem (CVRP).

## Định hướng

- Nghiên cứu mô hình toán học và các phương pháp giải CVRP.
- Tập trung vào Evolutionary Algorithms và Metaheuristics.
- Triển khai và đánh giá thuật toán bằng thực nghiệm có thể tái lập.

## Cấu trúc hiện tại

- `report/`: báo cáo của dự án theo tuần.
- Trong `report/week*`, chỉ file `main.pdf` được đưa vào Git; các file nguồn, hình vẽ và file tạm được bỏ qua bằng `.gitignore`.
- `docs/project-i/`: đặc tả, giao thức, kiến trúc (`architecture.md`) và bàn giao theo từng phiếu.
- `src/`, `tests/`: solver C++17 (tách riêng `ga.cpp`, `multistart.cpp`, `ma.cpp`, `local_search.cpp`) và kiểm thử CLI bằng Python 3.10+.
- `scripts/`, `data/cvrplib-x/`, `results/`: script tải & xác thực trọn bộ 100 instance CVRPLib Set X cùng `manifest.csv` (SHA-256, BKS), bộ script chạy pilot/test benchmark & phân tích thống kê (`run_week11_*.py`, `analyze_week11.py`, `run_week12_pilot.py`, `run_week12_test.py`, `analyze_week12.py`) và các file tổng hợp kết quả CSV/JSON trong `results/week11/`, `results/week12/`.

## Tải và xác thực bộ dữ liệu CVRPLib Set X

```sh
python scripts/download_cvrplib_x.py --cvrp-exe build/cvrp.exe
```

Script tải đủ 100 cặp `.vrp` / `.sol` BKS của bộ X vào `data/cvrplib-x/`, chạy `build/cvrp.exe validate` cho từng cặp và xuất `data/cvrplib-x/manifest.csv`. Các file thô `.vrp`/`.sol` được bỏ qua trong `.gitignore`; chỉ `manifest.csv` được theo dõi bằng Git.

## Build và kiểm thử solver

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Trên Windows, dùng `build/cvrp.exe`; thay bằng `build/cvrp` trên Linux. `ctest` chạy cả oracle Split duyệt toàn bộ điểm cắt và các ca validator từ chối nghiệm sai.

```sh
build/cvrp.exe solve data/cvrplib-x/X-n101-k25.vrp --method savings --out build/X-n101-k25-savings.sol
build/cvrp.exe validate data/cvrplib-x/X-n101-k25.vrp build/X-n101-k25-savings.sol
build/cvrp.exe validate data/cvrplib-x/X-n101-k25.vrp data/cvrplib-x/X-n101-k25.sol
```

Solver chuẩn hóa hoàn toàn theo định dạng **CVRPLib Set X**: file `.vrp` có kho là node `1`, các khách hàng là node `2..DIMENSION`; file `.sol` và tham số `--tour 1,2,3,4` dùng nhãn khách hàng `1..n` (tương thích trực tiếp với các file BKS của CVRPLib). Solver hỗ trợ CVRP đối xứng một kho, `EUC_2D` tọa độ nguyên, làm tròn từng cạnh và số tuyến tự do.

### GA, multi-start và MA

```sh
for method in ga multistart ma; do
  build/cvrp.exe solve examples/line4.vrp --method "$method" --seed 17 --steps 100 --out "build/$method.sol" --log "build/$method.csv"
  build/cvrp.exe validate examples/line4.vrp "build/$method.sol"
done
```

`--steps` là số con hoặc số lần khởi tạo lại, không phải số move; `--ls-cap` là trần candidate trên một nghiệm (`0` để chạy đến tối ưu cục bộ trên danh sách láng giềng); `--ls-prob` (chỉ dùng cho `ma`, mặc định `1.0`) là xác suất áp dụng Local Search lên mỗi cá thể con. Với `multistart` và `ma`, có thể chọn chế độ láng giềng `--ls-mode basic|extended|swapstar` (mặc định `basic`; `extended` bổ sung 2-opt*, Or-opt-2 và các phép di chuyển nội tuyến; `swapstar` bổ sung thêm toán tử SWAP* liên tuyến dùng lọc quạt góc cực và $K$ láng giềng). Với `ga` và `ma`, có thể chọn phép lai ghép `--crossover ox|pmx|cx` (mặc định `ox`) và đột biến `--mutation swap|inversion|insertion` (mặc định `swap`). Riêng `ma` hỗ trợ quản lý đa dạng quần thể `--diversity none|dedup|biased`, tối ưu cục bộ quần thể khởi tạo `--init-ls 0|1`, khởi động lại khi trì trệ `--restart-patience N`, và tìm kiếm vượt tải có phạt `--infeasible 0|1` kèm `--repair-prob P` (mặc định `0.5`) và `--target-feasible P` (mặc định `0.2`). Dùng `--cpu-seconds` (kèm tùy chọn `--milestones S1,S2,... --milestone-prefix PREFIX` để chụp nghiệm tại các mốc thời gian) khi đo theo CPU thay vì so theo số bước. Seed và số bước cố định tái lập trên cùng bản build; cột timestamp vẫn có thể khác.

### Chạy thực nghiệm và phân tích (tuần 11 & tuần 12)

```sh
python scripts/run_week11_pilot.py
python scripts/run_week11_test.py
python scripts/analyze_week11.py

python scripts/run_week12_pilot.py --stage all
python scripts/run_week12_test.py --method all
python scripts/analyze_week12.py
```

Các file `.sol` và log `.csv` thô trong `results/` được bỏ qua trong `.gitignore`; các file cấu hình khóa và tổng hợp số liệu (`.csv`/`.json`) trong `results/week11/` và `results/week12/` được giữ lại để đối chiếu báo cáo.
