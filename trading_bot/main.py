"""
=============================================================
MODULE: main.py
MỤC ĐÍCH: Điểm khởi chạy (Entry Point) của toàn bộ hệ thống
=============================================================

KIẾN TRÚC: Multi-Task Learning TCN-LSTM
    - Direction Head: phân loại 3 lớp (Hold/Long/Short)
    - Barrier Head: hồi quy alpha_up (TP) và alpha_down (SL)

QUY TRÌNH THỰC THI:
    1. Đọc config từ config/model_config.yaml
    2. Nạp dữ liệu nến BTC từ file CSV
    3. FeatureCalculator tính chỉ báo, gắn nhãn direction & barrier targets
    4. TrainPipeline huấn luyện Multi-Task theo chiến lược trong config
    5. Xuất kết quả tổng hợp ra console và file CSV

CÁCH CHẠY:
    Từ thư mục gốc trading_bot/:
        python main.py
        python main.py --config config/model_config.yaml
        python main.py --strategy full_train
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import torch
import yaml

# Thêm thư mục gốc vào Python path để import module nội bộ
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.domain.features.calculator import FeatureCalculator
from src.application.train_pipeline import TrainPipeline

# ------------------------------------------------------------------ #
#  CẤU HÌNH LOGGING                                                    #
# ------------------------------------------------------------------ #

def setup_logging(verbose: bool = True) -> logging.Logger:
    """Thiết lập hệ thống logging với định dạng rõ ràng và màu sắc."""
    log_level = logging.INFO if verbose else logging.WARNING

    # Formatter chi tiết với timestamp
    formatter = logging.Formatter(
        fmt='%(asctime)s │ %(levelname)-8s │ %(name)-35s │ %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Handler cho console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)

    # Handler cho file log
    log_dir = ROOT_DIR / 'logs'
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(
        log_dir / f"training_{time.strftime('%Y%m%d_%H%M%S')}.log",
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  HÀM ĐỌC CẤU HÌNH YAML                                              #
# ------------------------------------------------------------------ #

def load_config(config_path: str) -> dict:
    """
    Đọc file cấu hình YAML và trả về dict.

    Tham số:
        config_path (str): Đường dẫn đến file model_config.yaml

    Trả về:
        dict: Dictionary chứa toàn bộ tham số cấu hình
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file config: {config_path}\n"
            f"Hãy kiểm tra đường dẫn hoặc tạo file config."
        )

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    return cfg


# ------------------------------------------------------------------ #
#  HÀM NẠP DỮ LIỆU                                                    #
# ------------------------------------------------------------------ #

def load_ohlcv_data(csv_path: str, time_column: str = 'time') -> pd.DataFrame:
    """
    Nạp dữ liệu nến OHLCV từ file CSV.

    Tham số:
        csv_path   (str): Đường dẫn file CSV
        time_column(str): Tên cột thời gian

    Trả về:
        DataFrame chứa dữ liệu nến thô (chưa tính chỉ báo)
    """
    logger = logging.getLogger(__name__)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {csv_path}\n"
            f"Hãy kiểm tra đường dẫn trong config['data']['csv_path']."
        )

    logger.info(f"Đang nạp dữ liệu từ: {csv_path}")
    df = pd.read_csv(str(csv_path))
    logger.info(f"Nạp thành công: {len(df):,} dòng, {len(df.columns)} cột")
    logger.info(f"Cột dữ liệu: {list(df.columns)}")

    # Parse thời gian
    if time_column in df.columns:
        df[time_column] = pd.to_datetime(df[time_column], utc=True)
        logger.info(
            f"Khoảng thời gian: {df[time_column].min()} "
            f"→ {df[time_column].max()}"
        )
    else:
        logger.warning(
            f"Không tìm thấy cột '{time_column}'. "
            f"Sẽ tạo index datetime tự động."
        )

    return df


# ------------------------------------------------------------------ #
#  HÀM XÁC ĐỊNH THIẾT BỊ TÍNH TOÁN                                    #
# ------------------------------------------------------------------ #

def resolve_device(device_cfg: str) -> torch.device:
    """
    Xác định thiết bị tính toán phù hợp.

    Tham số:
        device_cfg (str): "auto" | "cpu" | "cuda" | "mps"

    Trả về:
        torch.device: Thiết bị được chọn
    """
    logger = logging.getLogger(__name__)

    if device_cfg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Thiết bị: CUDA GPU ({gpu_name})")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Thiết bị: Apple MPS (Metal Performance Shaders)")
        else:
            device = torch.device("cpu")
            logger.info("Thiết bị: CPU")
    else:
        device = torch.device(device_cfg)
        logger.info(f"Thiết bị: {device_cfg} (từ config)")

    return device


# ------------------------------------------------------------------ #
#  HÀM XUẤT KẾT QUẢ                                                   #
# ------------------------------------------------------------------ #

def print_summary(results: list) -> None:
    """In bảng tổng kết kết quả dự đoán cho từng tháng."""
    logger = logging.getLogger(__name__)

    if not results:
        logger.warning("Không có kết quả nào để hiển thị.")
        return

    logger.info("\n" + "=" * 70)
    logger.info("TÓM TẮT KẾT QUẢ DỰ ĐOÁN")
    logger.info("=" * 70)
    logger.info(
        f"{'Tháng':<15} {'Strategy':<25} "
        f"{'Mẫu':<8} {'Acc(%)':<10} "
        f"{'Đáy(1)':<10} {'Đỉnh(2)':<10}"
    )
    logger.info("-" * 70)

    total_correct = 0
    total_samples = 0

    for res in results:
        period = res['period']
        strategy = res['strategy']
        preds = np.array(res['predictions'])
        labels = np.array(res['labels'])

        if len(preds) == 0:
            continue

        n_samples = len(preds)
        n_correct = (preds == labels).sum()
        accuracy = n_correct / n_samples * 100
        n_bottom = (preds == 1).sum()
        n_top = (preds == 2).sum()

        total_correct += n_correct
        total_samples += n_samples

        logger.info(
            f"{period:<15} {strategy:<25} "
            f"{n_samples:<8} {accuracy:<10.2f} "
            f"{n_bottom:<10} {n_top:<10}"
        )

    logger.info("-" * 70)
    if total_samples > 0:
        overall_acc = total_correct / total_samples * 100
        logger.info(f"{'TỔNG CỘNG':<15} {'':<25} "
                    f"{total_samples:<8} {overall_acc:<10.2f}")
    logger.info("=" * 70)


def save_results_to_csv(results: list, output_path: str) -> None:
    """Lưu kết quả dự đoán ra file CSV để phân tích thêm."""
    logger = logging.getLogger(__name__)

    rows = []
    for res in results:
        period = res['period']
        for pred, label in zip(res['predictions'], res['labels']):
            rows.append({
                'period': period,
                'strategy': res['strategy'],
                'prediction': pred,
                'true_label': label,
                'correct': int(pred == label)
            })

    if rows:
        df_out = pd.DataFrame(rows)
        df_out.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"Đã lưu kết quả chi tiết: {output_path}")


# ------------------------------------------------------------------ #
#  HÀM CHÍNH                                                           #
# ------------------------------------------------------------------ #

def main(args: argparse.Namespace) -> None:
    """Hàm điều phối toàn bộ pipeline từ đầu đến cuối."""
    logger = logging.getLogger(__name__)

    logger.info("╔" + "═" * 60 + "╗")
    logger.info("║   HỆ THỐNG DỰ ĐOÁN ĐẢO CHIỀU BTC - Multi-Task TCN-LSTM ║")
    logger.info("║   Direction Head (Hold/Long/Short) + Barrier Head (TP/SL)║")
    logger.info("╚" + "═" * 60 + "╝")

    start_time = time.time()

    # ----------------------------------------------------------------
    # BƯỚC 1: Đọc file cấu hình
    # ----------------------------------------------------------------
    logger.info("\n>>> BƯỚC 1: Đọc file cấu hình YAML...")
    cfg = load_config(args.config)

    # Ghi de model_type neu truyen tu command line
    if args.model:
        cfg['model_type'] = args.model
        logger.info(f"  Override model_type tu CLI: '{args.model}'")

    model_type = cfg.get('model_type', 'tcn_lstm')
    logger.info(f"  Kien truc model: {model_type}")

    # Ghi de strategy neu truyen tu command line
    if args.strategy:
        cfg['training_strategy'] = args.strategy
        logger.info(f"  Override strategy tu CLI: '{args.strategy}'")

    strategy = cfg['training_strategy']
    logger.info(f"  Chien luoc huan luyen: {strategy}")

    # Ghi đè file dữ liệu nếu truyền từ CLI
    if args.data:
        cfg['data']['csv_path'] = args.data
        logger.info(f"  Override data path từ CLI: '{args.data}'")

    # Ghi đè epochs, batch_size, lr nếu truyền từ CLI
    if strategy in ['expanding', 'incremental', 'full_train']:
        if args.epochs is not None:
            cfg[strategy]['epochs'] = args.epochs
            logger.info(f"  Override epochs cho strategy {strategy} từ CLI: {args.epochs}")
        if args.batch_size is not None:
            cfg[strategy]['batch_size'] = args.batch_size
            logger.info(f"  Override batch_size cho strategy {strategy} từ CLI: {args.batch_size}")
        if args.lr is not None:
            cfg[strategy]['lr'] = args.lr
            logger.info(f"  Override lr cho strategy {strategy} từ CLI: {args.lr}")
    elif strategy == 'fine_tune':
        if args.epochs is not None:
            cfg['fine_tune']['epochs_fine_tune'] = args.epochs
            cfg['fine_tune']['epochs_base'] = max(1, args.epochs * 2)
            logger.info(f"  Override epochs (fine_tune/base) từ CLI: {args.epochs}/{max(1, args.epochs * 2)}")
        if args.batch_size is not None:
            cfg['fine_tune']['batch_size'] = args.batch_size
            logger.info(f"  Override batch_size từ CLI: {args.batch_size}")
        if args.lr is not None:
            cfg['fine_tune']['lr_fine_tune'] = args.lr
            cfg['fine_tune']['lr_base'] = args.lr * 2
            logger.info(f"  Override lr (fine_tune/base) từ CLI: {args.lr}/{args.lr * 2}")

    logger.info(f"  Sequence length: {cfg['data']['sequence_length']} nến")
    logger.info(f"  Base train months: {cfg['data']['base_train_months']} tháng")

    # Thiết lập seed ngẫu nhiên để tái lập kết quả
    seed = cfg['system'].get('random_seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    logger.info(f"  Random seed: {seed}")

    # ----------------------------------------------------------------
    # BƯỚC 2: Nạp dữ liệu nến thô
    # ----------------------------------------------------------------
    logger.info("\n>>> BƯỚC 2: Nạp dữ liệu OHLCV từ CSV...")
    csv_path = cfg['data']['csv_path']
    time_column = cfg['data']['time_column']
    df_raw = load_ohlcv_data(csv_path, time_column)

    # ----------------------------------------------------------------
    # BƯỚC 3: Tính toán đặc trưng, gắn nhãn Direction & Barrier Targets
    # ----------------------------------------------------------------
    logger.info("\n>>> BƯỚC 3: Đang tính toán đặc trưng, gắn nhãn và barrier targets...")
    labeling_order = cfg['labeling']['order']
    barrier_cfg = cfg.get('barrier_label', {})
    calculator = FeatureCalculator(
        labeling_order=labeling_order,
        tp_atr_multiplier=barrier_cfg.get('tp_atr_multiplier', 2.0),
        sl_atr_multiplier=barrier_cfg.get('sl_atr_multiplier', 1.0),
        min_barrier_pct=barrier_cfg.get('min_barrier_pct', 0.003),
        max_barrier_pct=barrier_cfg.get('max_barrier_pct', 0.10),
    )
    df_labeled = calculator.compute(df_raw)

    # Lấy danh sách cột đặc trưng (loại trừ time, target, barrier_up, barrier_down)
    feature_columns = calculator.get_feature_columns(df_labeled)
    num_features = len(feature_columns)
    logger.info(f"  Số đặc trưng: {num_features}")
    logger.info(f"  Danh sách features: {feature_columns}")

    # Cập nhật num_features vào config để truyền vào mô hình
    cfg['model']['num_features'] = num_features

    # ----------------------------------------------------------------
    # BƯỚC 4: Xác định thiết bị tính toán
    # ----------------------------------------------------------------
    logger.info("\n>>> BƯỚC 4: Xác định thiết bị tính toán...")
    device = resolve_device(cfg['system'].get('device', 'auto'))

    # ----------------------------------------------------------------
    # BƯỚC 5: Khởi chạy pipeline huấn luyện cuốn chiếu
    # ----------------------------------------------------------------
    logger.info(f"\n>>> BƯỚC 5: Khởi chạy TrainPipeline "
                f"(strategy='{cfg['training_strategy']}')")

    pipeline = TrainPipeline(
        cfg=cfg,
        df_labeled=df_labeled,
        feature_columns=feature_columns,
        device=device
    )

    results = pipeline.run()

    # ----------------------------------------------------------------
    # BƯỚC 6: Xuất kết quả tổng hợp
    # ----------------------------------------------------------------
    logger.info("\n>>> BƯỚC 6: Xuất kết quả...")
    print_summary(results)

    # Lưu kết quả ra CSV
    output_dir = ROOT_DIR / 'outputs'
    output_dir.mkdir(exist_ok=True)
    output_csv = output_dir / f"results_{cfg['training_strategy']}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    save_results_to_csv(results, str(output_csv))

    elapsed = time.time() - start_time
    logger.info(f"\n✓ Hoàn tất! Tổng thời gian: {elapsed:.1f} giây "
                f"({elapsed/60:.1f} phút)")


# ------------------------------------------------------------------ #
#  ARGUMENT PARSER & ENTRY POINT                                       #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hệ thống huấn luyện mô hình TCN-LSTM dự đoán đảo chiều BTC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py
  python main.py --config config/model_config.yaml
  python main.py --strategy expanding
  python main.py --strategy fine_tune
  python main.py --strategy ensemble_multi_regime
        """
    )

    parser.add_argument(
        '--config',
        type=str,
        default=str(ROOT_DIR / 'config' / 'model_config.yaml'),
        help='Đường dẫn đến file cấu hình YAML (mặc định: config/model_config.yaml)'
    )

    parser.add_argument(
        '--model',
        type=str,
        choices=['tcn_lstm', 'lstm', 'tft', 'lightgbm', 'xgboost', 'catboost', 'svm'],
        default=None,
        help='Ghi de model_type tu command line (tcn_lstm/lstm/tft/lightgbm/xgboost/catboost/svm)'
    )

    parser.add_argument(
        '--strategy',
        type=str,
        choices=['expanding', 'fine_tune', 'ensemble_multi_regime', 'incremental', 'full_train'],
        default=None,
        help='Ghi de chien luoc huan luyen tu command line'
    )

    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='Đường dẫn file dữ liệu CSV (OHLCV) để ghi đè cấu hình'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Ghi đè số lượng epoch huấn luyện từ command line'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Ghi đè kích thước batch huấn luyện từ command line'
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Ghi đè learning rate từ command line'
    )

    args = parser.parse_args()

    # Thiết lập logging
    logger = setup_logging(verbose=True)

    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("\n⚠ Người dùng dừng chương trình (Ctrl+C)")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"❌ Lỗi nghiêm trọng: {e}")
        sys.exit(1)
