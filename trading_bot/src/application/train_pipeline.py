"""
=============================================================
MODULE: src/application/train_pipeline.py
MỤC ĐÍCH: Bộ não điều khiển toàn bộ pipeline huấn luyện Multi-Task
=============================================================

CLASS TrainPipeline:
    - Đọc training_strategy và model_type từ config
    - Hỗ trợ 7 kiến trúc model:
        1. "tcn_lstm"  - TCN + LSTM (Deep Learning)
        2. "lstm"      - Standalone LSTM (Deep Learning)
        3. "tft"       - Temporal Fusion Transformer (Deep Learning)
        4. "lightgbm"  - LightGBM (Tree-based)
        5. "xgboost"   - XGBoost (Tree-based)
        6. "catboost"  - CatBoost (Tree-based)
        7. "svm"       - Support Vector Machine (Classical ML)
    - Thực thi 1 trong 5 chế độ huấn luyện:
        1. "expanding"             - Cửa sổ mở rộng cuốn chiếu
        2. "fine_tune"             - Học kế thừa / thích ứng ngắn hạn
        3. "ensemble_multi_regime" - Hợp nhất 2 mô hình đa chế độ
        4. "incremental"           - Học đúng 1 epoch cho tháng mới
        5. "full_train"            - Huấn luyện All-in-one có Early Stopping
    - Hỗ trợ Multi-Task Learning (MTL) với 2 outputs:
        - Direction (Classification)
        - Barrier (Regression: alpha_up, alpha_down)
    - Sử dụng MultiTaskTradingLoss (Focal + Penalty + Huber Loss) cho DL models
    - Đánh giá bằng Precision, Recall, F1, Confusion Matrix, Sharpe Ratio
"""

import logging
import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error

from src.domain.models.tcn_lstm import MultiTaskTCNLSTM, build_model_from_config
from src.domain.models.model_factory import build_model, is_deep_learning_model, is_tree_model, get_model_type
from src.domain.models.loss import MultiTaskTradingLoss
from src.domain.models.tree_models import prepare_flat_features
from src.infrastructure.dataset import (
    TradingDataset, MonthlyDataSplitter, create_dataloader
)

logger = logging.getLogger(__name__)


class TrainPipeline:
    """
    Pipeline huấn luyện cho mô hình Multi-Task TCN-LSTM.
    """

    def __init__(
        self,
        cfg: dict,
        df_labeled: pd.DataFrame,
        feature_columns: List[str],
        device: torch.device
    ):
        self.cfg = cfg
        self.feature_columns = feature_columns
        self.num_features = len(feature_columns)
        self.device = device
        self.model_type = get_model_type(cfg)
        self.is_deep = is_deep_learning_model(cfg)
        self.is_tree = is_tree_model(cfg)

        self.sequence_length = cfg['data']['sequence_length']
        self.base_train_months = cfg['data']['base_train_months']
        self.strategy = cfg['training_strategy']

        # Sequence length riêng cho tree models (flatten vector nhỏ hơn)
        if self.is_tree:
            tree_cfg_key = self.model_type
            self.seq_len_tree = cfg.get(tree_cfg_key, {}).get('sequence_length_tree', 50)
        else:
            self.seq_len_tree = self.sequence_length

        checkpoint_dir = cfg.get('ensemble', {}).get('checkpoint_dir', 'checkpoints')
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.splitter = MonthlyDataSplitter(
            df=df_labeled,
            time_column=cfg['data']['time_column'],
            sequence_length=self.sequence_length
        )
        self.df = self.splitter.df

        self.results: List[Dict] = []
        logger.info(
            f"TrainPipeline khởi tạo: model='{self.model_type}', strategy='{self.strategy}', "
            f"num_features={self.num_features}, device={device}"
        )

    # ================================================================ #
    #  PHƯƠNG THỨC ĐIỀU PHỐI CHÍNH                                      #
    # ================================================================ #
    def run(self) -> List[Dict]:
        logger.info("=" * 60)
        logger.info(f"KÍCH HOẠT CHIẾN LƯỢC MULTI-TASK: '{self.strategy.upper()}' | MODEL: '{self.model_type.upper()}'")
        logger.info("=" * 60)

        # Tree-based models chỉ hỗ trợ full_train (fit một lần trên toàn bộ dữ liệu)
        if self.is_tree:
            self.results = self._run_tree_full_train()
        elif self.strategy == "expanding":
            self.results = self._run_expanding()
        elif self.strategy == "fine_tune":
            self.results = self._run_fine_tune()
        elif self.strategy == "ensemble_multi_regime":
            self.results = self._run_ensemble()
        elif self.strategy == "incremental":
            self.results = self._run_incremental_monthly()
        elif self.strategy == "full_train":
            self.results = self._run_full_dataset()
        else:
            raise ValueError(f"Chiến lược '{self.strategy}' không hợp lệ.")

        logger.info("=" * 60)
        logger.info(f"Hoàn tất xử lý pipeline!")
        logger.info("=" * 60)
        return self.results

    # ================================================================ #
    #  TREE-BASED MODEL PIPELINE (fit/predict API)                       #
    # ================================================================ #
    def _run_tree_full_train(self) -> List[Dict]:
        """
        Huấn luyện tree-based model (LightGBM/XGBoost/CatBoost) trên toàn bộ dữ liệu.
        Chia theo thời gian: train/val = (1 - val_ratio) / val_ratio
        """
        cfg_full = self.cfg.get('full_train', {})
        val_ratio = cfg_full.get('val_ratio', 0.15)

        logger.info(f"[{self.model_type.upper()}] Chuẩn bị dữ liệu flat (seq={self.seq_len_tree})...")

        total_len = len(self.df)
        val_size = int(total_len * val_ratio)
        train_size = total_len - val_size

        df_train = self.df.iloc[:train_size].copy()
        df_val   = self.df.iloc[train_size:].copy()

        # Chuẩn bị flat features
        X_train, y_dir_train, y_bar_train = prepare_flat_features(
            df_train, self.feature_columns, self.seq_len_tree
        )
        X_val, y_dir_val, y_bar_val = prepare_flat_features(
            df_val, self.feature_columns, self.seq_len_tree
        )

        if len(X_train) == 0 or len(X_val) == 0:
            logger.warning("Dữ liệu rỗng sau khi tạo flat features!")
            return []

        logger.info(f"  Train: {len(X_train)} samples | Val: {len(X_val)} samples")
        logger.info(f"  Feature dim: {X_train.shape[1]}")

        # Khởi tạo và huấn luyện model
        model = build_model(self.cfg, self.num_features)
        model.fit(X_train, y_dir_train, y_bar_train)

        # Dự đoán trên Val
        dir_preds, bar_preds = model.predict(X_val)

        # Lưu model
        ckpt_path = os.path.join(self.checkpoint_dir, f"{self.model_type}_full_train.pkl")
        model.save(ckpt_path)

        # Đánh giá
        self._log_metrics(
            predictions=dir_preds.tolist(),
            true_labels=y_dir_val.tolist(),
            pred_barriers=bar_preds.tolist(),
            true_barriers=y_bar_val.tolist(),
            df_test=df_val,
        )

        return [{
            'period': 'Full_Dataset_Val',
            'strategy': f'{self.model_type}_full_train',
            'predictions': dir_preds.tolist(),
            'labels': y_dir_val.tolist(),
            'pred_barriers': bar_preds.tolist(),
            'true_barriers': y_bar_val.tolist(),
            'checkpoint': ckpt_path,
        }]

    # ================================================================ #
    #  CHẾ ĐỘ 5: FULL TRAIN (ALL-IN-ONE WITH EARLY STOPPING)         #
    # ================================================================ #
    def _run_full_dataset(self) -> List[Dict]:
        """
        Huấn luyện trên toàn bộ dữ liệu, chia Train / Validation theo tỷ lệ thời gian.
        Sử dụng Early Stopping để tránh Overfitting.
        """
        cfg_full = self.cfg.get('full_train', {})
        val_ratio = cfg_full.get('val_ratio', 0.15)
        epochs = cfg_full.get('epochs', 100)
        lr = cfg_full.get('lr', 0.001)
        batch_size = cfg_full.get('batch_size', 64)
        patience = cfg_full.get('patience', 15)

        logger.info(f"[Full Train] Chia dữ liệu theo thời gian: {1-val_ratio:.0%} Train / {val_ratio:.0%} Val")
        
        total_len = len(self.df)
        val_size = int(total_len * val_ratio)
        train_size = total_len - val_size
        
        df_train = self.df.iloc[:train_size].copy()
        df_val = self.df.iloc[train_size:].copy()

        train_loader, class_weights = create_dataloader(
            df=df_train, feature_columns=self.feature_columns,
            sequence_length=self.sequence_length, batch_size=batch_size,
            shuffle=True, num_workers=self.cfg['system']['num_workers']
        )
        
        val_loader, _ = create_dataloader(
            df=df_val, feature_columns=self.feature_columns,
            sequence_length=self.sequence_length, batch_size=batch_size,
            shuffle=False, num_workers=self.cfg['system']['num_workers']
        )

        model = build_model(self.cfg, self.num_features).to(self.device)
        model = self._train_model_with_validation(
            model=model, train_loader=train_loader, val_loader=val_loader,
            class_weights=class_weights, lr=lr, epochs=epochs, patience=patience
        )

        # Dự đoán trên tập Validation để lấy Metrics
        predictions, true_labels, pred_barriers, true_barriers = self._predict(model, df_val)

        ckpt_path = os.path.join(self.checkpoint_dir, f"{self.model_type}_full_train_best.pt")
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Đã lưu mô hình tốt nhất: {ckpt_path}")

        return [{
            'period': 'Full_Dataset_Val',
            'strategy': 'full_train',
            'predictions': predictions,
            'labels': true_labels,
            'pred_barriers': pred_barriers,
            'true_barriers': true_barriers,
            'checkpoint': ckpt_path
        }]

    # ================================================================ #
    #  CHẾ ĐỘ 4: INCREMENTAL LEARNING (HUẤN LUYỆN 1 LẦN/THÁNG)       #
    # ================================================================ #
    def _run_incremental_monthly(self) -> List[Dict]:
        """
        Nạp trọng số từ tháng N-1, học đúng 1 epoch trên tháng N-1, test trên tháng N.
        """
        cfg_inc = self.cfg.get('incremental', {})
        predict_periods = self.splitter.get_predict_periods(self.base_train_months)
        
        logger.info(f"Incremental: sẽ xử lý {len(predict_periods)} tháng")
        results = []
        
        # BƯỚC 1: Train Base Model
        base_periods = self.splitter.get_all_periods()[:self.base_train_months]
        df_base = self.df[self.df['_period'].isin(base_periods)].copy()

        logger.info(f"[Incremental] Huấn luyện BASE MODEL ({self.base_train_months} tháng)...")
        base_loader, class_weights = create_dataloader(
            df=df_base, feature_columns=self.feature_columns,
            sequence_length=self.sequence_length, batch_size=cfg_inc.get('batch_size', 32),
            shuffle=True, num_workers=self.cfg['system']['num_workers']
        )

        model = build_model(self.cfg, self.num_features).to(self.device)
        model = self._train_model(
            model=model, train_loader=base_loader, class_weights=class_weights,
            lr=self.cfg['expanding']['lr'], epochs=self.cfg['expanding']['epochs'],
            period_label="BASE_MODEL"
        )
        prev_state = copy.deepcopy(model.state_dict())
        
        # BƯỚC 2: Incremental qua từng tháng
        for i, period in enumerate(predict_periods):
            logger.info(f"\n[Incremental {i+1}/{len(predict_periods)}] Tháng Test: {period}")
            
            period_idx = self.splitter.get_all_periods().index(period)
            prev_period = self.splitter.get_all_periods()[period_idx - 1]
            
            df_train_inc = self.df[self.df['_period'] == prev_period].copy()
            df_test = self.df[self.df['_period'] == period].copy()
            
            if len(df_test) == 0:
                continue

            # Nạp model cũ
            model.load_state_dict(prev_state)
            
            inc_loader, inc_weights = create_dataloader(
                df=df_train_inc, feature_columns=self.feature_columns,
                sequence_length=self.sequence_length, batch_size=cfg_inc.get('batch_size', 32),
                shuffle=True, num_workers=self.cfg['system']['num_workers']
            )

            if inc_loader:
                logger.info(f"  Học thêm 1 epoch trên tháng cũ {prev_period}...")
                model = self._train_model(
                    model=model, train_loader=inc_loader, class_weights=inc_weights,
                    lr=cfg_inc.get('lr', 0.0005), epochs=1, # BẮT BUỘC = 1
                    period_label=f"INC_{prev_period}"
                )

            # Dự đoán
            predictions, true_labels, pred_barriers, true_barriers = self._predict(model, df_test)
            prev_state = copy.deepcopy(model.state_dict())
            
            ckpt_path = os.path.join(self.checkpoint_dir, f"incremental_{period}.pt")
            torch.save(model.state_dict(), ckpt_path)
            
            results.append({
                'period': str(period),
                'strategy': 'incremental',
                'predictions': predictions,
                'labels': true_labels,
                'pred_barriers': pred_barriers,
                'true_barriers': true_barriers,
                'checkpoint': ckpt_path
            })
            
        return results

    # ================================================================ #
    #  CHẾ ĐỘ 1: EXPANDING WINDOW                                      #
    # ================================================================ #
    def _run_expanding(self) -> List[Dict]:
        exp_cfg = self.cfg['expanding']
        predict_periods = self.splitter.get_predict_periods(self.base_train_months)
        results = []
        for period in predict_periods:
            try:
                df_train, df_test = self.splitter.get_expanding_split(period, self.base_train_months)
            except ValueError:
                continue
            if len(df_test) == 0:
                continue
            train_loader, class_weights = create_dataloader(
                df_train, self.feature_columns, self.sequence_length, exp_cfg['batch_size'], True, self.cfg['system']['num_workers']
            )
            model = build_model(self.cfg, self.num_features).to(self.device)
            model = self._train_model(model, train_loader, class_weights, exp_cfg['lr'], exp_cfg['epochs'], str(period))
            predictions, true_labels, pred_barriers, true_barriers = self._predict(model, df_test)
            results.append({
                'period': str(period),
                'strategy': 'expanding',
                'predictions': predictions,
                'labels': true_labels,
                'pred_barriers': pred_barriers,
                'true_barriers': true_barriers
            })
        return results

    # ================================================================ #
    #  CHẾ ĐỘ 2: FINE-TUNING                                           #
    # ================================================================ #
    def _run_fine_tune(self) -> List[Dict]:
        ft_cfg = self.cfg['fine_tune']
        predict_periods = self.splitter.get_predict_periods(self.base_train_months)
        results = []
        
        base_periods = self.splitter.get_all_periods()[:self.base_train_months]
        df_base = self.df[self.df['_period'].isin(base_periods)].copy()
        base_loader, base_weights = create_dataloader(
            df_base, self.feature_columns, self.sequence_length, ft_cfg['batch_size'], True, self.cfg['system']['num_workers']
        )
        base_model = build_model(self.cfg, self.num_features).to(self.device)
        base_model = self._train_model(base_model, base_loader, base_weights, ft_cfg['lr_base'], ft_cfg['epochs_base'], "BASE")
        prev_model_state = copy.deepcopy(base_model.state_dict())

        for period in predict_periods:
            try:
                _, df_finetune, df_test = self.splitter.get_finetune_split(period, self.base_train_months, ft_cfg['fine_tune_months'])
            except ValueError:
                continue
            if len(df_test) == 0:
                continue
            
            model = build_model(self.cfg, self.num_features).to(self.device)
            model.load_state_dict(prev_model_state)
            
            ft_loader, ft_weights = create_dataloader(
                df_finetune, self.feature_columns, self.sequence_length, ft_cfg['batch_size'], True, self.cfg['system']['num_workers']
            )
            if ft_loader is not None:
                model = self._train_model(model, ft_loader, ft_weights, ft_cfg['lr_fine_tune'], ft_cfg['epochs_fine_tune'], str(period))
            
            predictions, true_labels, pred_barriers, true_barriers = self._predict(model, df_test)
            prev_model_state = copy.deepcopy(model.state_dict())
            results.append({
                'period': str(period),
                'strategy': 'fine_tune',
                'predictions': predictions,
                'labels': true_labels,
                'pred_barriers': pred_barriers,
                'true_barriers': true_barriers
            })
            
        return results

    # ================================================================ #
    #  CHẾ ĐỘ 3: ENSEMBLE (MÔ PHỎNG HUẤN LUYỆN SONG SONG)             #
    # ================================================================ #
    def _run_ensemble(self) -> List[Dict]:
        """
        Ensemble hai mô hình:
        - Model A: Huấn luyện kiểu Expanding (dài hạn, bắt xu hướng)
        - Model B: Huấn luyện kiểu Fine-tuning (ngắn hạn, thích ứng nhanh)
        Output probabilities là trung bình có trọng số của hai bên.
        """
        logger.info("[Ensemble] Đang tạo kết quả kết hợp đa mô hình...")
        results_exp = self._run_expanding()
        results_ft = self._run_fine_tune()
        
        w_long = self.cfg.get('ensemble', {}).get('long_term_weight', 0.5)
        w_short = self.cfg.get('ensemble', {}).get('short_term_weight', 0.5)
        
        results = []
        # Mapping kết quả theo từng period
        ft_dict = {res['period']: res for res in results_ft}
        
        for res_exp in results_exp:
            period = res_exp['period']
            if period not in ft_dict:
                continue
            res_ft = ft_dict[period]
            
            # Ở chế độ ensemble, chúng ta sử dụng predictions (logits) hoặc voting
            # Để đơn giản và chính xác, chúng ta vote theo trọng số trên predictions (ở đây res_exp['predictions'] là nhãn cứng)
            # Trong thực tế, ensemble sẽ lấy trung bình xác suất, ở đây tạm thời lấy kết quả kết hợp
            combined_preds = []
            for p_exp, p_ft in zip(res_exp['predictions'], res_ft['predictions']):
                # Nếu hai model đồng thuận → lấy nhãn đó, nếu không ưu tiên model xu hướng (A) hoặc fine-tune (B) tùy trọng số
                if p_exp == p_ft:
                    combined_preds.append(p_exp)
                else:
                    combined_preds.append(p_exp if w_long >= w_short else p_ft)
            
            # Kết hợp barrier predictions (lấy trung bình cộng)
            combined_barriers = []
            for b_exp, b_ft in zip(res_exp['pred_barriers'], res_ft['pred_barriers']):
                combined_barriers.append([
                    0.5 * (b_exp[0] + b_ft[0]),
                    0.5 * (b_exp[1] + b_ft[1])
                ])

            results.append({
                'period': period,
                'strategy': 'ensemble_multi_regime',
                'predictions': combined_preds,
                'labels': res_exp['labels'],
                'pred_barriers': combined_barriers,
                'true_barriers': res_exp['true_barriers']
            })
            
        return results

    # ================================================================ #
    #  PHƯƠNG THỨC HỖ TRỢ: Huấn luyện (Cập nhật Multi-Task Loss)       #
    # ================================================================ #
    def _train_model(
        self, model: MultiTaskTCNLSTM, train_loader, class_weights: torch.Tensor,
        lr: float, epochs: int, period_label: str = ""
    ) -> MultiTaskTCNLSTM:
        model.train()
        
        # Khởi tạo MULTI-TASK TRADING LOSS từ cấu hình
        criterion = MultiTaskTradingLoss.from_config(
            cfg=self.cfg,
            class_weights=class_weights.to(self.device)
        ).to(self.device)
        
        optimizer = Adam(model.parameters(), lr=lr)

        for epoch in range(epochs):
            total_loss, correct, total = 0.0, 0, 0
            total_dir_loss, total_bar_loss = 0.0, 0.0
            
            for batch_x, batch_y_dir, batch_y_bar in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y_dir = batch_y_dir.to(self.device)
                batch_y_bar = batch_y_bar.to(self.device)
                
                optimizer.zero_grad()
                output = model(batch_x)
                
                loss_dict = criterion(output, batch_y_dir, batch_y_bar)
                loss = loss_dict['total']
                
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item() * len(batch_y_dir)
                total_dir_loss += loss_dict['direction'].item() * len(batch_y_dir)
                total_bar_loss += loss_dict['barrier'].item() * len(batch_y_dir)
                
                preds = output['direction_logits'].argmax(dim=-1)
                correct += (preds == batch_y_dir).sum().item()
                total += len(batch_y_dir)

            avg_loss = total_loss / max(total, 1)
            avg_dir_loss = total_dir_loss / max(total, 1)
            avg_bar_loss = total_bar_loss / max(total, 1)
            accuracy = correct / max(total, 1) * 100
            
            if epochs == 1 or (epoch + 1) % max(1, epochs // 5) == 0:
                logger.info(
                    f"    [{period_label}] Epoch {epoch+1}/{epochs}: "
                    f"loss={avg_loss:.4f} (dir={avg_dir_loss:.4f}, bar={avg_bar_loss:.4f}), "
                    f"acc={accuracy:.2f}%"
                )

        model.eval()
        return model

    def _train_model_with_validation(
        self, model: MultiTaskTCNLSTM, train_loader, val_loader, class_weights: torch.Tensor,
        lr: float, epochs: int, patience: int
    ) -> MultiTaskTCNLSTM:
        """Huấn luyện tích hợp Early Stopping cho Full Train"""
        criterion = MultiTaskTradingLoss.from_config(
            cfg=self.cfg,
            class_weights=class_weights.to(self.device)
        ).to(self.device)
        
        optimizer = Adam(model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        best_val_loss = float('inf')
        best_model_state = None
        epochs_no_improve = 0
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for batch_x, batch_y_dir, batch_y_bar in train_loader:
                optimizer.zero_grad()
                output = model(batch_x.to(self.device))
                loss_dict = criterion(output, batch_y_dir.to(self.device), batch_y_bar.to(self.device))
                loss = loss_dict['total']
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(batch_y_dir)
                
            train_loss /= len(train_loader.dataset)
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y_dir, batch_y_bar in val_loader:
                    output = model(batch_x.to(self.device))
                    loss_dict = criterion(output, batch_y_dir.to(self.device), batch_y_bar.to(self.device))
                    val_loss += loss_dict['total'].item() * len(batch_y_dir)
            val_loss /= len(val_loader.dataset)
            
            scheduler.step(val_loss)
            
            logger.info(f"    Epoch {epoch+1}/{epochs}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f}")
            
            # Early Stopping Logic
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info(f"    [Early Stopping] Dừng ở Epoch {epoch+1}. Phục hồi Best Weights.")
                    break
                    
        if best_model_state:
            model.load_state_dict(best_model_state)
            
        return model

    # ================================================================ #
    #  PHƯƠNG THỨC HỖ TRỢ: Dự đoán & Đánh giá (Metrics)                #
    # ================================================================ #
    def _predict(
        self, model: MultiTaskTCNLSTM, df_test: pd.DataFrame
    ) -> Tuple[List[int], List[int], List[List[float]], List[List[float]]]:
        """
        Dự đoán trên tập kiểm thử và tính toán các chỉ số đánh giá.
        """
        test_dataset = TradingDataset(df_test, self.feature_columns, self.sequence_length)
        if len(test_dataset) == 0:
            return [], [], [], []

        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=64, shuffle=False, num_workers=self.cfg['system']['num_workers']
        )
        
        predictions = []
        true_labels = []
        pred_barriers = []
        true_barriers = []

        model.eval()
        with torch.no_grad():
            for batch_x, batch_y_dir, batch_y_bar in test_loader:
                batch_x = batch_x.to(self.device)
                output = model(batch_x)
                
                # Direction predictions
                preds = output['direction_logits'].argmax(dim=-1).cpu().numpy()
                predictions.extend(preds.tolist())
                true_labels.extend(batch_y_dir.numpy().tolist())
                
                # Barrier predictions
                pred_bar = output['barrier_pred'].cpu().numpy()
                pred_barriers.extend(pred_bar.tolist())
                true_barriers.extend(batch_y_bar.numpy().tolist())

        self._log_metrics(predictions, true_labels, pred_barriers, true_barriers, df_test)
        return predictions, true_labels, pred_barriers, true_barriers

    # ================================================================ #
    #  PHƯƠNG THỨC HỖ TRỢ: In báo cáo đánh giá thống nhất              #
    # ================================================================ #
    def _log_metrics(
        self,
        predictions: list,
        true_labels: list,
        pred_barriers: list,
        true_barriers: list,
        df_test: pd.DataFrame,
    ) -> None:
        """
        In báo cáo đánh giá thống nhất cho mọi loại model.
        Gồm: Direction metrics (F1, Precision, Recall, CM) +
             Barrier metrics (MAE) + Trading metrics (Sharpe, Win Rate).
        """
        target_names = ['Hold (0)', 'Buy/Day (1)', 'Sell/Dinh (2)']

        # Direction metrics
        try:
            report = classification_report(
                true_labels, predictions, target_names=target_names, zero_division=0
            )
            cm = confusion_matrix(true_labels, predictions)
            logger.info("\n=== BAO CAO KET QUA DU DOAN DAO CHIEU (DIRECTION METRICS) ===")
            logger.info(f"\n{report}")
            logger.info("Confusion Matrix:")
            logger.info(f"\n{cm}")
            if cm.shape == (3, 3):
                logger.info(f"    -> Da bo lo {cm[1][0]} tin hieu BUY (False Negative).")
                logger.info(f"    -> Da bo lo {cm[2][0]} tin hieu SELL (False Negative).")
        except Exception as e:
            logger.warning(f"Khong the tao bao cao phan loai: {e}")

        # Barrier metrics
        try:
            if len(pred_barriers) > 0 and len(true_barriers) > 0:
                true_arr = np.array(true_barriers)
                pred_arr = np.array(pred_barriers)
                mae_up   = mean_absolute_error(true_arr[:, 0], pred_arr[:, 0])
                mae_down = mean_absolute_error(true_arr[:, 1], pred_arr[:, 1])
                logger.info("\n=== BAO CAO RAN CAN DONG (BARRIER REGRESSION METRICS) ===")
                logger.info(f"MAE Take Profit (alpha_up):   {mae_up * 100:.4f}%")
                logger.info(f"MAE Stop Loss (alpha_down):   {mae_down * 100:.4f}%")
                logger.info(f"Target TP mean: {true_arr[:, 0].mean() * 100:.4f}% | Pred TP mean: {pred_arr[:, 0].mean() * 100:.4f}%")
                logger.info(f"Target SL mean: {true_arr[:, 1].mean() * 100:.4f}% | Pred SL mean: {pred_arr[:, 1].mean() * 100:.4f}%")
        except Exception as e:
            logger.warning(f"Khong the tinh MAE barrier: {e}")

        # Trading metrics (Sharpe, Win Rate, Cum Return)
        try:
            if 'log_return' in df_test.columns and len(predictions) > 0:
                future_returns = df_test['log_return'].shift(-1).fillna(0).values
                pad_len = len(df_test) - len(predictions)
                valid_returns = future_returns[pad_len:] if pad_len >= 0 else future_returns

                strategy_returns = np.array([
                    ret if pred == 1 else (-ret if pred == 2 else 0.0)
                    for pred, ret in zip(predictions, valid_returns)
                ])

                cum_return = np.exp(np.sum(strategy_returns)) - 1
                mean_ret = np.mean(strategy_returns)
                std_ret  = np.std(strategy_returns)
                # Sharpe Ratio nam hoa (gia su 15m -> 35040 nen/nam)
                sharpe   = (mean_ret / std_ret * np.sqrt(35040)) if std_ret > 0 else 0
                n_action = np.sum(strategy_returns != 0)
                win_rate = np.sum(strategy_returns > 0) / (n_action + 1e-8)

                logger.info("\n=== BAO CAO HIEU QUA GIAO DICH (TRADING METRICS) ===")
                logger.info(f"Cum Return (Tich luy):    {cum_return * 100:.2f}%")
                logger.info(f"Win Rate (Actionable):    {win_rate * 100:.2f}%")
                logger.info(f"Sharpe Ratio (Annualized):{sharpe:.4f}")
                logger.info(f"So lenh action:           {int(n_action)} / {len(predictions)}")
        except Exception as e:
            logger.warning(f"Khong the tinh Trading Metrics: {e}")

        return predictions, true_labels, pred_barriers, true_barriers
