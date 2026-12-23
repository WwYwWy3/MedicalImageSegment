import json
import math
import os
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluator import Evaluator
from .visualizer import visualizer

class Trainer:
    def __init__(
        self, 
        model: Tuple[nn.Module, str], 
        criterion: nn.Module, 
        optimizer: optim.Optimizer, 
        lr_scheduler: lr_scheduler.LRScheduler, 
        dataset_type: str,
        trainloader: DataLoader, 
        valloader: DataLoader, 
        save_dir: str, 
        evaluator: Evaluator,
        resume_from: str,
        label_colors: dict = None
    ):
        self.MODEL, self.MODEL_NAME = model
        self.CRITERION = criterion  
        self.OPTIMIZER = optimizer
        self.LR_SCHEDULER = lr_scheduler
        self.DS_TYPE = dataset_type
        self.TLOADER = trainloader
        self.VLOADER = valloader
        self.SAVE_DIR = save_dir
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.EVALUATOR = evaluator
        self.LABEL_COLORS = label_colors or {}
        self.MODEL.to(self.DEVICE)

        self.HISTORY = {
            'train loss': [],
            'validate loss': [],
            'metrics': evaluator.return_metrics(), # dict of {metrics: list}
            'best_metrics': {}
        }
        self.BEST_SCORE = None
        self.BEST_METRIC = None
        self.resume(resume_from)

    def train(self, epochs, eval_freq, save_ckp_freq):
        for epoch_idx in range(1, epochs + 1, 1):
            epoch_loss = self.train_one_epoch(epoch_idx)
            self.HISTORY['train loss'].append(epoch_loss)
            print(f'Epoch {epoch_idx}/{epochs}, loss: {epoch_loss:.4f}')

            if eval_freq > 0 and epoch_idx % eval_freq == 0:
                epoch_val_loss, metrics = self.validate(epoch_idx)
                self.HISTORY['validate loss'].append(epoch_val_loss)
                print(f'Epoch {epoch_idx}/{epochs}, validate loss: {epoch_val_loss:.4f}')
                print(self.EVALUATOR.format_report(metrics))
                self.update_best(epoch_idx, metrics)

            if save_ckp_freq > 0 and epoch_idx % save_ckp_freq == 0:
                self.save_checkpoint(epoch_idx)

        log_path = self.save_logs()
        print(f'Training logs saved to {log_path}')
        

    def train_one_epoch(self, epoch_idx):
        self.MODEL.train()
        epoch_loss = 0.0

        progress_bar = tqdm(self.TLOADER, desc = f'Epoch: {epoch_idx}')
        for batch in progress_bar:
            data, gt = batch['image'].to(self.DEVICE), batch['mask'].to(self.DEVICE)

            pred = self.MODEL(data)
            loss = self.CRITERION(pred, gt)

            self.OPTIMIZER.zero_grad()
            loss.backward()
            self.OPTIMIZER.step()
            self.LR_SCHEDULER.step()

            epoch_loss += loss.item()

        return epoch_loss / max(len(self.TLOADER), 1)

    def _get_eval_model(self):
        self.MODEL.eval()
        return self.MODEL

    @torch.no_grad()
    def validate(self, epoch_idx):
        # TODO: 注意 BraTS 和 BTCV 等3D数据集要按照完整的 case 来计算指标  
        eval_model = self._get_eval_model()
        self.EVALUATOR.clear()
        epoch_val_loss = 0.0
        progress_bar = tqdm(self.VLOADER, desc = f'Epoch: {epoch_idx}')
        if self.DS_TYPE == '3D':
            cur_case = {
                'pred': [],
                'gt': [],
                'case id': None
            }
            for batch in progress_bar:
                data, gt = batch['image'].to(self.DEVICE), batch['mask'].to(self.DEVICE)
                pred = eval_model(data)
                loss = self.CRITERION(pred, gt)
                epoch_val_loss += loss.item()

                pred_labels = pred.argmax(dim = 1).to(torch.uint8)
                case_ids = batch['case_id'].tolist()
                for b, case_id in enumerate(case_ids):
                    if cur_case['case id'] is None:
                        cur_case['case id'] = case_id
                    elif case_id != cur_case['case id']:
                        self.EVALUATOR.update(cur_case['pred'], cur_case['gt'])
                        cur_case['pred'].clear()
                        cur_case['gt'].clear()
                        cur_case['case id'] = case_id
                    cur_case['pred'].append(pred_labels[b])
                    cur_case['gt'].append(gt[b])
            if len(cur_case['pred']) > 0:
                self.EVALUATOR.update(cur_case['pred'], cur_case['gt'])
        else:
            for batch in progress_bar:
                data, gt = batch['image'].to(self.DEVICE), batch['mask'].to(self.DEVICE)
                pred = eval_model(data)
                loss = self.CRITERION(pred, gt)
                epoch_val_loss += loss.item()
                self.EVALUATOR.update(pred.argmax(dim = 1).to(torch.uint8), gt)
        metrics = self.EVALUATOR.compute()
        return epoch_val_loss / max(len(self.VLOADER), 1), metrics

    def _select_primary_metric(self, metrics):
        if not metrics:
            return None, None, True
        avg_keys = [key for key in metrics if key.endswith('_avg')]
        if 'Dice_avg' in metrics:
            metric_key = 'Dice_avg'
        elif avg_keys:
            metric_key = avg_keys[0]
        else:
            metric_key = next(iter(metrics.keys()))
        value = metrics.get(metric_key)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return metric_key, None, True
        lower_is_better = any(
            token in metric_key.lower()
            for token in ('hd95', 'asd', 'loss', 'mae', 'mse')
        )
        return metric_key, value, not lower_is_better

    def update_best(self, epoch_idx, metrics):
        metric_key, score, higher_is_better = self._select_primary_metric(metrics)
        if score is None or not math.isfinite(score):
            return False
        if self.BEST_SCORE is None:
            is_best = True
        elif higher_is_better:
            is_best = score > self.BEST_SCORE
        else:
            is_best = score < self.BEST_SCORE
        if not is_best:
            return False

        self.BEST_SCORE = score
        self.BEST_METRIC = metric_key
        self.HISTORY['best_metrics'] = {
            'epoch': epoch_idx,
            'metric': metric_key,
            'score': score,
            **metrics,
        }
        self.save_checkpoint(epoch_idx, filename='best.pth', visualize=False)
        print(
            f'Epoch {epoch_idx}: new best {metric_key}={score:.4f}, '
            f'saved best checkpoint to {os.path.join(self.SAVE_DIR, "best.pth")}'
        )
        return True

    def save_logs(self, filename='logs.json'):
        os.makedirs(self.SAVE_DIR, exist_ok = True)
        log_path = os.path.join(self.SAVE_DIR, filename)
        with open(log_path, 'w', encoding = 'utf-8') as f:
            json.dump(self.HISTORY, f, indent = 4, ensure_ascii = False)
        return log_path

    @torch.no_grad()
    def visualize_first_case(self, epoch_idx, save_dir=None):
        if self.VLOADER is None:
            return None
        eval_model = self._get_eval_model()
        vis_dir = os.path.join(save_dir or self.SAVE_DIR, 'visualize')
        os.makedirs(vis_dir, exist_ok = True)

        if self.DS_TYPE == '3D':
            images, masks, preds = [], [], []
            first_case_id = None
            stop = False
            for batch in self.VLOADER:
                case_ids = batch['case_id'].tolist()
                data = batch['image'].to(self.DEVICE)
                pred_labels = eval_model(data).argmax(dim = 1).to(torch.uint8)
                for b, case_id in enumerate(case_ids):
                    if first_case_id is None:
                        first_case_id = case_id
                    elif case_id != first_case_id:
                        stop = True
                        break
                    image = batch['image'][b]
                    if image.dim() == 3:
                        image = image[0]
                    mask = batch['mask'][b]
                    if mask.dim() == 3:
                        mask = mask[0]
                    images.append(image.cpu())
                    masks.append(mask.cpu())
                    preds.append(pred_labels[b].cpu())
                if stop:
                    break
            if len(images) == 0:
                return None
            vol_image = torch.stack(images, dim = -1).numpy()
            vol_mask = torch.stack(masks, dim = -1).numpy()
            vol_pred = torch.stack(preds, dim = -1).numpy()
            save_path = os.path.join(
                vis_dir, f'epoch_{epoch_idx}_case_{str(first_case_id).replace("/", "_")}.png'
            )
            vis = visualizer(
                image=vol_image,
                mask=vol_mask,
                pred=vol_pred,
                label_colors=self.LABEL_COLORS,
                title=f'{self.MODEL_NAME} epoch {epoch_idx} case {first_case_id}',
            )
            return vis.run(mode='3d', show=False, save_path=save_path)
        else:
            first_batch = None
            for batch in self.VLOADER:
                first_batch = batch
                break
            if first_batch is None:
                return None
            data = first_batch['image'].to(self.DEVICE)
            pred_labels = eval_model(data).argmax(dim = 1).to(torch.uint8)
            case_id = first_batch['case_id'][0]
            if isinstance(case_id, torch.Tensor):
                case_id = case_id.item()
            image = first_batch['image'][0]
            mask = first_batch['mask'][0]
            pred = pred_labels[0].cpu()
            save_path = os.path.join(
                vis_dir, f'epoch_{epoch_idx}_case_{str(case_id).replace("/", "_")}.png'
            )
            vis = visualizer(
                image=image,
                mask=mask,
                pred=pred,
                label_colors=self.LABEL_COLORS,
                title=f'{self.MODEL_NAME} epoch {epoch_idx} case {case_id}',
            )
            return vis.run(mode='2d', show=False, save_path=save_path)

    def save_checkpoint(self, epoch_idx, filename=None, visualize=True):
        os.makedirs(self.SAVE_DIR, exist_ok = True)
        if filename == 'best.pth':
            checkpoint_dir = self.SAVE_DIR
            checkpoint_path = os.path.join(checkpoint_dir, 'best.pth')
        else:
            checkpoint_dir = os.path.join(self.SAVE_DIR, f'checkpoint_{epoch_idx}')
            os.makedirs(checkpoint_dir, exist_ok = True)
            checkpoint_path = os.path.join(checkpoint_dir, filename or 'model.pth')
        torch.save({
                'model_name': self.MODEL_NAME,
                'epoch': epoch_idx,
                'model_state_dict': self.MODEL.state_dict(),
                'optimizer_state_dict': self.OPTIMIZER.state_dict(),
                'lr_scheduler_state_dict': self.LR_SCHEDULER.state_dict(),
                'history': self.HISTORY},
            checkpoint_path
        )
        if visualize:
            self.visualize_first_case(epoch_idx, save_dir=checkpoint_dir)

    def resume(self, ckp_path):
        if not ckp_path:
            return
        checkpoint = torch.load(ckp_path, map_location = self.DEVICE)
        self.MODEL.load_state_dict(checkpoint['model_state_dict'])
        self.OPTIMIZER.load_state_dict(checkpoint['optimizer_state_dict'])
        self.LR_SCHEDULER.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        self.HISTORY = checkpoint['history']

        if 'metrics' not in self.HISTORY and 'matrics' in self.HISTORY:
            self.HISTORY['metrics'] = self.HISTORY.pop('matrics')
        self.HISTORY.setdefault('train loss', [])
        self.HISTORY.setdefault('validate loss', [])
        self.HISTORY.setdefault('best_metrics', {})
        best_metrics = self.HISTORY.get('best_metrics')

        if isinstance(best_metrics, dict):
            self.BEST_SCORE = best_metrics.get('score')
            self.BEST_METRIC = best_metrics.get('metric')
        self.EVALUATOR.load_metrics(self.HISTORY.get('metrics', {}))
        self.HISTORY['metrics'] = self.EVALUATOR.return_metrics()
