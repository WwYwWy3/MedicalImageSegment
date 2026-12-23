from collections import defaultdict
import inspect
import math
import os
import sys

from monai.metrics import DiceMetric, HausdorffDistanceMetric, MeanIoU, SurfaceDistanceMetric
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def calc_Dice(pred: torch.Tensor, gt: torch.Tensor, class_nums: int, have_channel: bool = True, include_background: bool = False, reduction: str = "mean"):
    dice_metric = DiceMetric(include_background=include_background, reduction=reduction)
    gt = transform_multi_to_onehot(gt, class_nums, have_channel)
    dice_metric(y_pred = pred, y = gt)
    result = dice_metric.aggregate()
    return result

def calc_IoU(pred: torch.Tensor, gt: torch.Tensor, class_nums: int, have_channel: bool = True, include_background: bool = False, reduction: str = "mean"):
    IoU_metric = MeanIoU(include_background=include_background, reduction=reduction)
    gt = transform_multi_to_onehot(gt, class_nums, have_channel)
    IoU_metric(y_pred = pred, y = gt)
    result = IoU_metric.aggregate()
    return result

def calc_HD95(pred: torch.Tensor,gt: torch.Tensor, class_nums: int, have_channel: bool = True, include_background: bool = False, spacing=None, reduction: str = "mean"):
    hd95_metric = HausdorffDistanceMetric(
        include_background=include_background,
        distance_metric="euclidean",
        percentile=95,
        directed=False,
        reduction=reduction
    )
    gt = transform_multi_to_onehot(gt, class_nums, have_channel)
    hd95_metric(y_pred=pred, y=gt, spacing=spacing)
    result = hd95_metric.aggregate()
    return result

def calc_ASD(pred: torch.Tensor, gt: torch.Tensor, class_nums: int, have_channel: bool = True, include_background: bool = False, spacing=None, reduction: str = "mean"):
    asd_metric = SurfaceDistanceMetric(
        include_background=include_background,
        distance_metric="euclidean",
        symmetric=True,
        reduction=reduction
    )
    gt = transform_multi_to_onehot(gt, class_nums, have_channel)
    asd_metric(y_pred=pred, y=gt, spacing=spacing)
    result = asd_metric.aggregate()
    return result

def transform_multi_to_onehot(gt: torch.Tensor, class_nums: int, have_channel: bool = False):
    # gt: [batch, 1, ...] or [batch, ...]，2D / 3D 
    if have_channel:
        gt_ = gt.squeeze(1).to(torch.long)
    else:
        gt_ = gt.to(torch.long)
    gt_onehot = F.one_hot(gt_, num_classes = class_nums).movedim(-1, 1).float() # [batch, class_nums, ...]
    return gt_onehot

class Evaluator:
    def __init__(
        self, 
        class_nums: int,
        include_background: bool,
        label_map: dict,
        metrics: dict,
        label_merged: dict
    ) -> None:
        """
            Initialize the evaluator.
            class_nums: number of classes
            include_background: whether to include the background class
            label_map: {'background': 0, 'tumor': 1, ...} or {0: 'background', 1: 'tumor', ...}
            metrics: {metric_name: callable}, e.g. {'Dice': calc_Dice, 'IoU': calc_IoU}
            label_merged: merged class groups, e.g. {'whole_tumor': [1, 2, 3]}
            Returns: None
        """
        self.class_nums = class_nums
        self.include_background = include_background
        self.label_map = label_map
        self.label_merged = label_merged or {}
        self._metric_funcs = metrics
        self.id_to_name = self._build_id_to_name(label_map)
        self.background_id = next((idx for idx, name in self.id_to_name.items() if str(name).lower() == 'background'), 0)
        self.metric_keys = self._build_metric_keys()
        self.metrics = {key: [] for key in self.metric_keys}
        self._preds = []
        self._gts = []
        self.appear = {}
        self.total_cases = 0
        self._last_results = {}

    def return_metrics(self) -> dict[str, list]:
        """
            Get the metric history.
            Returns: dict[str, list], {metric_key: list of metric values per epoch}
        """
        return self.metrics

    def return_appear(self) -> dict[str, int]:
        """
            Get the appearance count of each class and merged class in groundtruth for the current epoch.
            Returns: dict[str, int], {class_name / merged_name: number of cases containing it}
        """
        return self.appear

    def return_total_cases(self) -> int:
        """
            Get the total number of cases evaluated in the current epoch.
            Returns: int, total case count
        """
        return self.total_cases

    def load_metrics(self, history: dict[str, list]) -> None:
        """
            Load existing metric history, e.g. when resuming from a checkpoint.
            Returns: None
        """
        self.metrics = {key: list(history.get(key, [])) for key in self.metric_keys}

    def update(self, pred, gt) -> None:
        """
            Add a pair of prediction and groundtruth label maps.
            2D: pred / gt are label tensors or arrays of shape (B, H, W)
            3D: pred / gt are lists of (H, W) slices, converted to (1, H, W, D) internally
            Returns: None
        """
        pred = self._to_label_tensor(pred)
        gt = self._to_label_tensor(gt)
        if pred.shape != gt.shape:
            raise ValueError(f'pred shape {tuple(pred.shape)} != gt shape {tuple(gt.shape)}')
        self._preds.append(pred)
        self._gts.append(gt)

    def clear(self) -> None:
        """
            Clear cached predictions and groundtruth labels of the current epoch.
            Returns: None
        """
        self._preds.clear()
        self._gts.clear()
        self.appear = {}
        self.total_cases = 0
        self._last_results = {}

    def compute(self) -> dict[str, float]:
        """
            Compute per-class metrics, average metrics and merged-class metrics on the cached data,
            then append them to history.
            Returns: dict[str, float], {metric_key: metric value of the current epoch}; returns {} if cache is empty
        """
        if len(self._preds) == 0:
            return {}
        self._update_case_stats()
        groups = defaultdict(list)
        for pred, gt in zip(self._preds, self._gts):
            groups[pred.shape[1:]].append((pred, gt))
        batched_groups = []
        for group in groups.values():
            pred = torch.cat([p for p, _ in group], dim = 0)
            gt = torch.cat([g for _, g in group], dim = 0)
            batched_groups.append((pred, gt))

        results = {}
        for name, metric_fn in self._metric_funcs.items():
            class_sums, class_counts = self._per_class_stats(metric_fn, batched_groups)
            class_values = {}
            for cid in self._eval_class_ids():
                value = class_sums[cid] / class_counts[cid] if class_counts[cid] > 0 else float('nan')
                class_values[cid] = value
                results[f'{name}_{self.id_to_name.get(cid, cid)}'] = value

            valid_values = [value for value in class_values.values() if not math.isnan(value)]
            results[f'{name}_avg'] = sum(valid_values) / len(valid_values) if valid_values else float('nan')

            for merged_name, ids in self.label_merged.items():
                total, count = self._merged_stats(metric_fn, batched_groups, ids)
                results[f'{name}_{merged_name}'] = total / count if count > 0 else float('nan')

        for key, value in results.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
        self._last_results = results
        return results

    def format_report(self, metrics: dict[str, float] = None) -> str:
        """
            Format the current epoch metrics as a printed table including appearance counts and total cases.
            Returns: str, formatted report text
        """
        if metrics is None:
            metrics = self._last_results
        metric_names = list(self._metric_funcs.keys())
        headers = ['Class', 'appear'] + metric_names

        class_rows = []
        for cid in self._eval_class_ids():
            class_name = str(self.id_to_name.get(cid, cid))
            row = [class_name, str(self.appear.get(class_name, 0))]
            for name in metric_names:
                row.append(self._format_value(metrics.get(f'{name}_{class_name}', float('nan'))))
            class_rows.append(row)

        avg_row = ['avg', '']
        for name in metric_names:
            avg_row.append(self._format_value(metrics.get(f'{name}_avg', float('nan'))))

        merged_rows = []
        for merged_name in self.label_merged:
            row = [merged_name, str(self.appear.get(merged_name, 0))]
            for name in metric_names:
                row.append(self._format_value(metrics.get(f'{name}_{merged_name}', float('nan'))))
            merged_rows.append(row)

        all_rows = [headers] + class_rows + [avg_row] + merged_rows
        widths = [max(len(str(row[i])) for row in all_rows) for i in range(len(headers))]

        def format_row(row) -> str:
            return '    '.join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))

        lines = [format_row(headers)]
        lines.extend(format_row(row) for row in class_rows)
        lines.append(format_row(avg_row))
        if merged_rows:
            lines.append('merge:')
            lines.extend(format_row(row) for row in merged_rows)
        else:
            lines.append('merge:')
            lines.append('None')
        lines.append(f'total cases: {self.total_cases}')
        return '\n'.join(lines)

    def _update_case_stats(self) -> None:
        """
            Compute appearance count per class/merged class and total case count from cached groundtruth.
            Returns: None
        """
        self.appear = {}
        self.total_cases = 0
        class_keys = {cid: str(self.id_to_name.get(cid, cid)) for cid in self._eval_class_ids()}
        for key in class_keys.values():
            self.appear[key] = 0
        for merged_name in self.label_merged:
            self.appear[merged_name] = 0
        for gt in self._gts:
            self.total_cases += gt.shape[0]
            for cid, key in class_keys.items():
                present = (gt == cid).flatten(1).any(dim = 1)
                self.appear[key] += int(present.sum().item())
            for merged_name, ids in self.label_merged.items():
                ids_tensor = torch.tensor(list(ids), dtype = gt.dtype)
                present = torch.isin(gt, ids_tensor).flatten(1).any(dim = 1)
                self.appear[merged_name] += int(present.sum().item())

    @staticmethod
    def _format_value(value: float) -> str:
        """
            Format a metric value for report output.
            Returns: str, formatted metric value
        """
        if isinstance(value, float) and math.isnan(value):
            return 'nan'
        return f'{value:.4f}'

    def _per_class_stats(self, metric_fn, batched_groups) -> tuple[dict, dict]:
        """
            Compute accumulated sum and count of metric values for each class.
            Returns: tuple(dict, dict), (class_id -> sum of finite values, class_id -> count of finite values)
        """
        sums = defaultdict(float)
        counts = defaultdict(int)
        class_ids = self._eval_class_ids()
        params = inspect.signature(metric_fn).parameters
        for pred, gt in batched_groups:
            if 'reduction' in params:
                pred_onehot = transform_multi_to_onehot(pred, self.class_nums, have_channel = False)
                mat = self._call_metric(metric_fn, pred_onehot, gt, reduction = 'none')
                mat = mat.detach().cpu().float()
                if mat.ndim == 1:
                    mat = mat.unsqueeze(1)
                for j, cid in enumerate(class_ids):
                    if j >= mat.shape[1]:
                        break
                    vals = mat[:, j]
                    valid = torch.isfinite(vals)
                    sums[cid] += vals[valid].sum().item()
                    counts[cid] += int(valid.sum().item())
            else:
                for cid in class_ids:
                    pred_bin, gt_bin = self._binarize(pred, gt, [cid])
                    pred_bin_onehot = transform_multi_to_onehot(pred_bin, 2, have_channel = False)
                    value = self._call_metric(metric_fn, pred_bin_onehot, gt_bin, class_nums = 2, include_background = False)
                    value = float(value.item() if isinstance(value, torch.Tensor) else value)
                    if not math.isnan(value):
                        sums[cid] += value * pred.shape[0]
                        counts[cid] += pred.shape[0]
        return sums, counts

    def _merged_stats(self, metric_fn, batched_groups, ids) -> tuple[float, int]:
        """
            Compute accumulated sum and count of metric values for a merged class group.
            Returns: tuple(float, int), (sum of finite values, count of finite values)
        """
        total = 0.0
        count = 0
        params = inspect.signature(metric_fn).parameters
        for pred, gt in batched_groups:
            pred_bin, gt_bin = self._binarize(pred, gt, ids)
            pred_bin_onehot = transform_multi_to_onehot(pred_bin, 2, have_channel = False)
            if 'reduction' in params:
                mat = self._call_metric(metric_fn, pred_bin_onehot, gt_bin, class_nums = 2, include_background = False, reduction = 'none')
                mat = mat.detach().cpu().float()
                if mat.ndim == 1:
                    mat = mat.unsqueeze(1)
                vals = mat[:, 0]
                valid = torch.isfinite(vals)
                total += vals[valid].sum().item()
                count += int(valid.sum().item())
            else:
                value = self._call_metric(metric_fn, pred_bin_onehot, gt_bin, class_nums = 2, include_background = False)
                value = float(value.item() if isinstance(value, torch.Tensor) else value)
                if not math.isnan(value):
                    total += value * pred.shape[0]
                    count += pred.shape[0]
        return total, count

    def _call_metric(self, metric_fn, pred_onehot, gt, class_nums=None, include_background=None, reduction=None):
        """
            Call a metric function with arguments filtered by its signature.
            Returns: torch.Tensor or float, raw metric output
        """
        kwargs = self._metric_kwargs(metric_fn, class_nums, include_background, reduction)
        return metric_fn(pred_onehot, gt, **kwargs)

    def _metric_kwargs(self, metric_fn, class_nums=None, include_background=None, reduction=None) -> dict:
        """
            Filter arguments supported by the metric function signature.
            Returns: dict, supported subset of class_nums / include_background / have_channel / reduction
        """
        params = inspect.signature(metric_fn).parameters
        kwargs = {}
        if 'class_nums' in params:
            kwargs['class_nums'] = self.class_nums if class_nums is None else class_nums
        if 'include_background' in params:
            kwargs['include_background'] = self.include_background if include_background is None else include_background
        if 'have_channel' in params:
            kwargs['have_channel'] = False
        if reduction is not None and 'reduction' in params:
            kwargs['reduction'] = reduction
        return kwargs

    def _eval_class_ids(self) -> list[int]:
        """
            Get class ids to be evaluated.
            Returns: list[int], all class ids if include_background else foreground class ids
        """
        if self.include_background:
            return list(range(self.class_nums))
        return [cid for cid in range(self.class_nums) if cid != self.background_id]

    def _build_metric_keys(self) -> list[str]:
        """
            Build all flattened metric history keys: avg, per-class and merged-class.
            Returns: list[str], metric history keys
        """
        keys = []
        for name in self._metric_funcs:
            keys.append(f'{name}_avg')
            for cid in self._eval_class_ids():
                keys.append(f'{name}_{self.id_to_name.get(cid, cid)}')
            for merged_name in self.label_merged:
                keys.append(f'{name}_{merged_name}')
        return keys

    @staticmethod
    def _build_id_to_name(label_map: dict) -> dict:
        """
            Build {class_id: class_name} mapping from either {name: id} or {id: name}.
            Returns: dict, {class_id: class_name}
        """
        if not label_map:
            return {}
        if all(isinstance(key, str) and not key.lstrip('-').isdigit() for key in label_map.keys()):
            return {int(value): key for key, value in label_map.items()}
        return {int(key): str(value) for key, value in label_map.items()}

    @staticmethod
    def _binarize(pred: torch.Tensor, gt: torch.Tensor, ids) -> tuple[torch.Tensor, torch.Tensor]:
        """
            Convert multi-class labels to binary foreground masks for the given class ids.
            Returns: tuple(torch.Tensor, torch.Tensor), (binary pred, binary gt)
        """
        gt_bin = torch.isin(gt, torch.tensor(list(ids), dtype = gt.dtype)).to(torch.uint8)
        pred_bin = torch.isin(pred, torch.tensor(list(ids), dtype = pred.dtype)).to(torch.uint8)
        return pred_bin, gt_bin

    @staticmethod
    def _to_label_tensor(data) -> torch.Tensor:
        """
            Convert input to a CPU label tensor; a 3D slice list is stacked along the last dim to (1, H, W, D).
            Returns: torch.Tensor, CPU label tensor (integer types are converted to uint8)
        """
        if isinstance(data, (list, tuple)):
            data = torch.stack([torch.as_tensor(d) for d in data], dim = -1).unsqueeze(0)
        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(np.ascontiguousarray(data))
        else:
            tensor = data.detach()
        tensor = tensor.to('cpu')
        if not tensor.is_floating_point():
            tensor = tensor.to(torch.uint8)
        return tensor
