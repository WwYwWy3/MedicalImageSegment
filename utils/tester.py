import os
import sys
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluator import Evaluator

class Tester:
    def __init__(
        self,
        model: Tuple[nn.Module, str],
        dataset_type: str,
        testloader: DataLoader,
        evaluator: Evaluator,
        resume_from: str = None
    ):
        self.MODEL, self.MODEL_NAME = model
        self.DS_TYPE = dataset_type
        self.TLOADER = testloader
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.EVALUATOR = evaluator
        self.MODEL.to(self.DEVICE)
        self.resume(resume_from)

    @torch.no_grad()
    def test(self):
        self.MODEL.eval()
        self.EVALUATOR.clear()
        progress_bar = tqdm(self.TLOADER, desc = f'Testing: {self.MODEL_NAME}')
        if self.DS_TYPE == '3D':
            cur_case = {
                'pred': [],
                'gt': [],
                'case id': None
            }
            for batch in progress_bar:
                data, gt = batch['image'].to(self.DEVICE), batch['mask'].to(self.DEVICE)
                pred = self.MODEL(data)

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
                pred = self.MODEL(data)
                self.EVALUATOR.update(pred.argmax(dim = 1).to(torch.uint8), gt)
        metrics = self.EVALUATOR.compute()
        print(self.EVALUATOR.format_report(metrics))
        return metrics

    def resume(self, ckp_path):
        if not ckp_path:
            return
        checkpoint = torch.load(ckp_path, map_location = self.DEVICE)
        self.MODEL.load_state_dict(checkpoint['model_state_dict'])
