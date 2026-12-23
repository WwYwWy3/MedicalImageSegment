import argparse
import os

import numpy as np
import torch
import yaml
from tqdm import tqdm

from collector import collector
from utils.visualizer import visualizer


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description='Infer specified cases with a trained segmentation model')
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=os.path.join(ROOT_DIR, 'config/train_config.yaml'),
        help='Path to config yaml file',
    )
    parser.add_argument('--checkpoint', '-w', type=str, default=None, help='Path to model checkpoint (.pth)')
    parser.add_argument(
        '--cases', '-n',
        type=str,
        nargs='+',
        default=None,
        help='Case names to infer, e.g. --cases img0035 img0036',
    )
    parser.add_argument(
        '--split',
        type=str,
        default=None,
        help='Yaml file containing a list of case names to infer. Used when --cases is not provided',
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='validation',
        choices=['test', 'validation'],
        help='Dataset mode used to locate cases and default split',
    )
    parser.add_argument('--output-dir', '-o', type=str, default='predictions', help='Directory to save predictions')
    return parser.parse_args()


def get_case_list(args, dataset_cfg, base_workspace):
    if args.cases:
        cases = list(args.cases)
    elif args.split:
        split_path = args.split
        if not os.path.isabs(split_path):
            split_path = os.path.join(base_workspace, split_path)
        with open(split_path, 'r') as f:
            cases = yaml.safe_load(f) or []
    else:
        split_key = 'TEST' if args.mode == 'test' else 'VALIDATION'
        split_path = dataset_cfg.get('SPLIT', {}).get(split_key)
        if split_path is None:
            raise ValueError(f'No {split_key} split found in dataset config')
        if not os.path.isabs(split_path):
            split_path = os.path.join(base_workspace, split_path)
        with open(split_path, 'r') as f:
            cases = yaml.safe_load(f) or []
    deduped = []
    seen = set()
    for case in cases:
        case = str(case)
        if case not in seen:
            seen.add(case)
            deduped.append(case)
    if not deduped:
        raise ValueError('No cases to infer')
    return deduped


def main():
    args = parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(ROOT_DIR, config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    c = collector(config)
    dataset_cfg = c._get_dataset_config()
    cases = get_case_list(args, dataset_cfg, c.root)
    print(f'[infer] cases ({len(cases)}): {cases}')

    checkpoint_path = args.checkpoint or config.get('RESUME')
    if not checkpoint_path:
        raise ValueError('Please provide --checkpoint or set RESUME in config')
    checkpoint_path = c._resolve(checkpoint_path)

    c._create_model()
    c._load_checkpoint_into_model(checkpoint_path)
    model = c.model
    model.eval()
    evaluator = c._create_evaluator()
    loader = c._create_dataloader(mode=args.mode, splits=cases)

    data_format = config.get('DATA_FORMAT', '3D')
    device = next(model.parameters()).device
    output_dir = c._resolve(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    save_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(save_dir, exist_ok=True)

    dataset_cfg = c._get_dataset_config()
    label_colors = {
        int(key): value
        for key, value in (dataset_cfg.get('COLOR', {}) or {}).items()
    }

    cases_data = {cid: {'images': [], 'masks': [], 'preds': []} for cid in range(len(cases))}
    with torch.no_grad():
        for batch in tqdm(loader, desc='Infer'):
            data = batch['image'].to(device)
            gt = batch['mask']
            pred = model(data).argmax(dim=1).to(torch.uint8).cpu()
            case_ids = batch['case_id'].tolist()
            for b, case_id in enumerate(case_ids):
                case_id = int(case_id)
                image_np = batch['image'][b].detach().cpu().numpy()
                if image_np.ndim == 3:
                    image_np = image_np[0]
                mask_np = gt[b].detach().cpu().numpy()
                if mask_np.ndim == 3:
                    mask_np = mask_np[0]
                cases_data[case_id]['images'].append(image_np)
                cases_data[case_id]['masks'].append(mask_np)
                cases_data[case_id]['preds'].append(pred[b].numpy())

    for case_id, case_name in enumerate(cases):
        item = cases_data[case_id]
        if len(item['preds']) == 0:
            print(f'[infer] {case_name}: no slices found, skip')
            continue

        evaluator.clear()
        if data_format == '3D':
            evaluator.update(item['preds'], item['masks'])
        else:
            pred_tensor = torch.from_numpy(np.stack(item['preds'], axis=0))
            gt_tensor = torch.from_numpy(np.stack(item['masks'], axis=0))
            evaluator.update(pred_tensor, gt_tensor)
        metrics = evaluator.compute()
        print(f'\n[infer] Case {case_name} metrics:')
        print(evaluator.format_report(metrics))

        if len(item['preds']) > 1:
            pred_volume = np.stack(item['preds'], axis=-1)
            mask_volume = np.stack(item['masks'], axis=-1)
            image_volume = np.stack(item['images'], axis=-1)
        else:
            pred_volume = item['preds'][0]
            mask_volume = item['masks'][0]
            image_volume = item['images'][0]

        pred_path = os.path.join(output_dir, f'{case_name}.npy')
        np.save(pred_path, pred_volume.astype(np.uint8))
        print(
            f'[infer] {case_name}: slices={len(item["preds"])}, '
            f'pred_shape={pred_volume.shape}, saved={pred_path}'
        )

        vis = visualizer(
            image=image_volume,
            mask=mask_volume,
            pred=pred_volume,
            label_colors=label_colors,
            title=f'{c.model_name} - {case_name}',
        )
        vis_path = os.path.join(save_dir, f'{case_name}.png')
        vis_mode = '3d' if data_format == '3D' else '2d'
        vis.run(mode=vis_mode, show=False, save_path=vis_path)

    print(f'\n[infer] done, saved {len(cases)} predictions to {output_dir}')


if __name__ == '__main__':
    main()
