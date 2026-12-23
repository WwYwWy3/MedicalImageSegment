import os

import torch

from models import create_baseline_segmentation, LossFunction_segmentation
from utils import (
    Trainer,
    Tester,
    Evaluator,
    create_optimizer,
    create_lr_scheduler,
    calc_ASD,
    calc_Dice,
    calc_IoU,
    calc_HD95,
)
from utils.visualizer import visualizer
from dataloader import create_dataloader


METRIC_MAPPING = {
    'dice': calc_Dice,
    'iou': calc_IoU,
    'hd95': calc_HD95,
    'asd': calc_ASD,
}

CLASS_PARAM_KEYS = ('class_nums', 'num_classes', 'n_classes', 'out_channels')


def yaml2dict(yaml_file) -> dict:
    import yaml
    with open(yaml_file, 'r') as f:
        return yaml.safe_load(f)


class collector:
    def __init__(self, config=None):
        self.config = config or {}
        self.root = self.config.get('BASE_WORKSPACE', os.getcwd())
        self.model = None
        self.model_name = None
        self.evaluator = None
        self.criterion = None
        self.dataset_config = None

    def _resolve(self, path):
        if path is None:
            return None
        if os.path.isabs(path):
            return path
        return os.path.join(self.root, path)

    def _load_yaml(self, path):
        return yaml2dict(self._resolve(path))

    def _get_dataset_config(self):
        if self.dataset_config is None:
            dataset_cfg = self._load_yaml(self.config['DATASET']['CONFIG'])
            self.dataset_config = dataset_cfg.get('DATASET', dataset_cfg)
        return self.dataset_config

    @staticmethod
    def _get_class_nums(dataset_cfg):
        label_map = dataset_cfg.get('LABEL', {}) or {}
        if label_map:
            return max(int(key) for key in label_map.keys()) + 1
        return int(dataset_cfg.get('CLASSNUMS', 1))

    @staticmethod
    def _prepare_augment(augment_params, mode):
        if isinstance(augment_params, dict):
            augment_params = [{name: params} for name, params in augment_params.items()]
        augment_params = augment_params or []
        if mode == 'train':
            return augment_params
        prepared = []
        for item in augment_params:
            augment_name, params = next(iter(item.items()))
            params = dict(params or {})
            if augment_name in ('Resize', 'ToTensorV2'):
                params['p'] = params.get('p', 1.0)
            elif augment_name == 'Normlized':
                params['p'] = params.get('p', 0.0)
            else:
                params['p'] = 0.0
            prepared.append({augment_name: params})
        return prepared

    def _create_model(self, model_name=None):
        model_name = (model_name or self.config['MODEL']).lower()
        model_config_path = self.config.get('MODEL_CONFIG', 'config/model.yaml')
        all_model_params = self._load_yaml(model_config_path) or {}
        if model_name not in all_model_params:
            raise ValueError(f'Unknown model name: {model_name}')
        params = dict(all_model_params[model_name] or {})

        dataset_cfg = self._get_dataset_config()
        class_nums = self._get_class_nums(dataset_cfg)
        for key in CLASS_PARAM_KEYS:
            if key in params:
                params[key] = class_nums
        if dataset_cfg.get('IN_CHANNELS') is not None:
            for key in ('in_ch', 'input_channel', 'input_channels', 'in_channels'):
                if key in params:
                    params[key] = int(dataset_cfg['IN_CHANNELS'])

        model = create_baseline_segmentation(model_name, params)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)
        self.model = model
        self.model_name = model_name
        num_params = sum(p.numel() for p in model.parameters())
        print(
            f'[collector] Model created: name={model_name}, class={type(model).__name__}, '
            f'device={device}, params={num_params}'
        )
        return model

    def _create_dataloader(self, mode='train', splits=None):
        dataset_cfg = self._get_dataset_config()
        dataset_name = self.config['DATASET']['NAME']
        task = self.config.get('TASK', 'segmentation')
        data_format = self.config.get('DATA_FORMAT', '3D')
        image_root = self.config['DATASET'].get('ROOT')
        if image_root is None:
            raise ValueError('DATASET.ROOT is required in config')
        image_root = self._resolve(image_root)

        if splits is None:
            split_key = {'train': 'TRAIN', 'validation': 'VALIDATION', 'val': 'VALIDATION', 'test': 'TEST'}[mode]
            split_path = dataset_cfg.get('SPLIT', {}).get(split_key)
            if split_path is None:
                raise ValueError(f'Missing split path for mode: {mode}')
            splits = self._load_yaml(split_path) or []

        augment_path = self.config['DATASET'].get('AUGMENT')
        if augment_path is None:
            raise ValueError('DATASET.AUGMENT is required in config')
        augment_params = self._load_yaml(augment_path)
        augment_params = self._prepare_augment(augment_params, mode)

        if mode == 'train':
            batch_size = int(self.config['DATASET'].get('TRAIN_BATCH_SIZE', 8))
        else:
            batch_size = int(self.config['DATASET'].get('EVAL_BATCH_SIZE', 16))
        num_workers = int(self.config['DATASET'].get('NUM_WORKERS', 4))

        loader, dataset = create_dataloader(
            task=task,
            dataset_name=dataset_name,
            data_format=data_format,
            image_root=image_root,
            mode=mode,
            splits=splits,
            augment_config=augment_params,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        print(
            f'[collector] Dataloader created: mode={mode}, dataset={dataset_name}, '
            f'format={data_format}, samples={len(dataset)}, '
            f'batch_size={loader.batch_size}, num_workers={num_workers}'
        )
        return loader

    def _create_criterion(self):
        dataset_cfg = self._get_dataset_config()
        class_nums = self._get_class_nums(dataset_cfg)
        loss_cfg = self.config.get('LOSS', {}) or {}
        criterion = LossFunction_segmentation(
            w_dice=float(loss_cfg.get('W_DICE', 0.5)),
            w_ce=float(loss_cfg.get('W_CE', 1.0)),
            class_nums=class_nums,
            gt_have_channel=bool(loss_cfg.get('GT_HAVE_CHANNEL', False)),
        )
        self.criterion = criterion
        print(
            f'[collector] Criterion created: class={type(criterion).__name__}, '
            f'w_dice={criterion.w_dice}, w_ce={criterion.w_ce}, '
            f'class_nums={criterion.class_nums}, gt_have_channel={criterion.gt_have_ch}'
        )
        return criterion

    def _create_evaluator(self):
        dataset_cfg = self._get_dataset_config()
        eval_cfg = self.config.get('EVALUATION', {}) or {}
        metric_names = eval_cfg.get('METRICS', ['Dice', 'IoU'])
        if isinstance(metric_names, str):
            metric_names = [metric_names]
        metrics = {}
        for name in metric_names:
            fn = METRIC_MAPPING.get(str(name).lower())
            if fn is None:
                raise ValueError(f'Unsupported metric: {name}')
            metrics[str(name)] = fn
        evaluator = Evaluator(
            class_nums=self._get_class_nums(dataset_cfg),
            include_background=bool(eval_cfg.get('INCLUDE_BACKGROUND', False)),
            label_map=dataset_cfg.get('LABEL', {}),
            metrics=metrics,
            label_merged=dataset_cfg.get('MERGE', {}) or {},
        )
        self.evaluator = evaluator
        print(
            f'[collector] Evaluator created: classes={evaluator.class_nums}, '
            f'metrics={list(metrics.keys())}, include_background={evaluator.include_background}, '
            f'merged={list(evaluator.label_merged.keys())}'
        )
        return evaluator

    def _create_optimizer_lr_scheduler(self):
        if self.model is None:
            raise RuntimeError('Model must be created before optimizer')
        optimizer_cfg = self.config.get('OPTIMIZER', {}) or {}
        optimizer_name = str(optimizer_cfg.get('NAME', 'adam')).lower()
        optimizer_params = dict(optimizer_cfg.get('PARAMS', {}) or {})
        optimizer_params['params'] = self.model.parameters()
        optimizer = create_optimizer(optimizer_name, optimizer_params)
        print(
            f'[collector] Optimizer created: name={optimizer_name}, '
            f'class={type(optimizer).__name__}, '
            f'params={ {k: v for k, v in optimizer_params.items() if k != "params"} }'
        )

        scheduler_cfg = self.config.get('LR_SCHEDULER', {}) or {}
        scheduler_name = str(scheduler_cfg.get('NAME', 'cosineannealinglr')).lower()
        scheduler_params = dict(scheduler_cfg.get('PARAMS', {}) or {})
        if scheduler_name == 'cosineannealinglr' and 'T_max' not in scheduler_params:
            scheduler_params['T_max'] = int(self.config.get('EPOCH', {}).get('TOTAL_EPOCHS', 1))
        if scheduler_name == 'steplr' and 'step_size' not in scheduler_params:
            scheduler_params['step_size'] = 1
        scheduler = create_lr_scheduler(optimizer, scheduler_name, scheduler_params)
        print(
            f'[collector] LR scheduler created: name={scheduler_name}, '
            f'class={type(scheduler).__name__}, params={scheduler_params}'
        )
        return optimizer, scheduler

    def _load_checkpoint_into_model(self, checkpoint_path):
        if not checkpoint_path:
            return
        checkpoint = torch.load(self._resolve(checkpoint_path), map_location='cpu')
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('model_state_dict', checkpoint)
        else:
            state_dict = checkpoint
        state_dict = {
            key.replace('module.', '', 1): value
            for key, value in state_dict.items()
        }
        state_dict = {
            key[len('model.'):] if key.startswith('model.') else key: value
            for key, value in state_dict.items()
        }
        self.model.load_state_dict(state_dict, strict=False)

    def _visualize(self):
        vis_cfg = self.config.get('VISUALIZE', {}) or {}
        mode = vis_cfg.get('MODE', 'validation')
        if mode == 'val':
            mode = 'validation'
        loader = self._create_dataloader(mode)
        batch = next(iter(loader))
        image = batch['image'][0]
        mask = batch['mask'][0]

        self._create_model()
        checkpoint_path = vis_cfg.get('CHECKPOINT', self.config.get('RESUME'))
        pred = None
        if checkpoint_path:
            self._load_checkpoint_into_model(checkpoint_path)
            self.model.eval()
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            with torch.no_grad():
                logits = self.model(batch['image'].to(device))
                pred = logits.argmax(dim=1)[0].cpu()

        dataset_cfg = self._get_dataset_config()
        label_colors = dataset_cfg.get('COLOR', {}) or {}
        label_colors = {int(key): value for key, value in label_colors.items()}
        vis = visualizer(
            image=image,
            mask=mask,
            pred=pred,
            label_colors=label_colors,
            title=f"{self.model_name} - {self.config['DATASET']['NAME']}",
        )
        print(
            f'[collector] Visualizer created: class={type(vis).__name__}, '
            f'image_shape={tuple(image.shape)}, mask_shape={tuple(mask.shape)}, '
            f'has_pred={pred is not None}'
        )
        return vis.run(
            mode=vis_cfg.get('DIM', '2d'),
            show=bool(vis_cfg.get('SHOW', True)),
            save_path=self._resolve(vis_cfg.get('SAVE_PATH')),
            axis=int(vis_cfg.get('AXIS', -1)),
        )

    def __call__(self, config=None):
        if config is not None:
            self.config = config
        if not self.config:
            raise ValueError('Config is required to run collector')
        self.root = self.config.get('BASE_WORKSPACE', os.getcwd())
        self.dataset_config = None
        mode = str(self.config.get('MODE', 'train')).lower()
        if mode == 'visualize':
            return self._visualize()

        self._create_model()
        criterion = self._create_criterion()
        evaluator = self._create_evaluator()
        resume_from = self.config.get('RESUME')
        model_tuple = (self.model, self.model_name)

        if mode == 'train':
            trainloader = self._create_dataloader('train')
            valloader = self._create_dataloader('validation')
            optimizer, scheduler = self._create_optimizer_lr_scheduler()
            base_save_dir = self._resolve(self.config.get('SAVE_DIR', 'weights'))
            save_dir = os.path.join(base_save_dir, str(self.config['DATASET']['NAME']), str(self.model_name))
            trainer = Trainer(
                model=model_tuple,
                criterion=criterion,
                optimizer=optimizer,
                lr_scheduler=scheduler,
                dataset_type=self.config.get('DATA_FORMAT', '3D'),
                trainloader=trainloader,
                valloader=valloader,
                save_dir=save_dir,
                evaluator=evaluator,
                resume_from=self._resolve(resume_from),
                label_colors={
                    int(key): value
                    for key, value in (self._get_dataset_config().get('COLOR', {}) or {}).items()
                },
            )
            print(
                f'[collector] Trainer created: model={trainer.MODEL_NAME}, '
                f'save_dir={trainer.SAVE_DIR}, device={trainer.DEVICE}'
            )
            epoch_cfg = self.config.get('EPOCH', {}) or {}
            trainer.train(
                epochs=int(epoch_cfg.get('TOTAL_EPOCHS', 1)),
                eval_freq=int(epoch_cfg.get('EVAL_FREQ', 1)),
                save_ckp_freq=int(epoch_cfg.get('SAVE_FREQ', 1)),
            )
            return trainer
        elif mode in ('test', 'validation', 'val'):
            loader_mode = 'test' if mode == 'test' else 'validation'
            testloader = self._create_dataloader(loader_mode)
            tester = Tester(
                model=model_tuple,
                dataset_type=self.config.get('DATA_FORMAT', '3D'),
                testloader=testloader,
                evaluator=evaluator,
                resume_from=self._resolve(resume_from),
            )
            print(
                f'[collector] Tester created: model={tester.MODEL_NAME}, '
                f'device={tester.DEVICE}, resume_from={resume_from}'
            )
            return tester.test()
        else:
            raise ValueError(f'Unsupported mode: {mode}')


if __name__ == '__main__':
    import yaml

    config_path = os.path.join('/mnt/f/ACMMM/codes', 'config/train_config.yaml')
    config = yaml.safe_load(open(config_path, 'r'))
    collector(config)()
