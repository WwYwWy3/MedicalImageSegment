import os

import numpy as np
import pyvista as pv


class visualizer:
    def __init__(
        self,
        image=None,
        mask=None,
        pred=None,
        label_colors=None,
        title='Visualization',
    ):
        self.title = title
        self.label_colors = label_colors or {}
        self.image = image
        self.mask = mask
        self.pred = pred

    def set_data(self, image=None, mask=None, pred=None):
        if image is not None:
            self.image = image
        if mask is not None:
            self.mask = mask
        if pred is not None:
            self.pred = pred

    def _to_numpy(self, data):
        if data is None:
            return None
        if hasattr(data, 'detach'):
            data = data.detach().cpu().numpy()
        data = np.asarray(data)
        if data.ndim == 4 and data.shape[0] == 1:
            data = data[0]
        if data.ndim == 3 and data.shape[0] in (1, 3, 4) and min(data.shape[1], data.shape[2]) > 4:
            data = np.transpose(data, (1, 2, 0))
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]
        return data

    @staticmethod
    def _is_rgb(data):
        return data is not None and data.ndim == 3 and data.shape[-1] in (3, 4) and min(data.shape[0], data.shape[1]) > 4

    @staticmethod
    def _normalize_image(image):
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 2:
            vmin, vmax = np.percentile(image, (1, 99))
            if vmax <= vmin:
                vmin, vmax = float(image.min()), float(image.max())
            if vmax <= vmin:
                return np.zeros_like(image)
            return np.clip((image - vmin) / (vmax - vmin), 0.0, 1.0)
        image = image.astype(np.float32)
        vmin, vmax = float(image.min()), float(image.max())
        if vmax > vmin:
            image = (image - vmin) / (vmax - vmin)
        return image

    def _build_color_map(self, labels):
        import matplotlib

        cmap = matplotlib.colormaps['tab20']
        color_map = {}
        for label in labels:
            if label == 0:
                continue
            color = self.label_colors.get(label)
            if color is None:
                color = self.label_colors.get(str(label))
            if color is None:
                color = cmap(int(label) % 20)[:3]
            else:
                color = np.asarray(color, dtype=np.float32)
                if color.max() > 1.0:
                    color = color / 255.0
            color_map[int(label)] = np.clip(color, 0.0, 1.0)
        return color_map

    def _overlay(self, image, label_map):
        base = self._normalize_image(image)
        if base.ndim == 2:
            base = np.stack([base] * 3, axis=-1)
        else:
            base = base[..., :3]
        base = base.copy()
        if label_map is None:
            return base
        label_map = np.asarray(label_map)
        if label_map.ndim == 3 and label_map.shape[-1] == 1:
            label_map = label_map[..., 0]
        labels = np.unique(label_map)
        color_map = self._build_color_map(labels)
        for label, color in color_map.items():
            region = label_map == label
            if not np.any(region):
                continue
            base[region] = base[region] * 0.5 + color * 0.5
        return base

    @staticmethod
    def _to_volume(data):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 3:
            raise ValueError(
                f'3D visualization expects a 3D grayscale volume (H, W, D), got shape {data.shape}'
            )
        return data

    def _to_grid(self, volume, name='image'):
        grid = pv.ImageData(dimensions=volume.shape)
        grid.point_data[name] = np.asarray(volume, dtype=np.float32).ravel(order='F')
        return grid

    @staticmethod
    def _slider_save_path(save_path, suffix=''):
        base_dir = os.path.dirname(save_path)
        slider_dir = os.path.join(base_dir, '2Dslider')
        os.makedirs(slider_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(save_path))[0]
        return os.path.join(slider_dir, f'{stem}{suffix}.png')

    def _make_slice_figure(self, image_slice, mask_slice, pred_slice=None, title=None):
        import matplotlib.pyplot as plt

        panels = [('image + gt', mask_slice)]
        if pred_slice is not None:
            panels.append(('prediction', pred_slice))
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5), squeeze=False)
        axes = axes[0]
        for ax, (panel_title, overlay_slice) in zip(axes, panels):
            canvas = self._overlay(image_slice, overlay_slice)
            ax.imshow(canvas, cmap='gray' if canvas.ndim == 2 else None)
            ax.set_title(panel_title)
            ax.axis('off')
        if title:
            fig.suptitle(title)
        return fig

    def _3D(self, image=None, mask=None, pred=None, show=True, save_path=None, axis=-1, title=None):
        image = self._to_numpy(self.image if image is None else image)
        mask = self._to_numpy(self.mask if mask is None else mask)
        pred = self._to_numpy(self.pred if pred is None else pred)
        if image is None and mask is None:
            raise ValueError('No data to visualize')
        if image is None:
            image = np.zeros_like(mask, dtype=np.float32)
        volume = self._to_volume(image)

        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

        plotter = pv.Plotter(off_screen=(not show) or (save_path is not None))
        plotter.set_background('black')
        grid = self._to_grid(volume, name='image')
        plotter.add_volume(
            grid,
            scalars='image',
            cmap='gray',
            opacity='linear',
            show_scalar_bar=False,
            name='image-volume',
        )

        if mask is not None:
            mask = self._to_volume(mask)
            labels = [int(v) for v in np.unique(mask) if int(v) != 0]
            color_map = self._build_color_map(labels)
            for label in labels:
                label_volume = (mask == label).astype(np.float32)
                label_grid = self._to_grid(label_volume, name='mask')
                surface = label_grid.threshold(0.5).extract_surface()
                if surface.n_points == 0:
                    continue
                plotter.add_mesh(
                    surface,
                    color=color_map.get(label, (1.0, 0.0, 0.0)),
                    opacity=0.5,
                    smooth_shading=True,
                    name=f'gt-{label}',
                )

        if save_path:
            plotter.screenshot(save_path)

        # Also save 2D slices (image + gt + prediction) into the 2Dslider subfolder.
        if save_path:
            self._2D(
                image=self.image if image is None else image,
                mask=self.mask if mask is None else mask,
                pred=self.pred if pred is None else pred,
                show=False,
                save_path=save_path,
                axis=axis,
                title=title or self.title,
            )

        if show:
            plotter.show()
        return plotter

    def _2D(self, image=None, mask=None, pred=None, show=True, save_path=None, axis=-1, title=None):
        import matplotlib

        if not show or save_path is not None:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider

        image = self._to_numpy(self.image if image is None else image)
        mask = self._to_numpy(self.mask if mask is None else mask)
        pred = self._to_numpy(self.pred if pred is None else pred)
        if image is None:
            if mask is not None:
                image = np.zeros_like(mask, dtype=np.float32)
            elif pred is not None:
                image = np.zeros_like(pred, dtype=np.float32)
            else:
                raise ValueError('No data to visualize')

        is_volume = (not self._is_rgb(image)) and image.ndim == 3
        if is_volume:
            image_slices = np.moveaxis(image, axis, -1)
            mask_slices = np.moveaxis(mask, axis, -1) if mask is not None else None
            pred_slices = np.moveaxis(pred, axis, -1) if pred is not None else None
            num_slices = image_slices.shape[-1]
        else:
            image_slices = image
            mask_slices = mask
            pred_slices = pred
            num_slices = 1

        def get_slice(data, idx):
            if data is None:
                return None
            if not is_volume:
                return data
            return data[..., idx]

        title_text = title or self.title
        last_fig = None

        if save_path:
            if is_volume:
                for idx in range(num_slices):
                    fig = self._make_slice_figure(
                        get_slice(image_slices, idx),
                        get_slice(mask_slices, idx),
                        get_slice(pred_slices, idx),
                        title=f'{title_text} | slice {idx}',
                    )
                    fig.savefig(
                        self._slider_save_path(save_path, f'_slice_{idx:03d}'),
                        bbox_inches='tight',
                        dpi=150,
                    )
                    plt.close(fig)
                    last_fig = fig
            else:
                fig = self._make_slice_figure(
                    get_slice(image_slices, 0),
                    get_slice(mask_slices, 0),
                    get_slice(pred_slices, 0),
                    title=title_text,
                )
                fig.savefig(self._slider_save_path(save_path), bbox_inches='tight', dpi=150)
                last_fig = fig
                if not show:
                    plt.close(fig)

        if show:
            if is_volume and num_slices > 1:
                fig = self._make_slice_figure(
                    get_slice(image_slices, 0),
                    get_slice(mask_slices, 0),
                    get_slice(pred_slices, 0),
                    title=title_text,
                )
                axes = fig.axes
                fig.subplots_adjust(bottom=0.15)
                slider_ax = fig.add_axes([0.2, 0.05, 0.6, 0.03])
                slider = Slider(slider_ax, 'slice', 0, num_slices - 1, valinit=0, valstep=1)

                def update(val):
                    idx = int(val)
                    for ax, ax_title in zip(axes, ['image + gt', 'prediction'][:len(axes)]):
                        overlay_data = mask_slices if ax_title == 'image + gt' else pred_slices
                        canvas = self._overlay(
                            get_slice(image_slices, idx),
                            get_slice(overlay_data, idx),
                        )
                        ax.images[0].set_data(canvas)
                    for ax in axes[len(axes):]:
                        pass
                    fig.canvas.draw_idle()

                slider.on_changed(update)
                plt.show()
                last_fig = fig
            else:
                fig = self._make_slice_figure(
                    get_slice(image_slices, 0),
                    get_slice(mask_slices, 0),
                    get_slice(pred_slices, 0),
                    title=title_text,
                )
                plt.show()
                last_fig = fig

        if save_path or show:
            return last_fig
        return None

    def run(self, mode='2d', image=None, mask=None, pred=None, show=True, save_path=None, axis=-1, title=None):
        self.set_data(image=image, mask=mask, pred=pred)
        mode_ = str(mode).lower()
        if mode_ in ('3d', '_3d'):
            return self._3D(
                image=self.image,
                mask=self.mask,
                pred=self.pred,
                show=show,
                save_path=save_path,
                axis=axis,
                title=title,
            )
        if mode_ in ('2d', '_2d'):
            return self._2D(
                image=self.image,
                mask=self.mask,
                pred=self.pred,
                show=show,
                save_path=save_path,
                axis=axis,
                title=title,
            )
        raise ValueError(f'Unsupported visualization mode: {mode}')
