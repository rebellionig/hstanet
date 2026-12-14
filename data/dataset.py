import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


class MOT17ClipDataset(Dataset):
    """
    Возвращает clips из T последовательных кадров MOT17.
    Каждый элемент: (clip, targets)
        clip:    [T, 3, H, W] float32, нормализованный
        targets: list из T элементов, каждый [N, 5] (cls, cx, cy, w, h)
    """

    def __init__(self, root, split='train', T=4, img_size=640, detector='DPM', stride=1, seq_names=None):
        self.T = T
        self.img_size = img_size
        self.stride = stride  # шаг между clip'ами

        # Берём только один детектор чтобы не дублировать
        seq_root = os.path.join(root, split)
        all_seqs = sorted([
            s for s in os.listdir(seq_root)
            if s.endswith(detector)
        ])
        # Фильтр по конкретным последовательностям, если передан
        if seq_names is not None:
            all_seqs = [s for s in all_seqs if s in seq_names]
        self.sequences = [os.path.join(seq_root, s) for s in all_seqs]


        # Строим индекс всех возможных clips
        self.clips = []
        for seq_path in self.sequences:
            img_dir = os.path.join(seq_path, 'img1')
            gt_path = os.path.join(seq_path, 'gt', 'gt.txt')

            frames = sorted(os.listdir(img_dir))
            n_frames = len(frames)

            # Загружаем ground truth
            gt = self._load_gt(gt_path, n_frames)

            # Все возможные clips длиной T
            for start in range(0, n_frames - T + 1, stride):
                clip_frames = [
                    os.path.join(img_dir, frames[start + t])
                    for t in range(T)
                ]
                clip_gt = [gt[start + t] for t in range(T)]
                self.clips.append((clip_frames, clip_gt))

        print(f'MOT17 {split}: {len(self.sequences)} sequences, {len(self.clips)} clips')

    def _load_gt(self, gt_path, n_frames):
        """
        MOT17 gt формат: frame, id, x, y, w, h, conf, cls, vis
        Возвращает список по кадрам: gt[frame_idx] = tensor [N, 5] (cls, cx, cy, w, h) normalized
        """
        gt = [[] for _ in range(n_frames)]

        if not os.path.exists(gt_path):
            return [torch.zeros(0, 5) for _ in range(n_frames)]

        with open(gt_path) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 9:
                    continue
                frame_id = int(parts[0]) - 1  # 0-indexed
                conf = int(parts[6])
                cls = int(parts[7])
                vis = float(parts[8])

                # Фильтр: только пешеходы (cls=1), видимые, conf=1
                if conf != 1 or cls != 1 or vis < 0.1:
                    continue
                if frame_id >= n_frames:
                    continue

                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                gt[frame_id].append([0, x, y, w, h])  # cls=0 (person)

        # Конвертируем в тензоры (пока в пикселях, нормализуем в __getitem__)
        return [torch.tensor(g, dtype=torch.float32) if g else torch.zeros(0, 5) for g in gt]

    def _load_frame(self, path):
        """Загрузка и resize одного кадра"""
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img, h, w

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        frame_paths, gt_list = self.clips[idx]

        frames = []
        targets = []

        for t in range(self.T):
            img, orig_h, orig_w = self._load_frame(frame_paths[t])
            frames.append(img)

            # Нормализуем bbox в [0,1] и конвертируем x,y,w,h -> cx,cy,w,h
            gt = gt_list[t].clone()
            if gt.shape[0] > 0:
                gt[:, 1] = (gt[:, 1] + gt[:, 3] / 2) / orig_w  # cx
                gt[:, 2] = (gt[:, 2] + gt[:, 4] / 2) / orig_h  # cy
                gt[:, 3] = gt[:, 3] / orig_w                     # w
                gt[:, 4] = gt[:, 4] / orig_h                     # h
                # Clip to [0,1]
                gt[:, 1:] = gt[:, 1:].clamp(0, 1)
            targets.append(gt)

        clip = torch.stack(frames)  # [T, 3, H, W]
        return clip, targets


def collate_fn(batch):
    """Custom collate: targets — список списков тензоров разного размера"""
    clips = torch.stack([item[0] for item in batch])  # [B, T, 3, H, W]
    targets = [item[1] for item in batch]              # list[B] of list[T] of [N,5]
    return clips, targets


if __name__ == '__main__':
    dataset = MOT17ClipDataset(
        root='data/mot17',
        split='train',
        T=4,
        img_size=640,
        detector='DPM',
        stride=4  # каждые 4 кадра новый clip
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn, num_workers=0)

    clips, targets = next(iter(loader))

    print(f'Clip shape:  {clips.shape}')          # [2, 4, 3, 640, 640]
    print(f'Clip range:  [{clips.min():.2f}, {clips.max():.2f}]')
    print(f'Batch size:  {len(targets)}')
    print(f'T frames:    {len(targets[0])}')
    print(f'GT frame 0:  {targets[0][0].shape}')  # [N, 5]
    print(f'GT sample:   {targets[0][0][:2]}')    # первые 2 bbox
    print('Dataset OK')