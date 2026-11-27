"""Keep a pretrained renderer mature while scheduling a short joint-fit phase."""
class ContinuationSchedule:
    def __init__(self, trainer, iterations, *, from_scratch=False,
                 geometry_lr_scale=0.2, appearance_lr_scale=0.1):
        self.offset = 0 if from_scratch else int(trainer.step)
        self.iterations = int(iterations)
        self.geometry_scale = 1.0 if from_scratch else float(geometry_lr_scale)
        self.appearance_scale = 1.0 if from_scratch else float(appearance_lr_scale)
        if self.iterations < 1 or min(self.geometry_scale, self.appearance_scale) <= 0:
            raise ValueError('Positive phase iterations and learning-rate scales required')
        self.initial = {g['name']: float(g['lr']) for g in trainer.optimizer.param_groups}
        self.schedulers = dict(trainer.lr_schedulers)
        # BasicTrainer.backward uses the renderer's global step. The phase LR
        # must use its own local clock, without resetting SH/resolution/poses.
        trainer.lr_schedulers = {}

    def apply(self, trainer, local_step):
        trainer.preprocess_per_train_step(step=self.offset + int(local_step))
        for group in trainer.optimizer.param_groups:
            name = group['name']
            if name == 'lidar_v2':
                continue
            if name in self.schedulers:
                try:
                    lr = self.schedulers[name](local_step)
                    self._last = getattr(self, "_last", {})
                    self._last[name] = lr
                except ZeroDivisionError:
                    # DriveStudio's exponential schedule divides by (max_steps - warmup); groups whose
                    # schedule ends inside a long phase keep their final learning rate
                    lr = getattr(self, "_last", {}).get(name, self.initial[name])
            else:
                lr = self.initial[name]
            component = name.split('#')[-1]
            geometry = component in ('xyz', 'scaling', 'rotation', 'opacity')
            group['lr'] = float(lr) * (self.geometry_scale if geometry else self.appearance_scale)
