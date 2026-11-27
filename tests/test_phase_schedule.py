from types import SimpleNamespace
from aether.train.phase_schedule import ContinuationSchedule


def test_mature_renderer_and_local_phase_learning_rate_are_independent():
    steps=[]
    trainer=SimpleNamespace(step=30000, lr_schedulers={'Background#xyz':lambda s: .01/(1+s)},
        optimizer=SimpleNamespace(param_groups=[{'name':'Background#xyz','lr':.01},
            {'name':'Background#sh_rest','lr':.001},{'name':'lidar_v2','lr':.005}]),
        preprocess_per_train_step=lambda step: steps.append(step))
    schedule=ContinuationSchedule(trainer,2000,geometry_lr_scale=.2,appearance_lr_scale=.1)
    schedule.apply(trainer,0)
    assert steps==[30000]
    assert trainer.optimizer.param_groups[0]['lr']==.002
    assert trainer.optimizer.param_groups[1]['lr']==.0001
    assert trainer.optimizer.param_groups[2]['lr']==.005
    schedule.apply(trainer,1)
    assert steps[-1]==30001
    assert trainer.optimizer.param_groups[0]['lr']==.001
    assert trainer.lr_schedulers=={}


def test_scratch_training_does_not_inherit_a_pretrained_schedule():
    steps=[]
    trainer=SimpleNamespace(step=0,lr_schedulers={},
        optimizer=SimpleNamespace(param_groups=[{'name':'Background#xyz','lr':.01}]),
        preprocess_per_train_step=lambda step: steps.append(step))
    schedule=ContinuationSchedule(trainer,20,from_scratch=True)
    schedule.apply(trainer,5)
    assert steps==[5]
    assert trainer.optimizer.param_groups[0]['lr']==.01
