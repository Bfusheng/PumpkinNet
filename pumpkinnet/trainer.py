"""Use the semi-supervised trainer with an optional user-supplied initializer."""

from pointcept.engines.pumpkin_ddsemi_trainer_v6 import PumpkinDDSemiTrainerV6
from pointcept.engines.train import TRAINERS, Trainer


@TRAINERS.register_module()
class PumpkinNetTrainer(PumpkinDDSemiTrainerV6):
    def build_model(self):
        if self.cfg.semi_supervised.initial_weight is not None:
            return super().build_model()
        model = Trainer.build_model(self)
        model.initialize_teacher_from_student(reset_ema=True)
        return model
