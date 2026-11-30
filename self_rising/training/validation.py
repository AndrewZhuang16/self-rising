"""周期性独立评估，保存成功率优先的最佳策略。"""
import json
from stable_baselines3.common.callbacks import BaseCallback
from self_rising.training.evaluate import evaluate


class ValidationCallback(BaseCallback):
    def __init__(self, directory, env_config, frequency=5000):
        super().__init__()
        self.directory, self.env_config = directory, env_config
        self.frequency = frequency
        self.last_check = 0
        self.best = (-1., float('-inf'))

    def _on_step(self):
        if self.num_timesteps - self.last_check < self.frequency:
            return True
        self.last_check = self.num_timesteps
        result = evaluate(self.model, episodes=(4 if self.env_config.get('initial_state_mode') == 'four_directions' else 1), env_config=self.env_config)
        # 元组按顺序比较：成功率优先，成功率相同时再选平均回报更高的策略。
        score = (result['success_rate'], result['mean_return'])
        self.logger.record('validation/success_rate', result['success_rate'])
        if score > self.best:
            self.best = score
            self.model.save(self.directory / 'best.zip')
            result['timesteps'] = self.num_timesteps
            (self.directory / 'best_evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
        # 当前固定起点一旦通过，则停止继续更新，交给正式多回合及延长保持验证。
        return result['success_rate'] < 1.
