"""使用无窗口 Tcl 变量验证真实 trace 路径，避免依赖桌面会话。"""
import tkinter as tk
import unittest
from manual_experiment.ui.panel import SliderTargets


class SliderSyncTest(unittest.TestCase):
    def test_reset_load_and_keyboard_sync_without_sending_actions(self):
        interpreter = tk.Tcl()
        variables = [tk.DoubleVar(interpreter, value=0) for _ in range(2)]
        sent = []
        targets = SliderTargets(variables, lambda i, v: sent.append((i, v)))
        variables[0].set(45)
        self.assertEqual(sent, [(0, 45)])
        sent.clear()
        for values in ([0, 0], [23, -17], [28, -17]):
            targets.update(values)
            self.assertEqual([v.get() for v in variables], values)
            self.assertEqual(sent, [], '程序同步不能发送动作或自动解除暂停')
        variables[1].set(-20)
        self.assertEqual(sent, [(1, -20)])
