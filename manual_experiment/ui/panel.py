"""Tk 在独立进程运行，避免与 macOS MuJoCo 查看器争用主线程。"""
import queue
import tkinter as tk
from tkinter import ttk


class SliderTargets:
    """区分用户输入与状态同步；变量 trace 同步执行，不依赖 Scale 的延迟回调。"""
    def __init__(self, variables, on_change):
        self.variables = variables
        self.syncing = False
        for index, var in enumerate(variables):
            var.trace_add('write', lambda *_, i=index: self.changed(i, on_change))

    def changed(self, index, on_change):
        if not self.syncing:
            on_change(index, self.variables[index].get())

    def update(self, targets):
        self.syncing = True
        try:
            for var, value in zip(self.variables, targets):
                var.set(value)
        finally:
            self.syncing = False


def run_panel(commands, updates):
    root = tk.Tk()
    root.title('机器人手动起身实验')
    root.geometry('560x900')
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='关节目标角度（度）', font=('', 16)).pack(anchor='w')
    ttk.Label(frame, text='拖动滑块自动运行；重置或加载后暂停。').pack(anchor='w', pady=8)
    sliders = []
    sent_revision = 0
    def send(action, value=None):
        nonlocal sent_revision
        sent_revision += 1
        commands.put((action, value))
    for i in range(2):
        ttk.Label(frame, text=f'servo{i+1}_joint').pack(anchor='w', pady=(10, 0))
        var = tk.DoubleVar(value=0)
        tk.Scale(frame, from_=-90, to=90, resolution=1, orient='horizontal',
                 variable=var).pack(fill='x')
        sliders.append(var)
    for text, action, value in [('重置侧倒状态', 'reset', 'fallen'),
                                ('重置直立参考状态', 'reset', 'upright'),
                                ('保存当前姿态', 'save', None),
                                ('加载保存姿态', 'load', None),
                                ('开始录制（重置侧倒并运行）', 'record', None),
                                ('停止录制并保存', 'stop_record', None),
                                ('回放最近录制', 'replay', None)]:
        ttk.Button(frame, text=text, command=lambda a=action, v=value: send(a, v)).pack(fill='x', pady=3)
    paused = tk.BooleanVar(value=True)
    def change(index, value):
        paused.set(False)
        send('target', (index, value))
    slider_targets = SliderTargets(sliders, change)
    ttk.Checkbutton(frame, text='暂停（拖动滑块自动继续）', variable=paused,
                    command=lambda: send('pause', paused.get())).pack(anchor='w', pady=6)
    slow = tk.BooleanVar()
    ttk.Checkbutton(frame, text='慢速 0.2 倍', variable=slow,
                    command=lambda: send('speed', .2 if slow.get() else 1.)).pack(anchor='w')
    status = ttk.Label(frame, text='', justify='left')
    status.pack(anchor='w', pady=12)
    message = ttk.Label(frame, text='', wraplength=420)
    message.pack(anchor='w')
    ttk.Label(frame, text='键盘控制（先点击此控制面板，使用英文输入法）\n'
              'A / D：关节 1 − / +    J / L：关节 2 − / +\n'
              '每次 5°，按住连续调整；Shift 配合按键每次 1°\n'
              '空格：暂停 / 继续    R：重置侧倒    U：重置直立\n'
              '键盘以当前电机目标为准，角度见上方“目标角度”。',
              justify='left').pack(anchor='w', pady=8)

    def keypress(event):
        key = event.keysym.lower()
        directions = {'a': (0, -1), 'd': (0, 1),
                      'j': (1, -1), 'l': (1, 1)}
        if key in directions:
            index, direction = directions[key]
            step = 1 if event.state & 0x1 else 5
            send('nudge', (index, direction * step))
            paused.set(False)
        elif key == 'space':
            paused.set(not paused.get())
            send('pause', paused.get())
        elif key in ('r', 'u'):
            send('reset', 'fallen' if key == 'r' else 'upright')
            paused.set(True)
        else:
            return
        # 阻止空格再次触发当前聚焦的按钮/复选框。
        return 'break'

    # 在控件默认绑定之前处理快捷键，避免一次空格触发两次。
    root.bind_class('ManualKeys', '<KeyPress>', keypress)
    def bind_keys(widget):
        widget.bindtags(('ManualKeys',) + widget.bindtags())
        for child in widget.winfo_children():
            bind_keys(child)
    bind_keys(root)
    def poll():
        try:
            while True:
                state = updates.get_nowait()
                if state.get('close'):
                    root.destroy()
                    return
                if 'message' in state:
                    message.config(text=state['message'])
                    continue
                # 仅同步已处理完本地指令的状态，旧快照不能覆盖新输入。
                if state['revision'] >= sent_revision:
                    slider_targets.update(state['targets'])
                    paused.set(state['paused'])
                status.config(text=(f"模式：{state['mode']}    状态：{'暂停' if state['paused'] else '运行中'}\n"
                                    f"目标角度：{state['targets'][0]:.1f}°, {state['targets'][1]:.1f}°\n"
                                    f"仿真时间：{state['time']:.2f} s    倾斜：{state['tilt']:.1f}°\n"
                                    f"实际角度：{state['angles'][0]:.1f}°, {state['angles'][1]:.1f}°\n"
                                    f"电机力矩：{state['forces'][0]:.3f}, {state['forces'][1]:.3f} N·m"))
        except queue.Empty:
            pass
        root.after(100, poll)
    root.protocol('WM_DELETE_WINDOW', lambda: (send('quit'), root.destroy()))
    poll()
    root.mainloop()
