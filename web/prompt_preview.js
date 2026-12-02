import { app } from '../../../scripts/app.js';
import { ComfyWidgets } from '../../../scripts/widgets.js';

app.registerExtension({
    name: 'QwenSkillPrompt.Preview',
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === 'QwenSkillModelLoader') {
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                onConfigure?.apply(this, arguments);
                for (const widget of this.widgets ?? []) {
                    if (!['model_name', 'projector_name'].includes(widget.name)) continue;
                    const migrated = `Qwen3.8/${widget.value}`;
                    if (!widget.options.values.includes(widget.value) && widget.options.values.includes(migrated)) {
                        widget.value = migrated;
                    }
                }
            };
            return;
        }
        if (nodeData.name === 'QwenSkillVideoPromptGenerate') {
            const configure = nodeType.prototype.configure;
            nodeType.prototype.configure = function (info, ...args) {
                const index = this.widgets?.findIndex(widget => widget.name === 'frame_interval_seconds') ?? -1;
                if (index >= 0 && Array.isArray(info.widgets_values) && typeof info.widgets_values[index] === 'boolean') {
                    // 旧工作流在秒数间隔前保存了全帧开关，删除后需避免位置错位。
                    const values = [...info.widgets_values];
                    values.splice(index, 1);
                    if (typeof values[index] !== 'number') values[index] = 0;
                    info = { ...info, widgets_values: values };
                }
                return configure.call(this, info, ...args);
            };
        }
        if (!['QwenSkillPromptGenerate', 'QwenSkillVideoPromptGenerate'].includes(nodeData.name)) return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (!message.text) return;
            if (!this.qwenPromptPreview) {
                const widget = ComfyWidgets.STRING(this, '提示词预览', ['STRING', { multiline: true }], app).widget;
                widget.inputEl.readOnly = true;
                widget.options.serialize = false;
                this.qwenPromptPreview = widget;
            }
            this.qwenPromptPreview.value = message.text.join('\n');
            this.setSize(this.computeSize());
            this.setDirtyCanvas(true, true);
        };
    },
});
