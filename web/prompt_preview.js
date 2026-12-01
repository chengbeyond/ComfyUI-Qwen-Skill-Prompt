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
