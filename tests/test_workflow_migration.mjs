import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../web/prompt_preview.js', import.meta.url), 'utf8')
    .replace(/^import .*;/gm, '');
let extension;
vm.runInNewContext(source, { app: { registerExtension(value) { extension = value; } } });

async function createNode(type = 'QwenSkillVideoPromptGenerate') {
    class Node {
        constructor() {
            this.widgets = [
                { name: 'request', value: '默认要求' },
                { name: 'frame_interval_seconds', value: 0 },
            ];
        }
        configure(info, extra) {
            this.restored = info;
            this.extra = extra;
            for (const [index, widget] of this.widgets.entries()) {
                const named = info.widgets_values_named ?? {};
                const values = info.widgets_values ?? [];
                const value = widget.name in named ? named[widget.name]
                    : Array.isArray(values) ? values[index] : values[widget.name];
                if (value !== undefined) widget.value = value;
            }
            return '原始返回值';
        }
    }
    await extension.beforeRegisterNodeDef(Node, { name: type });
    return new Node();
}

test('旧位置数组移除真假开关并保留秒数间隔', async () => {
    for (const full of [true, false]) {
        for (const interval of [0, 0.5, 1, 2]) {
            const node = await createNode();
            const info = { widgets_values: ['视频要求', full, interval] };
            assert.equal(node.configure(info, '额外参数'), '原始返回值');
            assert.equal(node.widgets[0].value, '视频要求');
            assert.equal(node.widgets[1].value, interval);
            assert.equal(node.extra, '额外参数');
            assert.deepEqual(info.widgets_values, ['视频要求', full, interval]);
        }
    }
});

test('只有全帧开关且未保存间隔的旧工作流恢复均匀抽帧', async () => {
    for (const full of [true, false]) {
        const node = await createNode();
        node.configure({ widgets_values: ['视频要求', full] });
        assert.equal(node.widgets[1].value, 0);
    }
});

test('新数组及最早未包含全帧开关的工作流保持原样', async () => {
    for (const values of [['视频要求'], ['视频要求', 0], ['视频要求', 2]]) {
        const node = await createNode();
        const info = { widgets_values: values };
        node.configure(info);
        assert.equal(node.restored, info);
        assert.equal(node.widgets[1].value, values[1] ?? 0);
    }
});

test('按名称保存的间隔优先于位置数组', async () => {
    const node = await createNode();
    node.configure({
        widgets_values: ['视频要求', true, 1],
        widgets_values_named: { frame_interval_seconds: 2 },
    });
    assert.equal(node.widgets[1].value, 2);
});

test('按对象保存的工作流保持原样', async () => {
    const node = await createNode();
    const info = { widgets_values: { request: '视频要求', full_video_analysis: true, frame_interval_seconds: 2 } };
    node.configure(info);
    assert.equal(node.restored, info);
    assert.equal(node.widgets[1].value, 2);
});

test('多图节点不应用视频参数迁移', async () => {
    const node = await createNode('QwenSkillPromptGenerate');
    const info = { widgets_values: ['视频要求', true, 2] };
    node.configure(info);
    assert.equal(node.restored, info);
});
