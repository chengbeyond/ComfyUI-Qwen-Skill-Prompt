from comfy_api.latest import ComfyExtension

from .nodes import QwenPromptSkillLoader, QwenSkillModelLoader, QwenSkillPromptGenerate

WEB_DIRECTORY = './web'


class QwenSkillPromptExtension(ComfyExtension):
    async def get_node_list(self):
        return [QwenSkillModelLoader, QwenPromptSkillLoader, QwenSkillPromptGenerate]


async def comfy_entrypoint():
    return QwenSkillPromptExtension()
