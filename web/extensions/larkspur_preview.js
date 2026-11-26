import { app } from "/scripts/app.js";
import { ComfyWidgets } from "/scripts/widgets.js";

app.registerExtension({
    name: "Larkspur.JobPreview",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "LarkspurJobPreview") {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            this.promptPreviewWidget = ComfyWidgets.STRING(
                this,
                "任务与提示词预览",
                ["STRING", { multiline: true }],
                app,
            ).widget;
            this.promptPreviewWidget.inputEl.readOnly = true;
            this.promptPreviewWidget.inputEl.placeholder = "运行节点后在这里显示 Larkspur 交付包的分段计划与最终提示词";
            this.promptPreviewWidget.serializeValue = async () => "";
            this.setSize([Math.max(this.size[0], 640), Math.max(this.size[1], 440)]);
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            this.promptPreviewWidget.value = message.text?.[0] ?? "";
            app.graph.setDirtyCanvas(true, false);
        };
    },
});
