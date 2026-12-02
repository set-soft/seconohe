// Copyright (c) 2026 Salvador E. Tropea
// Copyright (c) 2026 Instituto Nacional de Tecnología Industrial
// License: GPLv3
// Project: SeCoNoHe

// This script adds the audio player control to SET_AudioDownload node

const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

app.registerExtension({
    name: "SET.SeCoNoHe.AudioDownloadUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        // Match the key used in NODE_CLASS_MAPPINGS (e.g. "SET_AudioDownload")
        if (nodeData.name !== "SET_AudioDownload") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = onNodeCreated?.apply(this, arguments);

            const container = document.createElement("div");
            container.style.width = "100%";

            const audio = document.createElement("audio");
            audio.controls = true;
            audio.style.width = "100%";
            audio.style.display = "none";
            container.appendChild(audio);

            const widget = this.addDOMWidget("audioUI", "AUDIO_UI", container, {
                serialize: false,
                hideOnZoom: false,
            });
            widget.serialize = false;
            widget.computeSize = (width) => [width, audio.style.display === "none" ? 0 : 54];

            this._setAudioElement = audio;
            return res;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const audioInfo = message?.audio?.[0];
            if (!audioInfo || !this._setAudioElement) return;

            const params = new URLSearchParams({
                filename: audioInfo.filename,
                subfolder: audioInfo.subfolder || "",
                type: audioInfo.type || "input",
            });
            this._setAudioElement.src = api.apiURL(`/view?${params.toString()}`);
            this._setAudioElement.style.display = "block";
            this.setSize?.(this.computeSize());
        };
    },
});
