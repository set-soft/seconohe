// Copyright (c) 2026 Salvador E. Tropea
// Copyright (c) 2026 Instituto Nacional de Tecnología Industrial
// License: GPLv3
// Project: SeCoNoHe

// This script adds the audio player control to SET_AudioDownload node

import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const AUDIO_WIDGET_HEIGHT = 50;
const AUDIO_MIN_WIDTH = 280;
const AUDIO_MARGIN = 3;

app.registerExtension({
    name: "SET.SeCoNoHe.AudioDownloadUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "SET_AudioDownload") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = onNodeCreated?.apply(this, arguments);

            const innerHeight = AUDIO_WIDGET_HEIGHT - AUDIO_MARGIN * 2;
            const container = document.createElement("div");
            container.style.width = "100%";
            container.style.minWidth = "0";
            container.style.height = `${innerHeight}px`;
            container.style.minHeight = `${innerHeight}px`;
            container.style.boxSizing = "border-box";

            const audio = document.createElement("audio");
            audio.controls = true;
            audio.style.width = "100%";
            audio.style.minWidth = "0";
            audio.style.maxWidth = "100%";
            audio.style.height = "100%";
            audio.style.display = "block";
            audio.style.boxSizing = "border-box";
            container.appendChild(audio);

            const widget = this.addDOMWidget("audio_player", "custom", container, {
                serialize: false,
                hideOnZoom: false,
                hideInPanel: true,
                margin: AUDIO_MARGIN,
                getMinHeight: () => AUDIO_WIDGET_HEIGHT,
                getMaxHeight: () => AUDIO_WIDGET_HEIGHT,
            });
            widget.serialize = false;
            widget.computeSize = (width) => [
                Math.max(width, AUDIO_MIN_WIDTH),
                AUDIO_WIDGET_HEIGHT,
            ];
            widget.computeLayoutSize = () => ({
                minHeight: AUDIO_WIDGET_HEIGHT,
                maxHeight: AUDIO_WIDGET_HEIGHT,
                minWidth: AUDIO_MIN_WIDTH,
            });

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
        };
    },
});
