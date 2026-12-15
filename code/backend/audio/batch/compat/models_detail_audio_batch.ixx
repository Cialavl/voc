// Source-compatible legacy module name for callers that still import the old
// model-layer detail module. Owned by the audio layer; new code must import
// voc.audio.batch.detail.
export module voc.models.detail.audio_batch;
export import voc.audio.batch;
export import voc.audio.batch.detail;
